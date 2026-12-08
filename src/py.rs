use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::channel;

use fancy_regex::Regex;
use pyo3::{
    IntoPyObjectExt, PyResult, create_exception, exceptions,
    prelude::*,
    pybacked::PyBackedStr,
    types::{PyBytes, PyInt, PyList},
};
use rustc_hash::FxHashMap as HashMap;

use crate::{CoreBPE, Rank, byte_pair_encode};

create_exception!(
    _tiktoken,
    DisallowedSpecialTokenError,
    exceptions::PyException,
    "Internal error used to signal that a text in a batch contained a disallowed \\
     special token. Carries the token so the Python wrapper can re-raise the \\
     usual ValueError."
);

/// Interns Python `int` objects for token ids.
///
/// Token ids repeat heavily within a batch, so each distinct id is boxed once
/// and reused. This avoids millions of small allocations for large batches of
/// short texts. (`int` is immutable in Python, so sharing the objects is
/// unobservable through the public API.)
struct TokenInterner {
    cache: Vec<Option<Py<PyInt>>>,
}

impl TokenInterner {
    fn new(n_vocab: usize) -> Self {
        let mut cache = Vec::new();
        cache.resize_with(n_vocab, || None);
        Self { cache }
    }

    fn list_for(&mut self, py: Python, tokens: &[Rank]) -> PyResult<Py<PyList>> {
        let cache = &mut self.cache;
        // PyList::new with an exact-size iterator preallocates the list and
        // uses the fast SET_ITEM path.
        let list = PyList::new(
            py,
            tokens.iter().map(|&token| {
                let idx = token as usize;
                if idx < cache.len() {
                    match &cache[idx] {
                        Some(o) => o.clone_ref(py),
                        None => {
                            let o = PyInt::new(py, token).unbind();
                            cache[idx] = Some(o.clone_ref(py));
                            o
                        }
                    }
                } else {
                    PyInt::new(py, token).unbind()
                }
            }),
        )?;
        Ok(list.unbind())
    }
}

enum BatchFailure<E> {
    /// The first per-item error, by input position.
    Item(E),
    /// Error while building Python objects for the results.
    Materialize(PyErr),
}

/// Processes `items` on `num_threads` worker threads and materialises the
/// results into Python objects on the calling thread as they arrive.
///
/// Design notes:
/// * The calling thread keeps the GIL and builds Python objects; the workers
///   only crunch Rust data and never touch the Python interpreter. This lets
///   result materialisation overlap with the compute of later chunks, which
///   matters for batches of long documents.
/// * Results are written back to their input positions, so the output order
///   always matches the input order, regardless of completion order.
/// * The first error in input order is reported, matching the behaviour of
///   processing the items one by one.
fn par_batch<T, R, E, F, M, O>(
    items: &[T],
    num_threads: usize,
    encode: F,
    mut materialize: M,
) -> Result<Vec<O>, BatchFailure<E>>
where
    T: Sync,
    R: Send,
    E: Send,
    F: Fn(usize, &T) -> Result<R, E> + Sync,
    M: FnMut(&R) -> PyResult<O>,
{
    let n = items.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let num_threads = num_threads.max(1).min(n);
    // Aim for several chunks per thread so the shared counter can balance
    // uneven item costs, while keeping per-chunk overhead negligible.
    let chunk_size = n.div_ceil(num_threads * 8);
    let chunks: Vec<&[T]> = items.chunks(chunk_size).collect();

    let (tx, rx) = channel::<(usize, Vec<Result<R, E>>)>();
    let next = AtomicUsize::new(0);

    let mut slots: Vec<Option<O>> = Vec::new();
    slots.resize_with(n, || None);
    let mut first_err: Option<(usize, E)> = None;
    let mut mat_err: Option<PyErr> = None;

    std::thread::scope(|s| {
        for worker in 0..num_threads {
            let tx = tx.clone();
            let encode = &encode;
            let chunks = &chunks;
            let next = &next;
            s.spawn(move || loop {
                let ci = next.fetch_add(1, Ordering::Relaxed);
                if ci >= chunks.len() {
                    break;
                }
                let res: Vec<Result<R, E>> =
                    chunks[ci].iter().map(|item| encode(worker, item)).collect();
                if tx.send((ci, res)).is_err() {
                    break;
                }
            });
        }
        // Drop the original sender so the receiver observes the end of stream.
        drop(tx);

        for (ci, results) in rx {
            for (j, res) in results.into_iter().enumerate() {
                let idx = ci * chunk_size + j;
                match res {
                    Ok(r) => {
                        if first_err.is_none() && mat_err.is_none() {
                            match materialize(&r) {
                                Ok(o) => slots[idx] = Some(o),
                                Err(e) => mat_err = Some(e),
                            }
                        }
                    }
                    Err(e) => {
                        let is_earliest = match &first_err {
                            Some((ei, _)) => idx < *ei,
                            None => true,
                        };
                        if is_earliest {
                            first_err = Some((idx, e));
                        }
                    }
                }
            }
        }
    });

    if let Some(e) = mat_err {
        return Err(BatchFailure::Materialize(e));
    }
    if let Some((_, e)) = first_err {
        return Err(BatchFailure::Item(e));
    }
    Ok(slots.into_iter().map(Option::unwrap).collect())
}

impl CoreBPE {
    fn n_vocab(&self) -> usize {
        // Token ids are dense in practice; entries outside the cache range
        // just skip interning.
        self.decoder.len() + self.special_tokens_decoder.len()
    }
}

#[pymethods]
impl CoreBPE {
    #[new]
    fn py_new(
        encoder: HashMap<Vec<u8>, Rank>,
        special_tokens_encoder: HashMap<String, Rank>,
        pattern: &str,
    ) -> PyResult<Self> {
        Self::new_internal(encoder, special_tokens_encoder, pattern)
            .map_err(|e| PyErr::new::<exceptions::PyValueError, _>(e.to_string()))
    }

    // ====================
    // Encoding
    // ====================

    #[pyo3(name = "encode_ordinary")]
    fn py_encode_ordinary(&self, py: Python, text: &str) -> Vec<Rank> {
        py.detach(|| self.encode_ordinary(text))
    }

    #[pyo3(name = "encode")]
    fn py_encode(
        &self,
        py: Python,
        text: &str,
        allowed_special: HashSet<PyBackedStr>,
    ) -> PyResult<Vec<Rank>> {
        py.detach(|| {
            let allowed_special: HashSet<&str> =
                allowed_special.iter().map(|s| s.as_ref()).collect();
            match self.encode(text, &allowed_special) {
                Ok((tokens, _)) => Ok(tokens),
                Err(e) => Err(PyErr::new::<exceptions::PyValueError, _>(e.message)),
            }
        })
    }

    #[pyo3(name = "encode_ordinary_batch")]
    fn py_encode_ordinary_batch(
        &self,
        py: Python,
        text: Vec<PyBackedStr>,
        num_threads: usize,
    ) -> PyResult<Vec<Py<PyList>>> {
        let mut interner = TokenInterner::new(self.n_vocab());
        let result = par_batch(
            &text,
            num_threads,
            |_, s| Ok::<_, std::convert::Infallible>(self.encode_ordinary(s)),
            |tokens| interner.list_for(py, tokens),
        );
        match result {
            Ok(v) => Ok(v),
            Err(BatchFailure::Materialize(e)) => Err(e),
            Err(BatchFailure::Item(e)) => match e {},
        }
    }

    #[pyo3(name = "encode_batch")]
    fn py_encode_batch(
        &self,
        py: Python,
        text: Vec<PyBackedStr>,
        allowed_special: HashSet<PyBackedStr>,
        disallowed_special: Vec<PyBackedStr>,
        num_threads: usize,
    ) -> PyResult<Vec<Py<PyList>>> {
        let allowed_special: HashSet<&str> =
            allowed_special.iter().map(|s| s.as_ref()).collect();

        // Mirror the Python-side disallowed special token check, but in Rust so
        // the whole batch stays in native code. The alternation order matches
        // the order Python would have used to build its regex, and fancy_regex
        // (like Python's `re`) uses leftmost-first semantics, so the matched
        // token is identical. One clone per worker thread, since concurrent
        // searches on the same Regex contend on its internal scratch space
        // (see the performance notes in lib.rs).
        let disallowed_regexes: Vec<Regex> = if disallowed_special.is_empty() {
            Vec::new()
        } else {
            let inner = disallowed_special
                .iter()
                .map(|s| fancy_regex::escape(s))
                .collect::<Vec<_>>()
                .join("|");
            let re = Regex::new(&format!("({inner})"))
                .map_err(|e| PyErr::new::<exceptions::PyValueError, _>(e.to_string()))?;
            (0..num_threads.max(1)).map(|_| re.clone()).collect()
        };

        enum ItemError {
            Disallowed(String),
            Encode(crate::EncodeError),
        }

        let mut interner = TokenInterner::new(self.n_vocab());
        let result = par_batch(
            &text,
            num_threads,
            |worker, s| {
                let s: &str = s.as_ref();
                if let Some(re) = disallowed_regexes.get(worker) {
                    match re.find(s) {
                        Ok(Some(m)) => {
                            return Err(ItemError::Disallowed(m.as_str().to_string()));
                        }
                        Ok(None) => {}
                        Err(e) => {
                            return Err(ItemError::Encode(crate::EncodeError {
                                message: format!("Regex error while tokenizing: {e}"),
                            }));
                        }
                    }
                }
                self.encode(s, &allowed_special)
                    .map(|(tokens, _)| tokens)
                    .map_err(ItemError::Encode)
            },
            |tokens| interner.list_for(py, tokens),
        );
        match result {
            Ok(v) => Ok(v),
            Err(BatchFailure::Item(ItemError::Disallowed(token))) => {
                Err(PyErr::new::<DisallowedSpecialTokenError, _>(token))
            }
            Err(BatchFailure::Item(ItemError::Encode(e))) => {
                Err(PyErr::new::<exceptions::PyValueError, _>(e.message))
            }
            Err(BatchFailure::Materialize(e)) => Err(e),
        }
    }

    fn encode_to_tiktoken_buffer(
        &self,
        py: Python,
        text: &str,
        allowed_special: HashSet<PyBackedStr>,
    ) -> PyResult<Py<PyAny>> {
        let tokens_res = py.detach(|| {
            let allowed_special: HashSet<&str> =
                allowed_special.iter().map(|s| s.as_ref()).collect();
            self.encode(text, &allowed_special)
        });

        let tokens = match tokens_res {
            Ok((tokens, _)) => tokens,
            Err(e) => return Err(PyErr::new::<exceptions::PyValueError, _>(e.message)),
        };

        let buffer = TiktokenBuffer { tokens };
        buffer.into_py_any(py)
    }

    fn _encode_bytes(&self, py: Python, bytes: &[u8]) -> Vec<Rank> {
        py.detach(|| {
            match std::str::from_utf8(bytes) {
                // Straightforward case
                Ok(text) => self.encode_ordinary(text),
                // Oops, don't actually have UTF-8. But we need to do the regex splitting in
                // Unicode space, so we make our best guess at where we would have splits
                Err(e) => {
                    let text = unsafe { std::str::from_utf8_unchecked(&bytes[..e.valid_up_to()]) };
                    let (tokens, last_piece_token_len) =
                        self.encode(text, &HashSet::new()).unwrap();
                    let (mut tokens, last_piece_token_len) =
                        self._increase_last_piece_token_len(tokens, last_piece_token_len);

                    let mut unstable_bytes;
                    if !tokens.is_empty() && last_piece_token_len > 0 {
                        // Lop off the tokens from the last piece and run BPE on the remaining bytes
                        // This likely matches what models see better, e.g. if you assume we're
                        // dealing with truncated UTF-8 bytes.
                        // Niche, but note this may not be correct if we'd have had a regex
                        // split between the valid UTF-8 and the invalid bytes.
                        unstable_bytes = self
                            .decode_bytes(&tokens[tokens.len() - last_piece_token_len..])
                            .unwrap();
                        unstable_bytes.extend_from_slice(&bytes[e.valid_up_to()..]);

                        tokens.truncate(tokens.len() - last_piece_token_len);
                    } else {
                        unstable_bytes = bytes[e.valid_up_to()..].to_vec();
                    }

                    if !unstable_bytes.is_empty() {
                        match self.encoder.get(&unstable_bytes) {
                            Some(token) => tokens.push(*token),
                            None => {
                                tokens.extend(&byte_pair_encode(&unstable_bytes, &self.encoder))
                            }
                        }
                    }
                    tokens
                }
            }
        })
    }

    #[pyo3(name = "encode_with_unstable")]
    fn py_encode_with_unstable(
        &self,
        py: Python,
        text: &str,
        allowed_special: HashSet<PyBackedStr>,
    ) -> PyResult<(Vec<Rank>, Py<PyList>)> {
        let (tokens, completions): (Vec<Rank>, HashSet<Vec<Rank>>) = py.detach(|| {
            let allowed_special: HashSet<&str> =
                allowed_special.iter().map(|s| s.as_ref()).collect();
            self._encode_unstable_native(text, &allowed_special)
        });
        let py_completions = PyList::new(py, completions.into_iter())?;
        Ok((tokens, py_completions.into()))
    }

    fn encode_single_token(&self, piece: &[u8]) -> PyResult<Rank> {
        if let Some(token) = self.encoder.get(piece).copied() {
            return Ok(token);
        }
        if let Ok(piece_str) = std::str::from_utf8(piece) {
            if let Some(token) = self.special_tokens_encoder.get(piece_str).copied() {
                return Ok(token);
            }
        }
        Err(PyErr::new::<exceptions::PyKeyError, _>(piece.to_owned()))
    }

    fn encode_single_piece(&self, piece: &[u8]) -> Vec<Rank> {
        if let Some(token) = self.encoder.get(piece) {
            return vec![*token];
        }
        byte_pair_encode(piece, &self.encoder)
    }

    // ====================
    // Decoding
    // ====================

    #[pyo3(name = "decode_bytes")]
    fn py_decode_bytes(&self, py: Python, tokens: Vec<Rank>) -> Result<Py<PyBytes>, PyErr> {
        match py.detach(|| self.decode_bytes(&tokens)) {
            Ok(bytes) => Ok(PyBytes::new(py, &bytes).into()),
            Err(e) => Err(pyo3::exceptions::PyKeyError::new_err(format!("{}", e))),
        }
    }

    #[pyo3(name = "decode_bytes_batch")]
    fn py_decode_bytes_batch(
        &self,
        py: Python,
        batch: Vec<Vec<Rank>>,
        num_threads: usize,
    ) -> PyResult<Vec<Py<PyBytes>>> {
        let result = par_batch(
            &batch,
            num_threads,
            |_, tokens| self.decode_bytes(tokens),
            |bytes| Ok(PyBytes::new(py, bytes).unbind()),
        );
        match result {
            Ok(v) => Ok(v),
            // Report the first failure in batch order, matching sequential decoding.
            Err(BatchFailure::Item(e)) => {
                Err(pyo3::exceptions::PyKeyError::new_err(format!("{}", e)))
            }
            Err(BatchFailure::Materialize(e)) => Err(e),
        }
    }

    fn decode_single_token_bytes(&self, py: Python, token: Rank) -> PyResult<Py<PyBytes>> {
        if let Some(bytes) = self.decoder.get(&token) {
            return Ok(PyBytes::new(py, bytes).into());
        }
        if let Some(bytes) = self.special_tokens_decoder.get(&token) {
            return Ok(PyBytes::new(py, bytes).into());
        }
        Err(PyErr::new::<exceptions::PyKeyError, _>(token.to_string()))
    }

    // ====================
    // Miscellaneous
    // ====================

    fn token_byte_values(&self, py: Python) -> Vec<Py<PyBytes>> {
        self.sorted_token_bytes
            .iter()
            .map(|x| PyBytes::new(py, x).into())
            .collect()
    }
}

#[pyclass(frozen)]
struct TiktokenBuffer {
    tokens: Vec<Rank>,
}

#[pymethods]
impl TiktokenBuffer {
    // Based on https://github.com/PyO3/pyo3/blob/v0.22.2/tests/test_buffer_protocol.rs#L25
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(pyo3::exceptions::PyBufferError::new_err("View is null"));
        }
        if (flags & pyo3::ffi::PyBUF_WRITABLE) == pyo3::ffi::PyBUF_WRITABLE {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "Object is not writable",
            ));
        }
        unsafe {
            let view_ref = &mut *view;
            view_ref.obj = slf.clone().into_any().into_ptr();

            let data = &slf.borrow().tokens;
            view_ref.buf = data.as_ptr() as *mut std::os::raw::c_void;
            view_ref.len = (data.len() * std::mem::size_of::<Rank>()) as isize;
            view_ref.readonly = 1;
            view_ref.itemsize = std::mem::size_of::<Rank>() as isize;
            view_ref.format = if (flags & pyo3::ffi::PyBUF_FORMAT) == pyo3::ffi::PyBUF_FORMAT {
                let msg = std::ffi::CString::new("I").unwrap();
                msg.into_raw()
            } else {
                std::ptr::null_mut()
            };
            view_ref.ndim = 1;
            view_ref.shape = if (flags & pyo3::ffi::PyBUF_ND) == pyo3::ffi::PyBUF_ND {
                &mut view_ref.len
            } else {
                std::ptr::null_mut()
            };
            view_ref.strides = if (flags & pyo3::ffi::PyBUF_STRIDES) == pyo3::ffi::PyBUF_STRIDES {
                &mut view_ref.itemsize
            } else {
                std::ptr::null_mut()
            };
            view_ref.suboffsets = std::ptr::null_mut();
            view_ref.internal = std::ptr::null_mut();
        }

        Ok(())
    }

    unsafe fn __releasebuffer__(&self, view: *mut pyo3::ffi::Py_buffer) {
        // Note that Py_buffer doesn't have a Drop impl
        unsafe {
            let view_ref = &mut *view;
            if !view_ref.format.is_null() {
                std::mem::drop(std::ffi::CString::from_raw(view_ref.format));
            }
        }
    }
}

#[pymodule(gil_used = false)]
fn _tiktoken(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<CoreBPE>()?;
    m.add(
        "DisallowedSpecialTokenError",
        _py.get_type::<DisallowedSpecialTokenError>(),
    )?;
    Ok(())
}
