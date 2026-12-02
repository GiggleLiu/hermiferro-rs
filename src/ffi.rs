//! Optional versioned C ABI. Rust layouts stay private; ABI 1 supports both JSON
//! and an additive zero-copy binary entry point for numeric arrays.
use crate::engine::{self, SolveOptions};
use crate::{CanonicalProblem, Error, Result, SparseCoo};
use serde_json::Value;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};

pub use crate::blas_lapack::HermiferroLapackTable;

/// Return one when a linked backend or a registered host table is active.
#[unsafe(no_mangle)]
pub extern "C" fn hermiferro_has_native_lapack() -> u32 {
    u32::from(crate::blas_lapack::active())
}

/// Install a process-lifetime host table. Return one only for the first successful install.
///
/// # Safety
/// A non-null pointer must be aligned and readable for its size field and, if
/// sufficiently large, the whole current table. Each non-null address must
/// implement the named Fortran routine with the stated ABI and stay callable
/// until this library is unloaded. The caller guarantees the concurrency contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hermiferro_register_lapack(table: *const HermiferroLapackTable) -> u32 {
    catch_unwind(|| {
        if table.is_null() || unsafe { (*table).struct_size } < size_of::<HermiferroLapackTable>() {
            return 0;
        }
        // SAFETY: the caller supplies the full table and the executable pointers.
        u32::from(unsafe { crate::blas_lapack::register(table.read()) })
    })
    .unwrap_or(0)
}

/// Maximum bytes in either input, checked before constructing a borrowed slice.
pub const MAX_INPUT_BYTES: usize = 256 * 1024 * 1024;

fn error_json(message: impl std::fmt::Display) -> String {
    serde_json::json!({"status": "error", "error": message.to_string()}).to_string()
}

fn solve_checked(problem: &str, settings: &str) -> crate::Result<String> {
    if problem.len() > MAX_INPUT_BYTES || settings.len() > MAX_INPUT_BYTES {
        return Err(crate::Error::new("FFI input exceeds 256 MiB byte limit"));
    }
    let options: SolveOptions = serde_json::from_str(settings)
        .map_err(|e| crate::Error::new(format!("invalid settings JSON: {e}")))?;
    let problem = CanonicalProblem::from_json_without_document(problem)?;
    engine::solve_to_json_string(&problem, &options)
}

/// Solve using the canonical parser and explicit engine selection. Settings are
/// a strict JSON object matching [`SolveOptions`].
/// Errors and caught Rust panics are returned as `status: "error"` JSON.
pub fn solve_json(problem: &str, settings: &str) -> String {
    match catch_unwind(AssertUnwindSafe(|| solve_checked(problem, settings))) {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => error_json(error),
        Err(_) => error_json("Rust panic while solving"),
    }
}

/// ABI version; independent of the crate version.
#[unsafe(no_mangle)]
pub extern "C" fn hermiferro_abi_version() -> u32 {
    1
}

/// Whether this library implements native Hermitian PSD cones in the IPM engine.
/// Always enabled (returns 1).
#[unsafe(no_mangle)]
pub extern "C" fn hermiferro_supports_hermitian_psd() -> u32 {
    1
}

/// Whether this library provides the additive binary-array C ABI entry points
/// (`hermiferro_solve_binary`, `hermiferro_solve_binary_v2`, and `hermiferro_binary_result_free`).
#[unsafe(no_mangle)]
pub extern "C" fn hermiferro_supports_binary_abi() -> u32 {
    1
}

/// Whether this library implements native second-order (Lorentz) cones in the IPM
/// engine (`soc_blocks` in JSON and `hermiferro_solve_binary_v2`). Always enabled (returns 1).
#[unsafe(no_mangle)]
pub extern "C" fn hermiferro_supports_soc() -> u32 {
    1
}

// The caller supplies the validity guarantees documented on the public entry point.
unsafe fn input<'a>(ptr: *const u8, len: usize) -> std::result::Result<&'a str, &'static str> {
    if len > MAX_INPUT_BYTES || len > isize::MAX as usize {
        return Err("FFI input exceeds byte limit");
    }
    if ptr.is_null() {
        return if len == 0 {
            Ok("")
        } else {
            Err("FFI input pointer is null with nonzero length")
        };
    }
    // SAFETY: caller guarantees a readable allocation for len bytes, stable for this call.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes).map_err(|_| "FFI input is not valid UTF-8")
}

/// Solve canonical JSON and return an owned, NUL-terminated UTF-8 JSON string.
/// Release every returned pointer exactly once with `hermiferro_string_free`.
///
/// # Safety
/// Each non-null input must point to a readable allocation containing at least
/// its stated byte length, unchanged throughout the call. Inputs may overlap.
/// Null is permitted only with length zero (an empty string, not default JSON).
/// Length guards cannot validate a dangling pointer or an overstated allocation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hermiferro_solve_json(
    problem_ptr: *const u8,
    problem_len: usize,
    settings_ptr: *const u8,
    settings_len: usize,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the public caller contract applies to both input pairs.
        let problem = unsafe { input(problem_ptr, problem_len) };
        // SAFETY: as above.
        let settings = unsafe { input(settings_ptr, settings_len) };
        match (problem, settings) {
            (Ok(problem), Ok(settings)) => solve_json(problem, settings),
            (Err(error), _) | (_, Err(error)) => error_json(error),
        }
    }));
    let text = result.unwrap_or_else(|_| error_json("Rust panic at C ABI boundary"));
    // JSON escapes embedded NUL bytes, including error messages.
    match CString::new(text) {
        Ok(text) => text.into_raw(),
        Err(_) => c"{\"status\":\"error\",\"error\":\"invalid output string\"}"
            .to_owned()
            .into_raw(),
    }
}

/// Release an output from `hermiferro_solve_json`. Null is a no-op.
///
/// # Safety
/// A non-null pointer must be an unmodified, still-owned output returned by this
/// library instance. It must not have been freed before or be in concurrent use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hermiferro_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        // SAFETY: ownership is transferred back by the public caller contract.
        drop(unsafe { CString::from_raw(ptr) });
    }
}

/// Maximum number of elements permitted in any single array passed to the binary C ABI.
pub const MAX_BINARY_ELEMENTS: usize = 64 * 1024 * 1024;

/// C-layout canonical problem descriptor with 0-based COO arrays.
///
/// Any pointer whose corresponding length is zero may be null.
#[repr(C)]
pub struct HermiferroBinaryProblem {
    pub nrows: usize,
    pub ncols: usize,
    pub nnz: usize,
    pub a_row: *const usize,
    pub a_col: *const usize,
    pub a_val: *const f64,
    pub b: *const f64,
    pub c: *const f64,
    pub blocks: *const i64,
    pub num_blocks: usize,
    pub hermitian_blocks: *const usize,
    pub num_hermitian_blocks: usize,
    pub zero_rows: usize,
    pub objective_offset: f64,
    pub source_objective_sign: i8,
}

/// Extended C-layout canonical problem descriptor adding `soc_blocks` indices.
///
/// Any pointer whose corresponding length is zero may be null.
#[repr(C)]
pub struct HermiferroBinaryProblemV2 {
    pub nrows: usize,
    pub ncols: usize,
    pub nnz: usize,
    pub a_row: *const usize,
    pub a_col: *const usize,
    pub a_val: *const f64,
    pub b: *const f64,
    pub c: *const f64,
    pub blocks: *const i64,
    pub num_blocks: usize,
    pub hermitian_blocks: *const usize,
    pub num_hermitian_blocks: usize,
    pub soc_blocks: *const usize,
    pub num_soc_blocks: usize,
    pub zero_rows: usize,
    pub objective_offset: f64,
    pub source_objective_sign: i8,
}

/// Owned C-layout response returned by `hermiferro_solve_binary` and `hermiferro_solve_binary_v2`.
///
/// `meta_json` carries compact JSON metadata (status, objectives, diagnostics,
/// residuals) with empty `x`/`s`/`z`, while raw numeric solution vectors are
/// returned in `x_ptr`/`s_ptr`/`z_ptr`. Free every populated result exactly
/// once via `hermiferro_binary_result_free`.
#[repr(C)]
pub struct HermiferroBinaryResult {
    pub meta_json: *mut c_char,
    pub x_ptr: *mut f64,
    pub x_len: usize,
    pub s_ptr: *mut f64,
    pub s_len: usize,
    pub z_ptr: *mut f64,
    pub z_len: usize,
}

unsafe fn slice_from_raw<'a, T>(ptr: *const T, len: usize, label: &str) -> Result<&'a [T]> {
    if len > MAX_BINARY_ELEMENTS {
        return Err(Error::new(format!(
            "binary FFI {label} exceeds element cap"
        )));
    }
    let bytes = len
        .checked_mul(size_of::<T>())
        .ok_or_else(|| Error::new(format!("binary FFI {label} byte size overflow")))?;
    if bytes > isize::MAX as usize {
        return Err(Error::new(format!(
            "binary FFI {label} exceeds addressable allocation"
        )));
    }
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(Error::new(format!(
            "binary FFI {label} pointer is null with nonzero length"
        )));
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return Err(Error::new(format!(
            "binary FFI {label} pointer is misaligned"
        )));
    }
    // SAFETY: caller guarantees a readable, properly aligned slice of `len` elements.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

fn vec_into_raw_f64(v: Vec<f64>) -> (*mut f64, usize) {
    if v.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let boxed: Box<[f64]> = v.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut f64;
    (ptr, len)
}

unsafe fn free_raw_f64(ptr: *mut f64, len: usize) {
    if !ptr.is_null() && len > 0 {
        let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
        // SAFETY: allocated via `vec_into_raw_f64` (`Box::into_raw` of `Box<[f64]>`).
        drop(unsafe { Box::from_raw(slice_ptr) });
    }
}

fn cstring_raw(text: String) -> *mut c_char {
    match CString::new(text) {
        Ok(text) => text.into_raw(),
        Err(_) => c"{\"status\":\"error\",\"error\":\"invalid output string\"}"
            .to_owned()
            .into_raw(),
    }
}

unsafe fn solve_binary_checked(
    problem: *const HermiferroBinaryProblem,
    settings_ptr: *const u8,
    settings_len: usize,
) -> Result<engine::BinarySolveParts> {
    if problem.is_null() {
        return Err(Error::new("binary FFI problem pointer is null"));
    }
    // SAFETY: checked non-null; caller guarantees valid readable `HermiferroBinaryProblem`.
    let raw = unsafe { &*problem };
    // SAFETY: caller contract applies to settings string buffer.
    let settings = unsafe { input(settings_ptr, settings_len) }.map_err(Error::new)?;
    let options: SolveOptions = serde_json::from_str(settings)
        .map_err(|e| Error::new(format!("invalid settings JSON: {e}")))?;

    // SAFETY: caller contract guarantees each non-empty slice is readable for the call.
    let a_row = unsafe { slice_from_raw(raw.a_row, raw.nnz, "A.row") }?;
    let a_col = unsafe { slice_from_raw(raw.a_col, raw.nnz, "A.col") }?;
    let a_val = unsafe { slice_from_raw(raw.a_val, raw.nnz, "A.value") }?;
    let b = unsafe { slice_from_raw(raw.b, raw.nrows, "b") }?;
    let c = unsafe { slice_from_raw(raw.c, raw.ncols, "c") }?;
    let blocks = unsafe { slice_from_raw(raw.blocks, raw.num_blocks, "blocks") }?;
    let hermitian_blocks = unsafe {
        slice_from_raw(
            raw.hermitian_blocks,
            raw.num_hermitian_blocks,
            "hermitian_blocks",
        )
    }?;

    let canonical = CanonicalProblem {
        a: SparseCoo {
            shape: [raw.nrows, raw.ncols],
            row: a_row.to_vec(),
            col: a_col.to_vec(),
            value: a_val.to_vec(),
        },
        b: b.to_vec(),
        c: c.to_vec(),
        blocks: blocks.to_vec(),
        hermitian_blocks: hermitian_blocks.to_vec(),
        soc_blocks: Vec::new(),
        zero_rows: raw.zero_rows,
        objective_offset: raw.objective_offset,
        source_objective_sign: raw.source_objective_sign,
        original_document: Value::Null,
    };
    canonical.validate()?;
    engine::solve_binary_parts(&canonical, &options)
}

unsafe fn solve_binary_v2_checked(
    problem: *const HermiferroBinaryProblemV2,
    settings_ptr: *const u8,
    settings_len: usize,
) -> Result<engine::BinarySolveParts> {
    if problem.is_null() {
        return Err(Error::new("binary FFI problem pointer is null"));
    }
    // SAFETY: checked non-null; caller guarantees valid readable `HermiferroBinaryProblemV2`.
    let raw = unsafe { &*problem };
    // SAFETY: caller contract applies to settings string buffer.
    let settings = unsafe { input(settings_ptr, settings_len) }.map_err(Error::new)?;
    let options: SolveOptions = serde_json::from_str(settings)
        .map_err(|e| Error::new(format!("invalid settings JSON: {e}")))?;

    // SAFETY: caller contract guarantees each non-empty slice is readable for the call.
    let a_row = unsafe { slice_from_raw(raw.a_row, raw.nnz, "A.row") }?;
    let a_col = unsafe { slice_from_raw(raw.a_col, raw.nnz, "A.col") }?;
    let a_val = unsafe { slice_from_raw(raw.a_val, raw.nnz, "A.value") }?;
    let b = unsafe { slice_from_raw(raw.b, raw.nrows, "b") }?;
    let c = unsafe { slice_from_raw(raw.c, raw.ncols, "c") }?;
    let blocks = unsafe { slice_from_raw(raw.blocks, raw.num_blocks, "blocks") }?;
    let hermitian_blocks = unsafe {
        slice_from_raw(
            raw.hermitian_blocks,
            raw.num_hermitian_blocks,
            "hermitian_blocks",
        )
    }?;
    let soc_blocks = unsafe { slice_from_raw(raw.soc_blocks, raw.num_soc_blocks, "soc_blocks") }?;

    let canonical = CanonicalProblem {
        a: SparseCoo {
            shape: [raw.nrows, raw.ncols],
            row: a_row.to_vec(),
            col: a_col.to_vec(),
            value: a_val.to_vec(),
        },
        b: b.to_vec(),
        c: c.to_vec(),
        blocks: blocks.to_vec(),
        hermitian_blocks: hermitian_blocks.to_vec(),
        soc_blocks: soc_blocks.to_vec(),
        zero_rows: raw.zero_rows,
        objective_offset: raw.objective_offset,
        source_objective_sign: raw.source_objective_sign,
        original_document: Value::Null,
    };
    canonical.validate()?;
    engine::solve_binary_parts(&canonical, &options)
}

fn finish_binary_result(
    outcome: std::thread::Result<Result<engine::BinarySolveParts>>,
) -> HermiferroBinaryResult {
    match outcome {
        Ok(Ok(parts)) => {
            let (x_ptr, x_len) = vec_into_raw_f64(parts.x);
            let (s_ptr, s_len) = vec_into_raw_f64(parts.s);
            let (z_ptr, z_len) = vec_into_raw_f64(parts.z);
            HermiferroBinaryResult {
                meta_json: cstring_raw(parts.meta_json),
                x_ptr,
                x_len,
                s_ptr,
                s_len,
                z_ptr,
                z_len,
            }
        }
        Ok(Err(error)) => HermiferroBinaryResult {
            meta_json: cstring_raw(error_json(error)),
            x_ptr: std::ptr::null_mut(),
            x_len: 0,
            s_ptr: std::ptr::null_mut(),
            s_len: 0,
            z_ptr: std::ptr::null_mut(),
            z_len: 0,
        },
        Err(_) => HermiferroBinaryResult {
            meta_json: cstring_raw(error_json("Rust panic at binary C ABI boundary")),
            x_ptr: std::ptr::null_mut(),
            x_len: 0,
            s_ptr: std::ptr::null_mut(),
            s_len: 0,
            z_ptr: std::ptr::null_mut(),
            z_len: 0,
        },
    }
}

/// Solve a canonical problem passed as raw C numeric arrays with JSON settings.
///
/// Returns `0` when `*out` has been populated (including when `out.meta_json`
/// reports `"status":"error"`), or `-1` if `out` itself is null.
///
/// # Safety
/// `out` must be a valid, aligned writable pointer to `HermiferroBinaryResult`.
/// `problem` and every non-empty array pointer inside it, plus `settings_ptr`,
/// must point to valid, aligned readable memory for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hermiferro_solve_binary(
    problem: *const HermiferroBinaryProblem,
    settings_ptr: *const u8,
    settings_len: usize,
    out: *mut HermiferroBinaryResult,
) -> i32 {
    if out.is_null() {
        return -1;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: validated non-null `out`; caller guarantees `problem` and slices.
        unsafe { solve_binary_checked(problem, settings_ptr, settings_len) }
    }));
    let result = finish_binary_result(outcome);
    // SAFETY: `out` is checked non-null and guaranteed writable by the caller.
    unsafe { out.write(result) };
    0
}

/// Solve a canonical problem passed as raw C numeric arrays (including `soc_blocks`)
/// with JSON settings.
///
/// Returns `0` when `*out` has been populated (including when `out.meta_json`
/// reports `"status":"error"`), or `-1` if `out` itself is null.
///
/// # Safety
/// `out` must be a valid, aligned writable pointer to `HermiferroBinaryResult`.
/// `problem` and every non-empty array pointer inside it, plus `settings_ptr`,
/// must point to valid, aligned readable memory for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hermiferro_solve_binary_v2(
    problem: *const HermiferroBinaryProblemV2,
    settings_ptr: *const u8,
    settings_len: usize,
    out: *mut HermiferroBinaryResult,
) -> i32 {
    if out.is_null() {
        return -1;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: validated non-null `out`; caller guarantees `problem` and slices.
        unsafe { solve_binary_v2_checked(problem, settings_ptr, settings_len) }
    }));
    let result = finish_binary_result(outcome);
    // SAFETY: `out` is checked non-null and guaranteed writable by the caller.
    unsafe { out.write(result) };
    0
}

/// Release all buffers owned by a `HermiferroBinaryResult` produced by `hermiferro_solve_binary`.
///
/// # Safety
/// `result` may be null (no-op). Otherwise it must point to an unmodified result
/// populated by `hermiferro_solve_binary` from this library instance and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hermiferro_binary_result_free(result: *mut HermiferroBinaryResult) {
    if result.is_null() {
        return;
    }
    // SAFETY: caller transfers ownership of the buffers inside `*result`.
    let res = unsafe { &mut *result };
    unsafe {
        hermiferro_string_free(res.meta_json);
        free_raw_f64(res.x_ptr, res.x_len);
        free_raw_f64(res.s_ptr, res.s_len);
        free_raw_f64(res.z_ptr, res.z_len);
    }
    res.meta_json = std::ptr::null_mut();
    res.x_ptr = std::ptr::null_mut();
    res.x_len = 0;
    res.s_ptr = std::ptr::null_mut();
    res.s_len = 0;
    res.z_ptr = std::ptr::null_mut();
    res.z_len = 0;
}
