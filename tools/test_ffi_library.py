"""Load actual C ABI exports and verify the packaged analytic fixture.

Uses Python's standard library only. Every returned Rust allocation is freed
through the same loaded library, including errors and decoding failures.
"""
import argparse
import ctypes
import json
import math
import sys
from pathlib import Path


def require(value, message):
    if not value:
        raise AssertionError(message)


def host_names(native):
    if sys.platform == "darwin":
        return "libhermiferro.dylib", "accelerate-lp64-dpotrf" if native else "colmat-0.34.0"
    if sys.platform.startswith("linux"):
        return "libhermiferro.so", "openblas-lp64-dpotrf" if native else "colmat-0.34.0"
    if sys.platform == "win32" and not native:
        return "hermiferro.dll", "colmat-0.34.0"
    raise ValueError("unsupported host/backend for shared-library smoke test")


class JsonAbi:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(path.resolve()))
        self.library.hermiferro_abi_version.argtypes = []
        self.library.hermiferro_abi_version.restype = ctypes.c_uint32
        self.library.hermiferro_supports_hermitian_psd.argtypes = []
        self.library.hermiferro_supports_hermitian_psd.restype = ctypes.c_uint32
        self.library.hermiferro_supports_binary_abi.argtypes = []
        self.library.hermiferro_supports_binary_abi.restype = ctypes.c_uint32
        self.library.hermiferro_supports_soc.argtypes = []
        self.library.hermiferro_supports_soc.restype = ctypes.c_uint32
        self.library.hermiferro_solve_json.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
        ]
        # c_char_p would discard the original owned allocation address.
        self.library.hermiferro_solve_json.restype = ctypes.c_void_p
        self.library.hermiferro_string_free.argtypes = [ctypes.c_void_p]
        self.library.hermiferro_string_free.restype = None
        self.outputs_freed = 0

    def call(self, problem, settings):
        # Keep both borrowed buffers alive until the synchronous call returns.
        problem_buffer = ctypes.create_string_buffer(problem)
        settings_buffer = ctypes.create_string_buffer(settings)
        output = self.library.hermiferro_solve_json(
            ctypes.cast(problem_buffer, ctypes.POINTER(ctypes.c_uint8)), len(problem),
            ctypes.cast(settings_buffer, ctypes.POINTER(ctypes.c_uint8)), len(settings),
        )
        require(output is not None, "ABI returned a null output")
        try:
            return json.loads(ctypes.string_at(output).decode("utf-8"))
        finally:
            self.library.hermiferro_string_free(output)
            self.outputs_freed += 1


def check_trace(problem, result, backend, block_schur=True):
    require(problem["source"]["case_id"] == "trace-2x2", "expected trace-2x2 fixture")
    require(problem["A"]["shape"] == [4, 3], "wrong analytic dimensions")
    require(problem["blocks"] == [2] and problem["zero_rows"] == 1, "wrong analytic cones")
    require(result.get("status") == "solved", "analytic solve did not return solved")
    require(result.get("engine") == "hermiferro-ipm", "wrong general engine")
    require(bool(result.get("kkt_backend")), "missing KKT backend")
    require(bool(result.get("blas_backend")), "missing BLAS backend")
    if block_schur:
        require(result.get("kkt_backend") == "block-schur", "expected block-schur KKT")
        require(str(result.get("schur_backend", "")).startswith(backend), "wrong compiled Schur backend")
    require("error" not in result, "API error in successful result")
    x, s, z = (result[key] for key in ("x", "s", "z"))
    require([len(x), len(s), len(z)] == [3, 4, 4], "wrong vector lengths")
    require(all(math.isfinite(v) for a in (x, s, z) for v in a), "nonfinite vectors")
    primal = [v - b for v, b in zip(s, problem["b"])]
    dual = list(problem["c"])
    for row, col, value in zip(problem["A"]["row"], problem["A"]["col"], problem["A"]["value"]):
        primal[row] += value * x[col]
        dual[col] += value * z[row]
    require(max(abs(v) for v in primal + dual) <= 1e-8, "original-coordinate KKT residual")
    require(abs(s[0]) <= 1e-8, "nonzero equality slack")
    for a, off, d in (s[1:], z[1:]):
        minimum = (a + d - math.hypot(a - d, math.sqrt(2.0) * off)) / 2
        require(minimum >= -1e-8, "primal/dual svec matrix is not PSD")
    pobj = sum(c * v for c, v in zip(problem["c"], x)) + problem["objective_offset"]
    dobj = -sum(b * v for b, v in zip(problem["b"], z)) + problem["objective_offset"]
    require(abs(pobj - 2.) <= 1e-8 and abs(dobj - 2.) <= 1e-8, "wrong primal/dual optimum")
    require(abs(sum(a * b for a, b in zip(s, z))) <= 1e-8, "complementarity")
    for field in ("primal_objective", "dual_objective"):
        require(abs(result["internal_errors"][field] - 2.) <= 1e-8, "wrong reported objective")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--library", type=Path)
    paths.add_argument("--library-dir", type=Path, default=Path("target/release"))
    parser.add_argument("--backend", choices=("portable", "native"), default="portable")
    parser.add_argument("--engine", choices=("ipm",), default="ipm")
    parser.add_argument("--block-schur", choices=("true", "false"), default="true")
    parser.add_argument("--fixture", type=Path,
                        default=Path(__file__).resolve().parents[1] / "examples/fixtures/trace-2x2.json")
    args = parser.parse_args()
    filename, backend = host_names(args.backend == "native")
    path = args.library or args.library_dir / filename
    require(path.is_file(), "shared library missing: " + str(path))
    abi = JsonAbi(path)
    version = abi.library.hermiferro_abi_version()
    require(version == 1, "unexpected ABI version")
    require(abi.library.hermiferro_supports_hermitian_psd() == 1, "missing Hermitian PSD capability")
    require(abi.library.hermiferro_supports_binary_abi() == 1, "missing Binary ABI capability")
    require(abi.library.hermiferro_supports_soc() == 1, "missing SOC capability")
    problem = args.fixture.read_bytes()
    block_schur = args.block_schur == "true"
    settings = {
        "engine": args.engine,
        "block_schur": block_schur,
        "tolerance": 1e-9,
        "seconds": 5,
        "max_iterations": 80,
    }
    result = abi.call(problem, json.dumps(settings).encode())
    check_trace(json.loads(problem), result, backend, block_schur)
    for data, options in ((b"{", b"{}"), (b"\xff", b"{}"), (problem, b'{"unknown":1}')):
        error = abi.call(data, options)
        require(error.get("status") == "error", "invalid input did not return error JSON")
        require(isinstance(error.get("error"), str) and bool(error["error"]), "missing diagnostic")
    abi.library.hermiferro_string_free(None)
    require(abi.outputs_freed == 4, "owned output was not freed")
    print(json.dumps({"status": "PASS", "library": str(path.resolve()), "abi_version": version,
                      "backend": result.get("blas_backend", backend), "engine": args.engine,
                      "analytic_primal_dual_kkt": "PASS",
                      "owned_outputs_freed": abi.outputs_freed, "owned_error_outputs": 3}))


if __name__ == "__main__":
    main()
