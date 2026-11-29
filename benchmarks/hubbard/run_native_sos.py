"""Time the native Schur solver on the full four-site Hubbard Orbit SOS export."""

import argparse
import ctypes
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from run import SOLVER_TOLERANCE, sha256
from scipy import linalg, sparse
from scipy.sparse.csgraph import connected_components


def reduce_orbit(model):
    coo = model["A"]
    rows, columns = coo["shape"]
    equality_rows = model["zero_rows"]
    if (equality_rows != 884 or (rows, columns) != (6785, 5901)
            or model["format"] != "nctssos-conic-v1"
            or model["source_objective_sign"] != -1):
        raise ValueError("expected the full four-site order-3 Orbit SOS export")

    matrix = sparse.coo_matrix(
        (coo["value"], (coo["row"], coo["col"])), shape=(rows, columns),
    ).tocsr()
    rhs = np.asarray(model["b"], dtype=float)
    equalities = matrix[:equality_rows]
    seen = set()
    for row in range(equality_rows):
        start, end = equalities.indptr[row:row + 2]
        values = equalities.data[start:end]
        if not len(values):
            raise ValueError(f"unexpected empty Orbit equality {row}")
        sign = 1 if values[0] >= 0 else -1
        key = tuple(zip(equalities.indices[start:end], sign * values)), sign * rhs[row]
        if key in seen:
            raise ValueError(f"unexpected repeated Orbit equality {row}")
        seen.add(key)

    pattern = equalities.copy()
    pattern.data[:] = 1
    count, labels = connected_components(pattern @ pattern.T, directed=False)
    independent = []
    max_error = 0.0
    for component in range(count):
        indices = np.flatnonzero(labels == component)
        part = equalities[indices].tocsc()
        active = np.flatnonzero(np.diff(part.indptr))
        transpose = part[:, active].toarray().T
        _, upper, pivot = linalg.qr(transpose, mode="economic", pivoting=True)
        threshold = abs(upper[0, 0]) * max(transpose.shape) * np.finfo(float).eps
        rank = int(np.sum(abs(np.diag(upper)) > threshold))
        pivoted_rows = indices[pivot]
        target = linalg.solve_triangular(
            upper[:rank, :rank], rhs[pivoted_rows[:rank]], trans="T",
        )
        error = float(np.max(abs(upper[:rank].T @ target - rhs[pivoted_rows])))
        if not math.isfinite(error) or error > 1e-12:
            raise ValueError(f"inconsistent Orbit equality RHS in component {component}: {error}")
        max_error = max(max_error, error)
        independent.extend(pivoted_rows[:rank])

    if len(independent) != 830:
        raise ValueError(f"unexpected Orbit equality rank {len(independent)}")
    kept = sorted(independent) + list(range(equality_rows, rows))
    reduced = matrix[kept].tocoo()
    document = dict(model, A={
        "row": reduced.row.tolist(), "col": reduced.col.tolist(),
        "value": reduced.data.tolist(), "shape": list(reduced.shape),
    }, b=rhs[kept].tolist(), zero_rows=len(independent))
    return document, kept, count, max_error


def load_library(path):
    library = ctypes.CDLL(str(path.resolve()))
    for symbol in ("hermiferro_abi_version", "hermiferro_supports_hermitian_psd"):
        capability = getattr(library, symbol)
        capability.argtypes = []
        capability.restype = ctypes.c_uint32
        if capability() != 1:
            raise ValueError("expected NCTSSoS.Hermiferro ABI 1 with native Hermitian PSD support")
    solve = library.hermiferro_solve_json
    solve.argtypes = [ctypes.c_char_p, ctypes.c_size_t] * 2
    solve.restype = ctypes.c_void_p
    free = library.hermiferro_string_free
    free.argtypes = [ctypes.c_void_p]
    free.restype = None
    return solve, free


def solve_orbit(model, settings, solve, free):
    start = perf_counter()
    reduced, kept, components, rhs_error = reduce_orbit(model)
    fixture = json.dumps(reduced, allow_nan=False).encode()
    options = json.dumps(settings).encode()
    prepared = perf_counter()

    pointer = solve(fixture, len(fixture), options, len(options))
    if not pointer:
        raise RuntimeError("NCTSSoS.Hermiferro returned a null response")
    try:
        response = json.loads(ctypes.string_at(pointer))
    finally:
        free(pointer)
    solved = perf_counter()

    original_rows = len(model["b"])
    if response.get("solution_kind") == "point":
        for name in ("s", "z"):
            original = [0.0] * original_rows
            for row, value in zip(kept, response[name], strict=True):
                original[row] = value
            response[name] = original
    removed = original_rows - len(kept)
    native_removed = response.get("equality_rows_removed")
    if native_removed is not None:
        response["equality_rows_removed"] = native_removed + removed
    recovered = perf_counter()

    report = {key: response.get(key) for key in (
        "status", "upstream_status", "solution_kind", "iterations", "seconds",
        "optimizer_seconds", "blas_backend", "kkt_backend", "schur_backend", "error",
    )}
    report.update(
        preprocessing_seconds=prepared - start,
        solve_seconds=solved - prepared,
        recovery_seconds=recovered - solved,
        wall_seconds=recovered - start,
        original_equality_rows=model["zero_rows"],
        independent_equality_rows=reduced["zero_rows"],
        native_equality_rows_removed=native_removed,
        components=components,
        maximum_rhs_error=rhs_error,
        reduced_input_sha256=sha256(fixture),
    )
    return response, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="uncompressed full Orbit SOS JSON")
    parser.add_argument("output", type=Path, help="new directory for the original model and result")
    parser.add_argument("--library", required=True, type=Path, help="private NCTSSoS.Hermiferro shared library")
    args = parser.parse_args()

    fixture = args.fixture.read_bytes()
    model = json.loads(fixture)
    solve, free = load_library(args.library)
    input_hash = sha256(fixture)
    library_hash = sha256(args.library.read_bytes())
    settings = {
        "engine": "ipm", "block_schur": True, "chordal_decomposition": False,
        "tolerance": 5e-11, "max_iterations": 80, "seconds": 60.0,
    }

    args.output.mkdir()
    response, report = solve_orbit(model, settings, solve, free)
    report.update(
        input_sha256=input_hash, library_sha256=library_hash, settings=settings,
        external_conic_tolerance=SOLVER_TOLERANCE,
    )
    (args.output / "model.json").write_bytes(fixture)
    (args.output / "response.json").write_text(json.dumps(response, allow_nan=False) + "\n")
    summary = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.output / "report.json").write_text(summary)
    print(summary, end="")
    return 0 if (response.get("status") == response.get("upstream_status") == "solved"
                 and response.get("solution_kind") == "point") else 1


if __name__ == "__main__":
    raise SystemExit(main())
