"""Time and check either solver on the pinned four-site Hubbard relaxation."""

import argparse
from collections import Counter
import ctypes
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter


REFERENCE = -3.4323046395105874
REFERENCE_ATOL = 5e-6
SOLVER_TOLERANCE = 1e-10
ORDER3_REFERENCE = -4.962559561209501
ORDER3_REFERENCE_ATOL = 1e-8
ORDER3_PHYSICAL_BLOCKS = {1: 252, 3: 96, 4: 48, 5: 40, 6: 8, 7: 14, 8: 18, 9: 11}
ORDER3_AUXILIARY_BLOCKS = [33] * 20 + [23]
DEFAULT_MAX_ITERATIONS = 2048


def hermitian_min_eigenvalue(packed, side, np):
    matrix = np.zeros((side, side), dtype=complex)
    for j in range(side):
        start, end = j * j, j * j + 2 * j
        upper = (packed[start:end:2] + 1j * packed[start + 1:end:2]) / math.sqrt(2)
        matrix[:j, j] = upper
        matrix[j, :j] = upper.conj()
        matrix[j, j] = packed[end]
    return float(np.linalg.eigvalsh(matrix)[0])


def audit_rust(model, result, np, *, order3=False):
    if result.get("solution_kind") != "point":
        return {"accepted": False, "reason": result.get("error") or "no point"}

    coo = model["A"]
    rows, cols = coo["shape"]
    row, col = (np.asarray(coo[key], dtype=np.intp) for key in ("row", "col"))
    values = np.asarray(coo["value"], dtype=float)
    equality = model["zero_rows"]
    x, s, z = (np.asarray(result[key], dtype=float) for key in ("x", "s", "z"))
    for key, vector, size in (("x", x, cols), ("s", s, rows), ("z", z, rows)):
        if vector.shape != (size,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{key} must have {size} finite coordinates")
    b, c = (np.asarray(model[key], dtype=float) for key in ("b", "c"))
    ax = np.bincount(row, weights=values * x[col], minlength=rows)
    atz = np.bincount(col, weights=values * z[row], minlength=cols)
    pobj, dobj = float(c @ x), -float(b @ z)
    bscale = 1 + float(np.max(np.abs(b)))
    cscale = 1 + float(np.max(np.abs(c)))
    gapscale = 1 + abs(pobj) + abs(dobj)
    offset = equality
    primal_minimum, dual_minimum = math.inf, math.inf
    for side in model["blocks"]:
        end = offset + side**2
        primal_minimum = min(primal_minimum, hermitian_min_eigenvalue(s[offset:end], side, np))
        dual_minimum = min(dual_minimum, hermitian_min_eigenvalue(z[offset:end], side, np))
        offset = end
    if offset != rows:
        raise ValueError("the cone blocks do not cover the original cone rows")
    stationarity = atz + c
    residuals = {
        "primal_affine": float(np.linalg.norm(ax + s - b)) / bscale,
        "dual_affine": float(np.linalg.norm(stationarity)) / cscale,
        "primal_cone": max(float(np.linalg.norm(s[:equality])), -primal_minimum) / bscale,
        "dual_cone": max(0., -dual_minimum) / cscale,
        "relative_gap": abs(pobj - dobj) / gapscale,
        "complementarity": abs(float(s @ z)) / gapscale,
    }
    details = {}
    reference, reference_atol = REFERENCE, REFERENCE_ATOL
    if order3:
        reference, reference_atol = ORDER3_REFERENCE, ORDER3_REFERENCE_ATOL
        free = np.ones(cols, dtype=bool)
        free[col[(row >= equality) & (values != 0)]] = False
        free_stationarity = float(np.linalg.norm(stationarity[free]))
        residuals["free_stationarity"] = free_stationarity / cscale
        details.update(
            free_columns=int(free.sum()), free_stationarity_l2=free_stationarity,
            primal_min_eigenvalue=primal_minimum, dual_min_eigenvalue=dual_minimum,
            dual_reference_error=abs(dobj - reference),
        )
    reference_error = abs(pobj - reference)
    accepted = (result.get("status") == "solved" and reference_error <= reference_atol
                and details.get("dual_reference_error", 0.) <= reference_atol
                and all(v <= SOLVER_TOLERANCE for v in residuals.values()))
    return {"accepted": accepted, "residuals": residuals, "primal": pobj, "dual": dobj,
            "absolute_gap": abs(pobj - dobj), "reference_error": reference_error, **details}


def validate_order3_native(model):
    blocks = model["blocks"]
    coo = model["A"]
    cone_columns = {c for r, c, v in zip(coo["row"], coo["col"], coo["value"], strict=True)
                    if r >= 10_726 and v != 0}
    shape = coo["shape"]
    if (model["zero_rows"] != 10_726 or model["hermitian_blocks"] != list(range(len(blocks)))
            or shape[0] != 10_726 + sum(side**2 for side in blocks)
            or len(cone_columns) != shape[0] - 10_726
            or Counter(blocks[:487]) != ORDER3_PHYSICAL_BLOCKS):
        raise ValueError("expected a native sparse order-3 Hubbard export")
    if len(blocks) == 487 and shape == [16_627, 7_225]:
        return "direct-free"
    if blocks[487:] == ORDER3_AUXILIARY_BLOCKS and shape == [38_936, 28_210]:
        return "aux"
    raise ValueError("unexpected order-3 orphan encoding")


def rust_runner(fixture, library, seconds, *, order3=False,
                max_iterations=DEFAULT_MAX_ITERATIONS):
    import numpy as np

    model = json.loads(fixture)
    expected = {"format": "nctssos-conic-v1", "schema_version": 1,
                "source_objective_sign": 1, "objective_offset": 0}
    if not order3:
        expected.update(zero_rows=39_286, blocks=[137], hermitian_blocks=[0])
    if any(model.get(key) != value for key, value in expected.items()):
        raise ValueError("expected the Hermitian four-site Hubbard export")
    orphan_encoding = validate_order3_native(model) if order3 else None

    lib = ctypes.CDLL(str(library.resolve()))
    lib.hermiferro_abi_version.argtypes = []
    lib.hermiferro_supports_projection.argtypes = []
    lib.hermiferro_abi_version.restype = ctypes.c_uint32
    lib.hermiferro_supports_projection.restype = ctypes.c_uint32
    if lib.hermiferro_abi_version() != 1 or lib.hermiferro_supports_projection() != 1:
        raise ValueError("expected NCTSSoS.Hermiferro ABI 1 with the projection engine")
    solve = lib.hermiferro_solve_json
    solve.argtypes = [ctypes.c_char_p, ctypes.c_size_t] * 2
    solve.restype = ctypes.c_void_p
    free = lib.hermiferro_string_free
    free.argtypes = [ctypes.c_void_p]
    free.restype = None
    settings = {"engine": "projection", "max_iterations": max_iterations,
                "tolerance": SOLVER_TOLERANCE, "seconds": seconds}
    options = json.dumps(settings).encode()

    def run(output, index):
        start = perf_counter()
        pointer = solve(fixture, len(fixture), options, len(options))
        wall = perf_counter() - start
        if not pointer:
            raise RuntimeError("NCTSSoS.Hermiferro returned a null response")
        try:
            payload = ctypes.string_at(pointer)
        finally:
            free(pointer)

        (output / f"rust-response-{index}.json").write_bytes(payload)
        result = json.loads(payload)
        row = {key: result.get(key) for key in (
            "status", "iterations", "optimizer_seconds", "seconds", "blas_backend")}
        row.update(solve_seconds=result.get("seconds"), ffi_wall_seconds=wall,
                   **audit_rust(model, result, np, order3=order3))
        return row

    metadata = {"settings": settings, "library_sha256": sha256(library.read_bytes()),
                "clock": "seconds from NCTSSoS.Hermiferro includes preprocessing, recovery and solver-side checks"}
    if order3:
        metadata.update(order=3, arm=orphan_encoding, blocks=model["blocks"])
    return run, metadata


def stock_runner(task_path, seconds, *, order3=False):
    import mosek

    reference, reference_atol = ((ORDER3_REFERENCE, ORDER3_REFERENCE_ATOL) if order3
                                 else (REFERENCE, REFERENCE_ATOL))

    def run(output, index):
        with mosek.Task() as task:
            task.readdata(str(task_path))
            dimensions = (task.getnumcon(), task.getnumvar(), task.getnumbarvar())
            if order3:
                sides = Counter(task.getdimbarvarj(i) for i in range(dimensions[2]))
                expected = {2 * side: count for side, count in ORDER3_PHYSICAL_BLOCKS.items()}
                valid = (dimensions == (1769, 0, 487) and sides == expected
                         and task.getcfix() == 0. and task.getnumcone() == 0
                         and all(task.getconbound(i)[0] == mosek.boundkey.fx
                                 for i in range(dimensions[0])))
            else:
                valid = dimensions == (5033, 6816, 1) and task.getdimbarvarj(0) == 274
            if not valid or task.getobjsense() != mosek.objsense.maximize:
                raise ValueError("expected the stock four-site Hubbard SOS task")
            task.putintparam(mosek.iparam.log, 0)
            task.putintparam(mosek.iparam.num_threads, 1)
            task.putdouparam(mosek.dparam.optimizer_max_time, seconds)
            for key in ("pfeas", "dfeas", "rel_gap", "infeas"):
                parameter = getattr(mosek.dparam, f"intpnt_co_tol_{key}")
                task.putdouparam(parameter, SOLVER_TOLERANCE)

            start = perf_counter()
            termination = task.optimize()
            elapsed = perf_counter() - start

            kind = mosek.soltype.itr
            row = {"solve_seconds": elapsed, "termination": str(termination),
                   "iterations": task.getintinf(mosek.iinfitem.intpnt_iter), "accepted": False}
            if task.solutiondef(kind):
                fields = ("pobj", "pviolcon", "pviolvar", "pviolbarvar", "pviolcone",
                          "pviolitg", "dobj", "dviolcon", "dviolvar", "dviolbarvar", "dviolcone")
                checks = dict(zip(fields, task.getsolutioninfo(kind), strict=True))
                status = task.getsolsta(kind)
                gap = abs(checks["pobj"] - checks["dobj"])
                violation = max(v for k, v in checks.items() if "viol" in k)
                error = abs(checks["pobj"] - reference)
                row.update(status=str(status), checks=checks, absolute_gap=gap,
                           max_violation=violation, reference_error=error)
                row["accepted"] = (status == mosek.solsta.optimal
                                   and all(math.isfinite(v) for v in checks.values())
                                   and max(gap, violation) <= 1e-8 and error <= reference_atol)
                if order3:
                    row["dual_reference_error"] = abs(checks["dobj"] - reference)
                    row["accepted"] &= row["dual_reference_error"] <= reference_atol
            return row

    metadata = {"mosek_version": mosek.Env.getversion(), "threads": 1,
                "clock": "wall clock around MOSEK Task.optimize"}
    if order3:
        metadata.update(order=3, arm="stock-mosek")
    return run, metadata


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="Hermitian JSON or stock MOSEK task")
    parser.add_argument("output", type=Path, help="new directory for timings and audit records")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--library", type=Path, help="NCTSSoS.Hermiferro shared library")
    mode.add_argument("--stock-mosek", action="store_true")
    parser.add_argument("--order3", action="store_true", help="use the order-3 sparse fixtures")
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS,
                        help="projection iteration limit (default: %(default)s)")
    parser.add_argument("--rounds", type=int, default=2, help="measured solves after one warmup")
    parser.add_argument("--seconds", type=float, default=120, help="time limit per solve")
    args = parser.parse_args()
    if (args.rounds < 1 or args.max_iterations < 1
            or not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("rounds, max iterations and seconds must be positive")

    fixture = args.fixture.read_bytes()
    if args.stock_mosek:
        run, metadata = stock_runner(args.fixture, args.seconds, order3=args.order3)
    else:
        run, metadata = rust_runner(fixture, args.library, args.seconds, order3=args.order3,
                                    max_iterations=args.max_iterations)
    reference, reference_atol = ((ORDER3_REFERENCE, ORDER3_REFERENCE_ATOL) if args.order3
                                 else (REFERENCE, REFERENCE_ATOL))
    metadata.update(input_sha256=sha256(fixture), solver_limit=args.seconds,
                    solver_tolerance=SOLVER_TOLERANCE, reference=reference,
                    reference_atol=reference_atol)
    args.output.mkdir()
    (args.output / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
    accepted = True
    with (args.output / "rows.jsonl").open("x") as stream:
        for index in range(args.rounds + 1):
            try:
                row = run(args.output, index)
            except Exception as exc:
                # Vendor exceptions can contain a license path.
                row = {"accepted": False, "error": type(exc).__name__}
                if not args.stock_mosek:
                    row["message"] = str(exc)
            elapsed = row.get("solve_seconds")
            row["accepted"] &= elapsed is not None and math.isfinite(elapsed) and elapsed > 0
            row.update(round=index, warmup=index == 0)
            line = json.dumps(row)
            print(line, file=stream, flush=True)
            print(line, flush=True)
            accepted &= row["accepted"]
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
