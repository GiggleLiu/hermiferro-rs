#!/usr/bin/env python3
"""Run real hermiferro commands and write tutorial console outputs and verified numbers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "target" / "manual" / "tutorial"


def resolve_binary() -> Path:
    candidates = [
        ROOT / "target" / "release" / "hermiferro",
        ROOT / "target" / "release" / "hermiferro.exe",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "target/release/hermiferro not found; run `cargo build --release --locked --features ffi,experimental-projection`"
    )


def run_cli(binary: Path, args: list[str]) -> str:
    env = os.environ.copy()
    env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    proc = subprocess.run(
        [str(binary), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def format_summary(data: dict) -> str:
    keys = [
        "status",
        "engine",
        "solution_kind",
        "kkt_backend",
        "blas_backend",
        "schur_backend",
        "cholesky_backend",
        "iterations",
        "seconds",
        "primal_objective",
        "dual_objective",
        "primal_cone_violation",
        "dual_cone_violation",
        "equality_rows_removed",
    ]
    lines = []
    for key in keys:
        if key in data and data[key] is not None:
            val = data[key]
            if isinstance(val, float):
                val = f"{val:.6g}"
            lines.append(f"  {key:<24} {val}")
    if "internal_errors" in data and isinstance(data["internal_errors"], dict):
        err = data["internal_errors"]
        lines.append("internal_errors")
        for sub in ("primal_affine", "dual_affine", "relative_gap", "complementarity", "primal_objective", "dual_objective"):
            if sub in err and err[sub] is not None:
                lines.append(f"  {sub:<24} {err[sub]:.3e}" if "objective" not in sub else f"  {sub:<24} {err[sub]:.10f}")
    return "\n".join(lines)


def write_console(name: str, display_cmd: str, body: str) -> None:
    (OUT_DIR / f"{name}.txt").write_text(f"$ {display_cmd}\n{body}\n", encoding="utf-8")


def main() -> int:
    binary = resolve_binary()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Inspect trace-2x2
    inspect_raw = run_cli(binary, ["inspect", "examples/fixtures/trace-2x2.json"])
    inspect_obj = json.loads(inspect_raw)
    write_console(
        "inspect_trace",
        "hermiferro inspect examples/fixtures/trace-2x2.json",
        json.dumps(inspect_obj, indent=2),
    )

    # 2. Solve trace-2x2 with default native IPM + block-Schur
    trace_raw = run_cli(binary, ["solve", "examples/fixtures/trace-2x2.json"])
    trace_obj = json.loads(trace_raw)
    assert trace_obj["status"] == "solved", trace_obj
    write_console(
        "solve_trace_ipm",
        "hermiferro solve examples/fixtures/trace-2x2.json",
        format_summary(trace_obj),
    )

    # 3. Solve native Hermitian 2-site Pauli fixture with default native IPM + block-Schur
    herm_ipm_raw = run_cli(
        binary,
        [
            "solve",
            "tests/fixtures/hermitian-pauli-two-sites.json",
        ],
    )
    herm_ipm = json.loads(herm_ipm_raw)
    assert herm_ipm["status"] == "solved", herm_ipm
    write_console(
        "solve_hermitian_ipm",
        "hermiferro solve tests/fixtures/hermitian-pauli-two-sites.json",
        format_summary(herm_ipm),
    )

    # 4. Solve native Hermitian 2-site Pauli fixture with projection engine
    herm_proj_raw = run_cli(
        binary,
        [
            "solve",
            "tests/fixtures/hermitian-pauli-two-sites.json",
            "--engine",
            "projection",
            "--max-iterations",
            "2048",
        ],
    )
    herm_proj = json.loads(herm_proj_raw)
    assert herm_proj["status"] == "solved", herm_proj
    write_console(
        "solve_hermitian_projection",
        "hermiferro solve tests/fixtures/hermitian-pauli-two-sites.json --engine projection --max-iterations 2048",
        format_summary(herm_proj),
    )

    # 5. Solve term-sparse 8-qubit Pauli relaxation (54 PSD blocks)
    pauli8_raw = run_cli(
        binary,
        [
            "solve",
            "tests/fixtures/nctssos-pauli-8-antiunitary-ts.json",
        ],
    )
    pauli8 = json.loads(pauli8_raw)
    assert pauli8["status"] == "solved", pauli8
    write_console(
        "solve_pauli8_ts",
        "hermiferro solve tests/fixtures/nctssos-pauli-8-antiunitary-ts.json",
        format_summary(pauli8),
    )

    numbers = {
        "trace_objective": round(trace_obj["primal_objective"], 10),
        "trace_iters": trace_obj["iterations"],
        "herm_ipm_obj": round(herm_ipm["primal_objective"], 10),
        "herm_ipm_iters": herm_ipm["iterations"],
        "herm_proj_obj": round(herm_proj["primal_objective"], 10),
        "herm_proj_iters": herm_proj["iterations"],
        "herm_obj_diff": abs(herm_ipm["primal_objective"] - herm_proj["primal_objective"]),
        "pauli8_obj": round(pauli8["primal_objective"], 10),
        "pauli8_iters": pauli8["iterations"],
        "pauli8_ms": round(pauli8["seconds"] * 1000.0, 2),
        "pauli8_blas": pauli8["blas_backend"],
        "pauli8_schur": pauli8.get("schur_backend", ""),
    }
    (OUT_DIR / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote tutorial artifacts to {OUT_DIR}: {json.dumps(numbers)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
