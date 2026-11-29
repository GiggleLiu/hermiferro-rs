#!/usr/bin/env python3
"""Assemble the minimal GitHub Pages release site into _site/."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = Path(__file__).resolve().parent

DEFAULT_BASE_URL = "https://giggleliu.github.io/hermiferro-rs"
DEFAULT_BENCHMARKS_JSON = ROOT / "docs" / "data" / "benchmarks.json"

TARGETS = [
    ("macos", "aarch64-apple-darwin", "tar.gz", "Apple Silicon (arm64)"),
    ("macos", "x86_64-apple-darwin", "tar.gz", "Intel (x86_64)"),
    ("linux", "x86_64-unknown-linux-gnu", "tar.gz", "Linux x86_64 (glibc)"),
    ("windows", "x86_64-pc-windows-msvc", "zip", "Windows x86_64"),
]

DOCS = [
    (
        "hermiferro-manual.pdf",
        "Reference",
        "Command-line & ABI manual",
        "CLI flags, canonical conic format, native Hermitian coordinates, Binary C ABI v2, and Julia/MOI options.",
    ),
    (
        "hermiferro-tutorial.pdf",
        "Tutorial",
        "hermiferro by example",
        "Worked real and native Hermitian solves with live CLI outputs, Julia/NCTSSoS code, and C ABI embedding.",
    ),
    (
        "hermiferro-note.pdf",
        "Design & benchmarks",
        "Architecture and MOSEK benchmarks",
        "Native Hermitian geometry, colmat 0.34.0 backend design, and audited NCTSSoS timings against MOSEK.",
    ),
]

DL_ICON = (
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M8 2.5v8M4.75 7.75L8 11l3.25-3.25M3 13.5h10"/></svg>'
)

OPEN_ICON = (
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M5.5 3.5h7v7M12.5 3.5L3.5 12.5"/></svg>'
)


def read_version() -> str:
    cargo = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', cargo)
    if not m:
        raise RuntimeError("could not find package version in Cargo.toml")
    return m.group(1)


def read_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pdf_pages(path: Path) -> int | None:
    data = path.read_bytes()
    counts = [int(m.group(1)) for m in re.finditer(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", data, re.S)]
    if counts:
        return max(counts)
    counts = [int(m.group(1)) for m in re.finditer(rb"/Count\s+(\d+)\b[^>]*?/Type\s*/Pages\b", data, re.S)]
    if counts:
        return max(counts)
    return None


def fmt_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def fmt_seconds(sec: float) -> str:
    if sec < 0.05:
        return f"{sec * 1000.0:.2f} ms"
    return f"{sec:.3f} s"


def render_download_items(items: list[dict]) -> str:
    rows = []
    for item in items:
        label = html.escape(item["label"])
        fname = html.escape(item["filename"])
        if item["present"]:
            size = html.escape(fmt_size(item["bytes"]))
            rows.append(
                f'<a class="archive-row" href="releases/{fname}" download>\n'
                f'                <span class="archive-left">\n'
                f'                  <span class="archive-name">{label}</span>\n'
                f'                  <span class="archive-file">{fname}</span>\n'
                f'                </span>\n'
                f'                <span class="archive-right">\n'
                f'                  <span class="archive-size">{size}</span>\n'
                f'                  <span class="archive-dl">{DL_ICON}<span>Download</span></span>\n'
                f'                </span>\n'
                f'              </a>'
            )
        else:
            rows.append(
                f'<div class="archive-row is-missing">\n'
                f'                <span class="archive-left">\n'
                f'                  <span class="archive-name">{label}</span>\n'
                f'                  <span class="archive-file">{fname}</span>\n'
                f'                </span>\n'
                f'                <span class="archive-right">\n'
                f'                  <span class="archive-size">local preview</span>\n'
                f'                </span>\n'
                f'              </div>'
            )
    return "\n              ".join(rows)


def render_doc_cards(docs_info: list[dict]) -> str:
    cards = []
    for doc in docs_info:
        kicker = html.escape(doc["kicker"])
        title = html.escape(doc["title"])
        desc = html.escape(doc["description"])
        fname = html.escape(doc["filename"])
        size = html.escape(fmt_size(doc["bytes"]))
        pages = f"{doc['pages']} pp." if doc["pages"] else ""
        page_span = f'<span>{html.escape(pages)}</span>' if pages else ""
        cards.append(
            f'<article class="doc-card">\n'
            f'          <div>\n'
            f'            <div class="doc-meta">\n'
            f'              <span class="doc-kicker">{kicker}</span>\n'
            f'              {page_span}\n'
            f'            </div>\n'
            f'            <h3 class="doc-title">{title}</h3>\n'
            f'            <p class="doc-desc">{desc}</p>\n'
            f'          </div>\n'
            f'          <div class="doc-actions">\n'
            f'            <a class="doc-read" href="docs/{fname}"><span>Read PDF</span>{OPEN_ICON}</a>\n'
            f'            <a class="doc-dl" href="docs/{fname}" download>{DL_ICON}<span>Download</span><span class="doc-size">{size}</span></a>\n'
            f'          </div>\n'
            f'        </article>'
        )
    return "\n        ".join(cards)


def render_kpi_cards(bench: dict) -> str:
    hubbard = bench["paired_mosek"]
    pauli_c = bench["paired_pauli_complex"]
    hermitian = hubbard + pauli_c
    real_pauli = bench["paired_pauli_real"]
    peak_opt = max(row["speedup_opt"] for row in hermitian)
    peak_e2e = max(row["speedup_e2e"] for row in hermitian)
    total_models = len(hermitian) + len(real_pauli)
    dylib_mib = bench["footprint"]["dylib_bytes"] / (1024 * 1024)
    crates = bench["footprint"]["lock_crates"]
    hub_wins = sum(1 for row in hubbard if row["speedup_opt"] >= 1.0)
    pc_wins = sum(1 for row in pauli_c if row["speedup_opt"] >= 1.0)
    pr_wins = sum(1 for row in real_pauli if row["speedup_ipm"] >= 1.0)
    wins = hub_wins + pc_wins + pr_wins
    cards = [
        ("Peak speedup vs MOSEK", f"{peak_opt:.2f}x", f"optimizer ({peak_e2e:.2f}x end-to-end on dense4)"),
        (
            "Faster than MOSEK",
            f"{wins} / {total_models}",
            f"{hub_wins} Hubbard, {pc_wins} complex Pauli, {pr_wins} real Pauli",
        ),
        ("Shared library size", f"{dylib_mib:.2f} MiB", f"stripped dylib, {crates} crates, 0 git deps"),
        ("Native Rust stack", "HSD-IPM", "colmat 0.34.0 + optional LP64 LAPACK"),
    ]
    out = []
    for label, value, detail in cards:
        out.append(
            f'<div class="kpi-card">\n'
            f'          <div class="kpi-label">{html.escape(label)}</div>\n'
            f'          <div class="kpi-value">{html.escape(value)}</div>\n'
            f'          <div class="kpi-detail">{html.escape(detail)}</div>\n'
            f'        </div>'
        )
    return "\n        ".join(out)


def _speed_pill(ratio: float) -> str:
    cls = "speed-pill" if ratio >= 1.0 else "speed-pill is-slower"
    return f'<span class="{cls}">{ratio:.2f}x</span>'


def render_mosek_rows(bench: dict) -> str:
    rows = []
    for r in bench["paired_mosek"] + bench["paired_pauli_complex"]:
        case = html.escape(r["case"])
        cat = html.escape(r["category"])
        desc = html.escape(r["summary"])
        tol = html.escape(r["tolerance"])
        hf_opt = html.escape(fmt_seconds(r["hermiferro_opt_s"]))
        mk_opt = html.escape(fmt_seconds(r["mosek_opt_s"]))
        hf_e2e = html.escape(fmt_seconds(r["hermiferro_e2e_s"]))
        mk_e2e = html.escape(fmt_seconds(r["mosek_e2e_s"]))
        sp_pill = _speed_pill(r["speedup_opt"])
        sp_e2e = f"{r['speedup_e2e']:.2f}x"
        diff = html.escape(r["max_obj_diff_str"])
        rows.append(
            f"<tr>\n"
            f'            <td><strong>{case}</strong> <span class="cat-pill">{cat}</span><div class="row-sub">{desc} &middot; tol {tol}</div></td>\n'
            f'            <td class="num">{hf_opt}<div class="row-sub">{hf_e2e} e2e</div></td>\n'
            f'            <td class="num">{mk_opt}<div class="row-sub">{mk_e2e} e2e</div></td>\n'
            f'            <td class="num">{sp_pill}<div class="row-sub">{sp_e2e} e2e</div></td>\n'
            f'            <td class="num">{diff}<div class="row-sub">audit pass</div></td>\n'
            f"          </tr>"
        )
    return "\n          ".join(rows)


def render_real_pauli_rows(bench: dict) -> str:
    rows = []
    for r in bench["paired_pauli_real"]:
        case = html.escape(r["case"])
        cat = html.escape(r["category"])
        desc = html.escape(r["summary"])
        ipm = html.escape(fmt_seconds(r["ipm_s"]))
        mk = html.escape(fmt_seconds(r["mosek_opt_s"]))
        mk_wall = html.escape(fmt_seconds(r["mosek_wall_s"]))
        sp_ipm = _speed_pill(r["speedup_ipm"])
        diff = html.escape(r["max_obj_diff_str"])
        rows.append(
            f"<tr>\n"
            f'            <td><strong>{case}</strong> <span class="cat-pill">{cat}</span><div class="row-sub">{desc}</div></td>\n'
            f'            <td class="num">{ipm}<div class="row-sub">{r["ipm_iters"]} iters</div></td>\n'
            f'            <td class="num">{mk}<div class="row-sub">{mk_wall} wall</div></td>\n'
            f'            <td class="num">{sp_ipm}<div class="row-sub">vs MOSEK opt</div></td>\n'
            f'            <td class="num">{diff}<div class="row-sub">conic pass</div></td>\n'
            f"          </tr>"
        )
    return "\n          ".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, required=True, help="Directory with compiled PDFs")
    parser.add_argument("--releases-dir", type=Path, default=None, help="Directory with built release archives")
    parser.add_argument("--benchmarks", type=Path, default=DEFAULT_BENCHMARKS_JSON, help="Path to benchmarks.json")
    parser.add_argument("--require-releases", action="store_true", help="Fail if any target archive is missing")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Public base URL of the GitHub Pages site")
    parser.add_argument("--out", type=Path, default=ROOT / "_site", help="Output directory")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    version = read_version()
    commit = read_commit()
    built_date = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")

    if not args.benchmarks.is_file():
        print(f"error: missing benchmarks JSON: {args.benchmarks}", file=sys.stderr)
        return 1
    bench = json.loads(args.benchmarks.read_text(encoding="utf-8"))

    out_dir: Path = args.out
    if out_dir.exists():
        shutil.rmtree(out_dir)
    docs_out = out_dir / "docs"
    rel_out = out_dir / "releases"
    docs_out.mkdir(parents=True)
    rel_out.mkdir(parents=True)

    # 1. Copy compiled documentation PDFs.
    docs_info: list[dict] = []
    missing_docs: list[str] = []
    for fname, kicker, title, desc in DOCS:
        src = args.docs_dir / fname
        if not src.is_file():
            missing_docs.append(str(src))
            continue
        dst = docs_out / fname
        shutil.copy2(src, dst)
        docs_info.append(
            {
                "filename": fname,
                "kicker": kicker,
                "title": title,
                "description": desc,
                "pages": pdf_pages(dst),
                "bytes": dst.stat().st_size,
                "sha256": sha256_file(dst),
            }
        )
    if missing_docs:
        print("error: missing documentation PDFs:\n  " + "\n  ".join(missing_docs), file=sys.stderr)
        return 1

    # 2. Copy release archives and compute SHA256SUMS.txt.
    by_os: dict[str, list[dict]] = {"macos": [], "linux": [], "windows": []}
    sums_lines: list[str] = []
    manifest_targets: list[dict] = []
    missing_releases: list[str] = []

    for os_key, target, ext, label in TARGETS:
        fname = f"hermiferro-v{version}-{target}.{ext}"
        src = (args.releases_dir / fname) if args.releases_dir else None
        if src is not None and src.is_file():
            dst = rel_out / fname
            shutil.copy2(src, dst)
            digest = sha256_file(dst)
            size = dst.stat().st_size
            sums_lines.append(f"{digest}  {fname}")
            entry = {
                "os": os_key,
                "target": target,
                "label": label,
                "filename": fname,
                "bytes": size,
                "sha256": digest,
                "present": True,
            }
            by_os[os_key].append(entry)
            manifest_targets.append({k: v for k, v in entry.items() if k != "present"})
        else:
            missing_releases.append(fname)
            by_os[os_key].append(
                {
                    "os": os_key,
                    "target": target,
                    "label": label,
                    "filename": fname,
                    "bytes": 0,
                    "sha256": "",
                    "present": False,
                }
            )

    if args.require_releases and missing_releases:
        print("error: missing release archives:\n  " + "\n  ".join(missing_releases), file=sys.stderr)
        return 1

    (rel_out / "SHA256SUMS.txt").write_text(
        ("\n".join(sums_lines) + "\n") if sums_lines else "# No release archives in local preview build.\n",
        encoding="utf-8",
    )
    (rel_out / "latest.json").write_text(
        json.dumps(
            {
                "version": version,
                "commit": commit,
                "built_date": built_date,
                "base_url": base_url,
                "targets": manifest_targets,
                "docs": [
                    {
                        "filename": d["filename"],
                        "pages": d["pages"],
                        "bytes": d["bytes"],
                        "sha256": d["sha256"],
                    }
                    for d in docs_info
                ],
                "benchmarks": bench["metadata"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 3. Render install scripts.
    for script_name in ("install.sh", "install.ps1"):
        raw = (PAGES_DIR / script_name).read_text(encoding="utf-8")
        rendered = raw.replace("__BASE_URL__", base_url).replace("__VERSION__", version)
        dst = out_dir / script_name
        dst.write_text(rendered, encoding="utf-8", newline="\n")

    # 4. Copy benchmark figures if present so the web page can link/show them too.
    shutil.copy2(args.benchmarks, out_dir / "benchmarks.json")

    # 5. Render single-page HTML.
    tpl = (PAGES_DIR / "template.html").read_text(encoding="utf-8")
    bench_env = html.escape(bench["metadata"]["host_summary"])
    page = (
        tpl.replace("__VERSION__", html.escape(version))
        .replace("__COMMIT__", html.escape(commit))
        .replace("__BUILT_DATE__", html.escape(built_date))
        .replace("__BASE_URL__", html.escape(base_url))
        .replace("__MACOS_DOWNLOADS__", render_download_items(by_os["macos"]))
        .replace("__LINUX_DOWNLOADS__", render_download_items(by_os["linux"]))
        .replace("__WINDOWS_DOWNLOADS__", render_download_items(by_os["windows"]))
        .replace("__KPI_CARDS__", render_kpi_cards(bench))
        .replace("__BENCH_ENV__", bench_env)
        .replace("__MOSEK_ROWS__", render_mosek_rows(bench))
        .replace("__REAL_PAULI_ROWS__", render_real_pauli_rows(bench))
        .replace("__DOC_CARDS__", render_doc_cards(docs_info))
    )
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    print(
        f"Built {out_dir}: v{version} ({commit}), "
        f"{len(manifest_targets)} release archives, {len(docs_info)} PDFs"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
