# Four-site Hubbard ring

This recipe reproduces the periodic, grand-canonical Hubbard regression
from NCTSSoS at revision `5b355f10baf582a88c9a2ee8f553fc285944d839`.
It uses four sites, hopping `t=1`, onsite repulsion `U=4` and the
initial order-two relaxation. The upstream case is
[`periodic_n4_u4_order2`](https://github.com/QuantumSOS/NCTSSoS.jl/blob/5b355f10baf582a88c9a2ee8f553fc285944d839/test/data/expectations/hubbard.toml).

## Export the models

Run from the root of the NCTSSoS.Hermiferro checkout. Set `NCTSSOS` to the absolute
path of an NCTSSoS checkout at the revision above. The pinned commit is available
from the [NCTSSoS repository](https://github.com/QuantumSOS/NCTSSoS.jl).
The commands use Julia 1.12 and a temporary environment.

```sh
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
julia --startup-file=no --threads=1 --project="$work/env" -e '
    using Pkg
    Pkg.develop([PackageSpec(path=ARGS[1]), PackageSpec(path=ARGS[2])])
    Pkg.add([PackageSpec(name="JuMP", version="1.32.1"),
             PackageSpec(name="MathOptInterface", version="1.54.0"),
             PackageSpec(name="JSON", version="1.13.4")])
' "$NCTSSOS" "$PWD/NCTSSoS.Hermiferro"

cargo build --jobs 1 --release --locked --features ffi,experimental-projection
lib="$PWD/target/release/libhermiferro.so"  # use .dylib on macOS
julia --startup-file=no --threads=1 --project="$work/env" \
    benchmarks/hubbard/export.jl "$work/models" "$lib"
```

The JSON is the native Hermitian moment form passed to NCTSSoS.Hermiferro, with one
PSD block of side 137, 39,286 equality rows and 2,517 unique moments.
Export uses JuMP and the NCTSSoS.Hermiferro adapter in Julia. A zero optimizer limit
materializes the bridges without solving. The adapter checks the shared
library for support for Hermitian cones.

For the optional stock MOSEK comparison, add MOSEK's Julia packages and enable
the stock task export. Supply your own MOSEK installation or download and
license as required by MOSEK.

```sh
julia --startup-file=no --threads=1 --project="$work/env" -e '
    using Pkg
    Pkg.add([PackageSpec(name="Mosek", version="11.2.1"),
             PackageSpec(name="MosekTools", version="0.15.11")])
'
julia --startup-file=no --threads=1 --project="$work/env" \
    benchmarks/hubbard/export.jl "$work/models-with-stock" "$lib" --stock-mosek
```

The exporter builds NCTSSoS's default SOS dual from the same moment problem
and copies the JuMP model directly to MosekTools. The resulting unsolved task
maximizes the lower bound and has one real PSD block of side 274, 5,033
equalities and 6,816 scalar variables. Both exports print input SHA-256 hashes.

## Time and check the solves

Use Python 3.10+ with NumPy. The build above uses the portable eigensolver.
For the native variant add `native-lapack` to the build features and see
the [platform requirements](../../docs/native-lapack.md).

```sh
python3 benchmarks/hubbard/run.py "$work/models/hubbard-ring-4.json" "$work/rust" \
    --library "$lib"
```

Run the MOSEK arm with the Python package `Mosek==11.2.8` and a MOSEK license.

```sh
python3 benchmarks/hubbard/run.py \
    "$work/models-with-stock/hubbard-ring-4-stock-mosek.task.gz" "$work/mosek" \
    --stock-mosek
```

For a comparison, run both arms serially on the same isolated core. On
Linux prefix both solve commands with `taskset -c CORE` using the same CPU
number. The runner performs one warmup and two measured solves by default.
Take the median of the accepted measured `solve_seconds` rows.
NCTSSoS.Hermiferro's clock includes preprocessing, recovery and solver-side checks.
MOSEK's clock spans `Task.optimize()` after reading the stock task. The regression checks
run outside these clocks.

The runner exits nonzero if any solve fails its checks. For NCTSSoS.Hermiferro it
recomputes the affine residuals, PSD violations, gap and complementarity
from the original JSON and returned vectors at normalized tolerance
`1e-10`. For stock MOSEK it requires optimal status and checks the absolute
gap and solution violations reported by the optimizer against `1e-8`.
Both require the bound to agree with the stored upstream objective within
`5e-6`. Hashes, settings and the MOSEK version are in `model.json`.
`rows.jsonl` records every solve and the NCTSSoS.Hermiferro arm also saves its raw
responses. Keep these files outside the checkout.

## Sparse order-three relaxation

Use the same pinned NCTSSoS checkout and the Julia environment with
MosekTools above. This benchmark uses the initial grand-canonical
relaxation in the upstream literate Hubbard example. It lowers one moment
problem three ways. Hermiferro gets 487 physical Hermitian blocks and
either 1,324 free scalar columns or 21 additional Hermitian blocks.
MOSEK gets the stock SOS dual with 1,769 equalities. Its reference bound
is −4.96255956121.

```sh
models="$work/order3-models"
julia --startup-file=no --threads=1 --project="$work/env" \
    benchmarks/hubbard/export.jl "$models" "$lib" --order3

for arm in direct-free aux; do
    python3 benchmarks/hubbard/run.py \
        "$models/hubbard-ring-4-order3-$arm.json" "$work/order3-$arm" \
        --order3 --library "$lib" --max-iterations 32768 --seconds 450 --rounds 1
done
python3 benchmarks/hubbard/run.py \
    "$models/hubbard-ring-4-order3-stock-mosek.task.gz" "$work/order3-stock" \
    --order3 --stock-mosek --seconds 450 --rounds 1
```

Each arm runs a warmup followed by one measured solve. The native checks
use the original exported equations, all PSD blocks and the dual residual
on the free columns. A time or iteration limit is a failed solve.

To check the source polynomials, use the saved primal solution to
reconstruct the 885 moments and evaluate the Hamiltonian and all 487
physical Gram matrices. The checker also evaluates each fermionic
polynomial adjoint and compares it with the conjugate moment. It exits
nonzero if any of these checks fail. On the recorded M2 run both
encodings reproduced the stock bound. The direct-free moment map passed.
The auxiliary encoding's largest orphan adjoint mismatch was 0.004807.

```sh
for arm in direct-free aux; do
    julia --startup-file=no --threads=1 --project="$work/env" \
        benchmarks/hubbard/check_moments.jl "$lib" \
        "$models/hubbard-ring-4-order3-$arm.json" \
        "$work/order3-$arm/rust-response-1.json"
done
```

## Experimental native Hermitian SOS comparison

This benchmark uses the same four-site order-three relaxation. It matches SOS
coefficients in native Hermitian coordinates, with a shared parameter for a
moment and its adjoint. The model has 884 equality rows. The runner checks
their right-hand sides and selects 830 independent rows before calling
hermiferro's native IPM engine with the block-Schur solver. The exporter and Python row
reduction currently target this one fixture.

Use the pinned Julia environment above and a Python environment with NumPy
and SciPy. The stock comparison also requires the MOSEK Python package.
These commands use the macOS native LAPACK build.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
cargo build --release --locked -j1 --features ffi,experimental-projection,native-lapack --lib
lib="$PWD/target/release/libhermiferro.dylib"
julia --startup-file=no --threads=1 --project="$work/env" \
    benchmarks/hubbard/native_sos.jl export "$lib" "$work/native-sos.json"
python3 benchmarks/hubbard/run_native_sos.py "$work/native-sos.json" \
    "$work/native-sos-result" --library "$lib"
julia --startup-file=no --threads=1 --project="$work/env" \
    benchmarks/hubbard/native_sos.jl audit "$lib" "$work/native-sos.json" \
    "$work/native-sos-result/response.json"
python3 benchmarks/hubbard/run.py "$models/hubbard-ring-4-order3-stock-mosek.task.gz" \
    "$work/stock-result" --order3 --stock-mosek --rounds 5 --seconds 60
```

Compare the native runner's `wall_seconds` with the stock runner's
`solve_seconds`. The native clock starts with the full loaded SOS model and
includes rank reduction, ABI serialization, solution parsing and rebuilding
the full equality vectors. The MOSEK clock spans `Task.optimize()` on the
loaded stock task. Julia model construction and independent verification
are outside both clocks. The Julia audit checks all 884 original equality
rows, both PSD cone residuals, stationarity, gap and complementarity at
`1e-10`, checks all 1,769 SOS coefficient equations before adjoint pairing, then
evaluates the 885 moments and 487 physical matrices at `1e-8`.

## Integrated NCTSSoS comparison

The native route uses `cs_nctssos(pop, SolverConfig(optimizer=NCTSSoS.Hermiferro.SOSOptimizer, ...);
dualize=true, representation=:complex)`. The stock comparison calls the
same entry point with MosekTools and `representation=:real`. The NCTSSoS
integration branch is available from the private solver repository for testing.

Use a Julia 1.12 project with NCTSSoS, NCTSSoS.Hermiferro, JuMP, Mosek and MosekTools.
A MOSEK license is required for the stock comparisons. Set the thread
environment as above and run the cases sequentially.

```sh
for name in flux3 sparse4 dense4 flux5; do
    julia --startup-file=no --threads=1 --project="$work/env" \
        benchmarks/hubbard/integrated.jl "$name" "$work/$name.jsonl" 3 120
done
```

| Case | Model | Independent check |
|---|---|---|
| flux3 | Three-site free-fermion ring, flux 2π/3, order one | Occupied one-particle orbitals give the exact energy and complex bond correlations |
| sparse4 | Four-site Hubbard, U=4, order three, MMD term sparsity | Upstream sparse relaxation, stock SOS bound and original polynomial matrices |
| dense4 | Four-site Hubbard, U=4, order two, dense | Single physical Hermitian block of side 137 and stock SOS bound |
| flux5 | Five-site interacting Hubbard ring, U=4, flux 2π/3, order three, MMD term sparsity | Stock SOS bound, nonzero imaginary hopping and all physical polynomial matrices |

Round zero warms up Julia for each formulation. The subsequent rounds
alternate which solver runs first. `optimizer_seconds` is the time reported
by each Julia optimizer. `end_to_end_seconds` spans the call to
`cs_nctssos`, starting with the input polynomial. Moment extraction is
timed separately. The post-solve checks test normalization, complex
adjoints, energy and positivity in the original polynomial model. The
runner exits unsuccessfully if either answer fails or the two bounds
differ by more than 1e-8.
