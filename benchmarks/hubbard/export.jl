using JuMP, NCTSSoS, NCTSSoS.Hermiferro, SHA, TOML

const MOI = JuMP.MOI
const REVISION = "5b355f10baf582a88c9a2ee8f553fc285944d839"
const CASE = "periodic_n4_u4_order2"
const STEM = "hubbard-ring-4"
const SOLVER = NCTSSoS.Hermiferro.Optimizer

file_hash(path) = open(io -> bytes2hex(sha256(io)), path)

function load_problem_builder(repo)
    path = joinpath(repo, "test", "problems", "condensed_matter", "hubbard.jl")
    lines = readlines(path)
    start = findfirst(startswith("function _hubbard_problem("), lines)
    stop = findfirst(startswith("function _hubbard_mode_layout("), lines)
    (isnothing(start) || isnothing(stop) || start >= stop) &&
        error("could not locate the pinned Hubbard model in " * path)
    source = repeat("\n", start - 1) * join(lines[start:stop-1], "\n")
    include_string(Main, source, path)
end

function canonical_data(model, library)
    # Materialize JuMP bridges while keeping the Hermitian cone.
    set_optimizer(model, () -> NCTSSoS.Hermiferro.Optimizer(; library_path=library, engine="projection"))
    set_time_limit_sec(model, 0.0)
    optimize!(model)
    adapter = unsafe_backend(model)
    occursin("optimization was not started", MOI.get(adapter, MOI.RawStatusString())) ||
        error("expected canonicalization without optimization")
    return NCTSSoS.Hermiferro.canonicalize(adapter)
end

canonical_document(model, library) = first(canonical_data(model, library))

function write_hermitian(document, outdir, stem)
    target = joinpath(outdir, stem * ".json")
    open(target, "w") do io
        NCTSSoS.Hermiferro.JSON.print(io, document)
    end
    return target
end

function export_hermitian(moment, outdir, oracle, library)
    model, _ = build_jump_model(moment; formulation=:psd_blocks, representation=:complex)
    document = canonical_document(model, library)
    @assert document["blocks"] == oracle["sides"]
    @assert document["hermitian_blocks"] == [0]
    @assert document["zero_rows"] == 39_286
    @assert document["source_objective_sign"] == 1
    return write_hermitian(document, outdir, STEM)
end

function task_dimensions(task)
    rows = Mosek.getnumcon(task)
    @assert Mosek.getobjsense(task) == Mosek.MSK_OBJECTIVE_SENSE_MAXIMIZE
    @assert Mosek.getcfix(task) == 0.0
    @assert Mosek.getnumcone(task) == 0
    @assert !Mosek.solutiondef(task, Mosek.MSK_SOL_ITR)
    @assert all(i -> Mosek.getconbound(task, i)[1] == Mosek.MSK_BK_FX, 1:rows)
    sides = [Mosek.getdimbarvarj(task, j) for j in 1:Mosek.getnumbarvar(task)]
    return (; rows, sides, variables=Mosek.getnumvar(task))
end

function export_stock(moment, outdir, stem, expected)
    sos = NCTSSoS.sos_dualize(moment)
    @assert objective_sense(sos.model) == MOI.MAX_SENSE
    optimizer = MosekTools.Optimizer()
    MOI.copy_to(optimizer, backend(sos.model))
    @assert MOI.get(optimizer, MOI.TerminationStatus()) == MOI.OPTIMIZE_NOT_CALLED
    @assert task_dimensions(optimizer.task) == expected

    target = joinpath(outdir, stem * "-stock-mosek.task.gz")
    Mosek.writedata(optimizer.task, target)
    Mosek.maketask() do check
        Mosek.readdata(check, target)
        @assert task_dimensions(check) == expected
    end
    return target
end

function main(outdir, repo, library, stock)
    path = joinpath(repo, "test", "data", "expectations", "hubbard.toml")
    oracle = only(case["expected"] for case in TOML.parsefile(path)["cases"] if case["id"] == CASE)
    registry, _, _, ham = _hubbard_problem(4; t=1.0, U=4.0, periodic=true)
    pop = polyopt(ham, registry)
    config = SolverConfig(optimizer=NCTSSoS.Hermiferro.Optimizer, order=2)
    sparsity = compute_sparsity(pop, config)
    moment = NCTSSoS.moment_relax(pop, sparsity.corr_sparsity, sparsity.cliques_term_sparsities)
    @assert moment.n_unique_moment_matrix_elements == oracle["nuniq"]
    @assert isempty(NCTSSoS.orphan_keys(moment))
    @assert [block.size for block in moment.linear.psd_blocks_lin] == oracle["sides"]

    mkdir(outdir)
    fixtures = [export_hermitian(moment, outdir, oracle, library)]
    if stock
        expected = (; rows=5033, sides=2 .* oracle["sides"], variables=6816)
        push!(fixtures, export_stock(moment, outdir, STEM, expected))
    end
    println("NCTSSoS revision ", REVISION, ", case ", CASE, ", reference bound ", oracle["objective"])
    for path in fixtures
        println(file_hash(path), "  ", path)
    end
end

function load_order3_example(repo)
    path = joinpath(repo, "docs", "src", "examples", "literate", "hubbard_model.jl")
    @assert file_hash(path) == "309efc5a7d9a2f7b35895d0818aefb5b4cec28e8bde901b9d13973627d79a458"
    lines = readlines(path)
    for (first, last) in (
        ("N = ", "U = "),
        ("registry, ((c_up", "ham = hopping + interaction"),
        ("config_gc =", "config_gc ="),
        ("pop_gc = polyopt(", "pop_gc = polyopt("),
    )
        start = findfirst(startswith(first), lines)
        stop = findfirst(startswith(last), lines)
        source = repeat("\n", start - 1) * join(lines[start:stop], "\n")
        include_string(Main, source, path)
    end
end

function order3_moment()
    @assert config_gc.order == 3
    sparsity = compute_sparsity(pop_gc, config_gc)
    return NCTSSoS.moment_relax(pop_gc, sparsity.corr_sparsity, sparsity.cliques_term_sparsities)
end

function main_order3(outdir, library)
    moment = order3_moment()
    sides = [block.size for block in moment.linear.psd_blocks_lin]
    @assert length(sides) == 487
    @assert sum(abs2, sides) == 5_901
    @assert moment.n_unique_moment_matrix_elements == 885
    @assert length(NCTSSoS.orphan_keys(moment)) == 662

    mkdir(outdir)
    stem = STEM * "-order3"
    fixtures = String[]
    for (policy, suffix, blocks, columns) in (
        (:free_variables, "-direct-free", sides, 7_225),
        (:aux_psd_free, "-aux", [sides; fill(33, 20); 23], 28_210),
    )
        model, _ = build_jump_model(moment; formulation=:psd_blocks,
            representation=:complex, orphan_policy=policy)
        document = canonical_document(model, library)
        @assert document["blocks"] == blocks
        @assert document["hermitian_blocks"] == collect(0:(length(blocks)-1))
        @assert document["source_objective_sign"] == 1
        @assert document["objective_offset"] == 0
        @assert document["zero_rows"] == 10_726
        cone_rows = sum(abs2, blocks)
        A = document["A"]
        @assert A["shape"] == [10_726 + cone_rows, columns]
        cone_columns = Set(c for (r, c) in zip(A["row"], A["col"]) if r >= 10_726)
        @assert length(cone_columns) == cone_rows
        push!(fixtures, write_hermitian(document, outdir, stem * suffix))
    end
    expected = (; rows=1769, sides=2 .* sides, variables=0)
    push!(fixtures, export_stock(moment, outdir, stem, expected))
    println("NCTSSoS revision ", REVISION, ", grand-canonical Hubbard, first sparse order-3 relaxation")
    for path in fixtures
        println(file_hash(path), "  ", path)
    end
end

function pinned_checkout()
    repo = realpath(pkgdir(NCTSSoS))
    readchomp(`git -C $repo rev-parse HEAD`) == REVISION ||
        error("NCTSSoS checkout must be at " * REVISION)
    return repo
end

if abspath(PROGRAM_FILE) == @__FILE__
    order3 = length(ARGS) == 3 && ARGS[3] == "--order3"
    stock = length(ARGS) == 3 && ARGS[3] == "--stock-mosek"
    length(ARGS) == 2 || stock || order3 || error(
        "Usage: julia export.jl NEW_OUTPUT_DIRECTORY SDPCORE_LIBRARY [--stock-mosek | --order3]")
    if stock || order3
        using Mosek, MosekTools
    end
    repo = pinned_checkout()
    outdir, library = abspath(ARGS[1]), realpath(ARGS[2])
    if order3
        load_order3_example(repo)
        Base.invokelatest(main_order3, outdir, library)
    else
        load_problem_builder(repo)
        main(outdir, repo, library, stock)
    end
end
