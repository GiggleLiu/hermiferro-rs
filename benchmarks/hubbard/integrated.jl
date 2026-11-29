#!/usr/bin/env julia
# Run both solvers from the NCTSSoS entry point. See README for the environment.
using JuMP, LinearAlgebra, NCTSSoS, NCTSSoS.Hermiferro, Mosek, MosekTools
const JSON = NCTSSoS.Hermiferro.JSON
const MOI = JuMP.MOI

function ring(sites, U, flux)
    registry, ((up, ud), (dn, dd)) = create_fermionic_variables([
        ("up", 1:sites), ("dn", 1:sites)])
    bonds = [ud[i] * up[mod1(i + 1, sites)] for i in 1:sites]
    hops = [bonds[i] + dd[i] * dn[mod1(i + 1, sites)] for i in 1:sites]
    phase = cis(flux / sites)
    hopping = iszero(flux) ? -sum(h + h' for h in hops) :
        -sum(phase * h + conj(phase) * h' for h in hops)
    interaction = sum((ud[i]*up[i]) * (dd[i]*dn[i]) for i in 1:sites)
    return polyopt(hopping + U * interaction, registry), bonds
end

function fixture(name)
    if name == "flux3"
        # No zero one-particle levels at this flux. The occupied orbitals
        # determine every hopping correlation of the unique Slater state.
        return (; sites=3, U=0., flux=2pi/3, order=1, sparse=false)
    elseif name == "sparse4"
        return (; sites=4, U=4., flux=0., order=3, sparse=true)
    elseif name == "dense4"
        return (; sites=4, U=4., flux=0., order=2, sparse=false)
    elseif name == "flux5"
        return (; sites=5, U=4., flux=2pi/3, order=3, sparse=true)
    end
    error("unknown fixture $name")
end

function slater_reference(sites, flux)
    hopping = zeros(ComplexF64, sites, sites)
    for i in 1:sites
        j = mod1(i+1, sites)
        hopping[i,j] -= cis(flux/sites)
        hopping[j,i] -= cis(-flux/sites)
    end
    spectrum = eigen(Hermitian(hopping))
    @assert minimum(abs, spectrum.values) > 1e-6
    filled = spectrum.vectors[:, spectrum.values .< 0]
    bonds = [dot(filled[i,:], filled[mod1(i+1, sites),:]) for i in 1:sites]
    return 2 * sum(filter(<(0), spectrum.values)), bonds
end

function optimizer(arm, seconds)
    if arm == "native"
        return optimizer_with_attributes(NCTSSoS.Hermiferro.SOSOptimizer, MOI.Silent() => true, MOI.TimeLimitSec() => seconds)
    end
    arm == "stock" || error("unknown solver $arm")
    return optimizer_with_attributes(Mosek.Optimizer, MOI.Silent() => true,
        "MSK_IPAR_NUM_THREADS" => 1, MOI.TimeLimitSec() => seconds,
        "MSK_DPAR_INTPNT_CO_TOL_PFEAS" => 1e-10,
        "MSK_DPAR_INTPNT_CO_TOL_DFEAS" => 1e-10,
        "MSK_DPAR_INTPNT_CO_TOL_REL_GAP" => 1e-10,
        "MSK_DPAR_INTPNT_CO_TOL_INFEAS" => 1e-10)
end

function audit_moments(moment, result, bonds, case, moments)
    moments === nothing && error("solver returned no native moment map")
    evaluate(p) = sum((c * moments[symmetric_canon(m)]
                       for (c, m) in NCTSSoS.simplify(p)); init=0im)
    energy = evaluate(moment.objective)
    adjoint_error = maximum(abs(evaluate(adjoint(Polynomial(m))) - conj(moments[key]))
        for (key, m) in moment.linear.key_to_monomial)
    min_eigenvalue, zero_error, hermitian_error = 0., 0., 0.
    for (cone, polynomial) in moment.constraints
        values = map(evaluate, polynomial)
        if cone == :Zero
            zero_error = max(zero_error, maximum(abs, values))
        elseif cone in (:PSD, :HPSD)
            hermitian_error = max(hermitian_error, maximum(abs, values-values'))
            min_eigenvalue = min(min_eigenvalue, eigmin(Hermitian((values+values')/2)))
        else
            error("unexpected source cone $cone")
        end
    end
    observed = evaluate.(bonds)
    residuals = [abs(energy-result.objective), abs(moments[moment.linear.identity]-1),
                 adjoint_error, zero_error, hermitian_error, -min_eigenvalue]
    exact_error = nothing
    if case.U == 0
        reference, correlations = slater_reference(case.sites, case.flux)
        exact_error = max(abs(energy-reference), maximum(abs, observed-correlations))
        push!(residuals, exact_error)
    end
    imag_bond = maximum(abs ∘ imag, observed)
    return (; accepted=maximum(residuals) <= 1e-8 && (case.flux == 0 || imag_bond > 1e-5),
        moments=length(moments), blocks=length(moment.linear.psd_blocks_lin), energy=real(energy),
        adjoint_error, min_eigenvalue, zero_error, hermitian_error,
        max_imaginary_bond=imag_bond, bond_re=real.(observed), bond_im=imag.(observed), exact_error)
end

function run_trial(arm, case, pop, bonds, seconds)
    config = SolverConfig(optimizer=optimizer(arm,seconds), order=case.order,
        ts_algo=case.sparse ? MMD() : NoElimination())
    start = time_ns()
    result = cs_nctssos(pop, config; dualize=true, representation=arm == "native" ? :complex : :real)
    elapsed = (time_ns()-start)*1e-9
    model = result.model
    status = termination_status(model)
    kernel = nothing
    rank_removed = nothing
    native_seconds = nothing
    diagnostics = nothing
    audit = nothing
    extraction_seconds = nothing
    if arm == "native"
        answer = unsafe_backend(model).result
        kernel = answer["kkt_backend"]
        rank_removed = answer["equality_rows_removed"]
        native_seconds = answer["seconds"]
        diagnostics = answer["diagnostics"]
        start_extract = time_ns()
        moments = sos_moments(result)
        extraction_seconds = (time_ns()-start_extract)*1e-9
        sp = result.sparsity
        mp = NCTSSoS.moment_relax(pop, sp.corr_sparsity, sp.cliques_term_sparsities)
        audit = audit_moments(mp, result, bonds, case, moments)
    end
    return (; accepted=status==MOI.OPTIMAL && (audit===nothing || audit.accepted),
        status=string(status), objective=result.objective, optimizer_seconds=solve_time(model),
        end_to_end_seconds=elapsed, extraction_seconds, native_seconds, kernel, rank_removed, diagnostics, audit)
end

function main(args)
    length(args) in (4,5,6) || error("usage: integrated.jl CASE OUTPUT ROUNDS SECONDS [native|stock|both] [START]")
    name, output = args[1:2]
    rounds, seconds = parse(Int,args[3]), parse(Float64,args[4])
    arm = length(args)>=5 ? args[5] : "both"
    start_at = length(args)==6 ? parse(Int,args[6]) : 0
    rounds >= start_at >= 0 && seconds > 0 || error("invalid run range or time limit")
    ispath(output) && error("output already exists: $output")
    BLAS.set_num_threads(1)
    case = fixture(name)
    pop, bonds = ring(case.sites,case.U,case.flux)
    mosek_version = join(Mosek.getversion(), ".")
    all_ok = true
    open(output, "w") do io
        for i in start_at:rounds
            arms = arm=="both" ? (iseven(i) ? ("native","stock") : ("stock","native")) : (arm,)
            energies = Float64[]
            for which in arms
                row = try
                    run_trial(which,case,pop,bonds,seconds)
                catch err
                    err isa InterruptException && rethrow()
                    (; accepted=false, error=sprint(showerror,err,catch_backtrace()))
                end
                all_ok &= row.accepted
                hasproperty(row,:objective) && push!(energies,row.objective)
                println(io, JSON.json((; case=name, platform=Sys.MACHINE, julia=string(VERSION),
                    mosek_version, round=i, warmup=i==0, arm=which, row...)))
                flush(io)
            end
            if length(energies)==2
                all_ok &= abs(energies[1]-energies[2]) <= 1e-8
            end
        end
    end
    return all_ok
end
if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS) ? 0 : 1)
end
