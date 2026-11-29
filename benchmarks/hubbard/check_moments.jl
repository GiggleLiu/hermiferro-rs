include(joinpath(@__DIR__, "export.jl"))
using LinearAlgebra

const STOCK_ENERGY = -4.962559561209501
const TOLERANCE = 1e-8

function check_moments(library, fixture_path, response_path)
    moment = order3_moment()
    block_count = length(NCTSSoS.Hermiferro.JSON.parsefile(fixture_path)["blocks"])
    policy = block_count == length(moment.linear.psd_blocks_lin) ? :free_variables : :aux_psd_free
    model, extract_monomap = build_jump_model(moment;
        formulation=:psd_blocks, representation=:complex, orphan_policy=policy)

    rebuilt, variables, _ = canonical_data(model, library)
    serialized = sprint(io -> NCTSSoS.Hermiferro.JSON.print(io, rebuilt))
    serialized == read(fixture_path, String) ||
        error("rebuilt conic model differs from the stored fixture")
    cache = backend(model)

    response = NCTSSoS.Hermiferro.JSON.parsefile(response_path)
    response["status"] == "solved" && response["solution_kind"] == "point" ||
        error("response does not contain a solved point")
    point = Float64.(response["x"])
    length(point) == length(variables) && all(isfinite, point) ||
        error("invalid primal solution coordinates")
    columns = Dict(v => i for (i, v) in enumerate(variables))
    lookup(v) = point[columns[cache.model_to_optimizer_map[index(v)]]]

    # The pinned NCTSSoS lowering captures its resolver in the moment extractor.
    # Evaluate its JuMP expressions against the saved primal values.
    resolver = getproperty(extract_monomap, :resolver)
    linear = moment.linear
    moments = Dict(key => JuMP.value(lookup, resolver(key)) for key in linear.moments)
    K = typeof(linear.identity)
    function evaluate(poly)
        result = 0.0im
        for (coefficient, monomial) in NCTSSoS.simplify(poly)
            iszero(coefficient) && continue
            result += coefficient * moments[NCTSSoS._moment_key(K, monomial)]
        end
        return result
    end

    # Read the original polynomial objective and constraint matrices.
    energy = evaluate(moment.objective)
    normalization_error = abs(moments[linear.identity] - 1)
    # Taking the polynomial adjoint preserves signs from fermionic reordering.
    free_keys = Set(linear.free_keys)
    adjoint_errors = [abs(evaluate(adjoint(Polynomial(linear.key_to_monomial[k]))) -
        conj(moments[k])) for k in linear.moments]
    max_adjoint_error, worst = findmax(adjoint_errors)
    max_physical_pivot_adjoint_error = maximum(err for (k, err) in
        zip(linear.moments, adjoint_errors) if k ∉ free_keys)
    max_hermitian_error = 0.0
    max_gram_discrepancy = 0.0
    minimum_eigenvalue = Inf
    max_zero_polynomial_error = 0.0
    nzero_matrices = 0
    block = 0
    for (cone, poly_matrix) in moment.constraints
        evaluated = map(evaluate, poly_matrix)
        if cone == :Zero
            nzero_matrices += 1
            max_zero_polynomial_error = max(max_zero_polynomial_error, maximum(abs, evaluated))
        elseif cone in (:HPSD, :PSD)
            block += 1
            gram = map(expr -> JuMP.value(lookup, expr), resolver.blocks[block])
            max_hermitian_error = max(max_hermitian_error, maximum(abs, evaluated - evaluated'))
            max_gram_discrepancy = max(max_gram_discrepancy, maximum(abs, gram - evaluated))
            minimum_eigenvalue = min(minimum_eigenvalue,
                eigmin(Hermitian((evaluated + evaluated') / 2)))
        else
            error("unexpected source cone: " * string(cone))
        end
    end
    @assert block == length(linear.psd_blocks_lin)
    @assert length(resolver.blocks) == block_count
    stock_error = abs(real(energy) - STOCK_ENERGY)
    response_error = abs(real(energy) - response["primal_objective"])
    residuals = (stock_error, response_error, abs(imag(energy)), normalization_error,
        max_adjoint_error, max_hermitian_error, max_gram_discrepancy,
        max_zero_polynomial_error, max(0.0, -minimum_eigenvalue))
    return (;
        accepted=all(error -> isfinite(error) && error <= TOLERANCE, residuals),
        tolerance=TOLERANCE, exact_fixture_match=true, orphan_policy=string(policy),
        fixture_sha256=file_hash(fixture_path), response_sha256=file_hash(response_path),
        nctssos_revision=REVISION,
        canonical_moments=length(moments), orphan_moments=length(linear.free_keys),
        checked_psd_blocks=block, checked_zero_matrices=nzero_matrices,
        polynomial_objective_real=real(energy), polynomial_objective_imaginary=imag(energy),
        stock_mosek_objective=STOCK_ENERGY, stock_objective_error=stock_error,
        saved_primal_objective=response["primal_objective"], saved_objective_error=response_error,
        normalization_error, max_adjoint_error,
        worst_adjoint_moment=repr(linear.moments[worst]),
        worst_adjoint_is_orphan=linear.moments[worst] in free_keys,
        max_physical_pivot_adjoint_error, max_hermitian_error, max_gram_discrepancy,
        minimum_eigenvalue, max_zero_polynomial_error)
end

length(ARGS) == 3 || error("Usage: julia check_moments.jl SDPCORE_LIBRARY FIXTURE RESPONSE")
library, fixture, response = realpath.(ARGS)
BLAS.set_num_threads(1)
result = redirect_stdout(stderr) do
    load_order3_example(pinned_checkout())
    Base.invokelatest(check_moments, library, fixture, response)
end
println(NCTSSoS.Hermiferro.JSON.json(result, 2))
exit(result.accepted ? 0 : 1)
