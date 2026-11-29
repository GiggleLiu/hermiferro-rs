#!/usr/bin/env julia
# Experimental native-Hermitian SOS benchmark for the sparse order-three fixture.
include(joinpath(@__DIR__, "export.jl"))
using LinearAlgebra, SparseArrays

const REFERENCE = -4.962559561209501
const CONIC_TOLERANCE = 1e-10
const POLYNOMIAL_TOLERANCE = 1e-8

function native_sos_coefficients(moment)
    linear = moment.linear
    model = Model()
    coefficients_real = [AffExpr(0.0) for _ in linear.moments]
    coefficients_imag = [AffExpr(0.0) for _ in linear.moments]
    for (key, coefficient) in linear.objective_lin
        idx = NCTSSoS._sos_moment_index(linear, key)
        add_to_expression!(coefficients_real[idx], real(coefficient))
        add_to_expression!(coefficients_imag[idx], imag(coefficient))
    end
    for block in linear.psd_blocks_lin
        side = block.size
        gram = @variable(model, [1:side, 1:side] in HermitianPSDCone(),
            set_string_name=false)
        # The stock real lift maps Z to (Z11 + Z22) + im*(Z21 - Z12).
        # Substituting Z = real_lift(gram)/2 makes that multiplier gram.
        for j in 1:side, i in 1:side, (key, coefficient) in block.entries[i, j]
            idx = NCTSSoS._sos_moment_index(linear, key)
            term = -coefficient * gram[i, j]
            add_to_expression!(coefficients_real[idx], real(term))
            add_to_expression!(coefficients_imag[idx], imag(term))
        end
    end
    for constraint in linear.zero_constraints
        multiplier = @variable(model, set_string_name=false)
        for (key, coefficient) in constraint.form
            idx = NCTSSoS._sos_moment_index(linear, key)
            add_to_expression!(coefficients_real[idx], -real(coefficient), multiplier)
            add_to_expression!(coefficients_imag[idx], -imag(coefficient), multiplier)
        end
    end
    return model, coefficients_real, coefficients_imag
end

function signed_adjoint(linear)
    K = typeof(linear.identity)
    partner = Int[]
    phase = Int[]
    for key in linear.moments
        poly = NCTSSoS.simplify(adjoint(Polynomial(linear.key_to_monomial[key])))
        coefficient, monomial = only(poly)
        @assert coefficient in (-1, 1)
        push!(phase, Int(real(coefficient)))
        push!(partner, NCTSSoS._sos_moment_index(linear, NCTSSoS._moment_key(K, monomial)))
    end
    for k in eachindex(partner)
        j = partner[k]
        @assert partner[j] == k && phase[k] * phase[j] == 1
    end
    return partner, phase
end

function orbit_sos(moment)
    linear = moment.linear
    @assert iszero(NCTSSoS.simplify(moment.objective - adjoint(moment.objective)))
    @assert all(item -> NCTSSoS._is_hermitian_poly_matrix(last(item)), moment.constraints)
    model, coefficient_re, coefficient_im = native_sos_coefficients(moment)
    partner, phase = signed_adjoint(linear)
    identity = NCTSSoS._sos_moment_index(linear, linear.identity)
    @assert partner[identity] == identity && phase[identity] == 1
    @objective(model, Max, coefficient_re[identity])

    # A column lists the moment contributions of one real orbit parameter.
    # Re(f*y) = Re(f)*Re(y) - Im(f)*Im(y).
    columns = Vector{Vector{Pair{Int,ComplexF64}}}()
    for k in eachindex(partner)
        j = partner[k]
        (k == identity || j < k) && continue
        if k == j
            direction = phase[k] == 1 ? 1.0 + 0im : 0.0 + 1im
            push!(columns, Pair{Int,ComplexF64}[k => direction])
        else
            push!(columns, Pair{Int,ComplexF64}[k => 1.0 + 0im, j => phase[k] + 0im])
            push!(columns, Pair{Int,ComplexF64}[k => 0.0 + 1im, j => 0.0 - phase[k]*im])
        end
    end

    expressions = AffExpr[]
    for column in columns
        expression = AffExpr(0.0)
        for (key, direction) in column
            add_to_expression!(expression, real(direction), coefficient_re[key])
            add_to_expression!(expression, -imag(direction), coefficient_im[key])
        end
        push!(expressions, expression)
    end
    equalities = @constraint(model, expressions .== 0)
    return (; model, columns, equalities, identity, negative_adjoint_keys=count(==(-1), phase))
end

function canonical_orbit(library, orbit)
    adapter = NCTSSoS.Hermiferro.Optimizer(; library_path=library, engine="ipm")
    indices = MOI.copy_to(adapter, backend(orbit.model))
    document, _, maps = NCTSSoS.Hermiferro.canonicalize(adapter)
    @assert document["source_objective_sign"] == -1
    @assert document["A"]["shape"] == [6_785, 5_901]
    @assert document["zero_rows"] == length(orbit.equalities) == 884
    @assert length(document["blocks"]) == 487
    return document, indices, maps
end

function packed_psd_violation(vector, sides, zero_rows)
    offset = zero_rows
    violation = 0.0
    for side in sides
        matrix = zeros(ComplexF64, side, side)
        for j in 1:side
            for i in 1:j-1
                matrix[i, j] = complex(vector[offset + 1], vector[offset + 2]) / sqrt(2.0)
                offset += 2
            end
            matrix[j, j] = vector[offset + 1]
            offset += 1
        end
        violation = max(violation, -eigmin(Hermitian(matrix, :U)))
    end
    @assert offset == length(vector)
    return violation
end

function constraint_matrix(document)
    coo = document["A"]
    rows, columns = coo["shape"]
    return sparse(Int.(coo["row"]) .+ 1, Int.(coo["col"]) .+ 1,
        Float64.(coo["value"]), rows, columns)
end

function check_full_sos_coefficients(library, moment, document, x)
    model, re, im = native_sos_coefficients(moment)
    identity = NCTSSoS._sos_moment_index(moment.linear, moment.linear.identity)
    @objective(model, Max, re[identity])
    @constraint(model, re[setdiff(eachindex(re), [identity])] .== 0)
    @constraint(model, im .== 0)
    adapter = NCTSSoS.Hermiferro.Optimizer(; library_path=library, engine="ipm")
    MOI.copy_to(adapter, backend(model))
    full = first(NCTSSoS.Hermiferro.canonicalize(adapter))
    e = full["zero_rows"]
    @assert e == 1769 && full["c"] == document["c"] && full["blocks"] == document["blocks"]
    A = constraint_matrix(full)
    @assert A[e+1:end, :] == constraint_matrix(document)[document["zero_rows"]+1:end, :]
    b = Float64.(full["b"][1:e])
    residual = norm(A[1:e, :] * x - b) / (1 + norm(b, Inf))
    return (; rows=e, residual, accepted=isfinite(residual) && residual <= CONIC_TOLERANCE)
end

function conic_orbit_audit(document, response, z)
    A = constraint_matrix(document)
    rows, columns = size(A)
    b, c = Float64.(document["b"]), Float64.(document["c"])
    x, s = Float64.(response["x"]), Float64.(response["s"])
    @assert length(x) == columns && length(s) == rows && all(isfinite, x) && all(isfinite, s)
    e = document["zero_rows"]
    sides = Int.(document["blocks"])
    @assert document["hermitian_blocks"] == collect(0:length(sides)-1)
    primal, dual = dot(c, x), -dot(b, z)
    bscale, cscale = 1 + norm(b, Inf), 1 + norm(c, Inf)
    objective_scale = 1 + abs(primal) + abs(dual)
    residuals = (
        primal_affine=norm(A*x + s - b) / bscale,
        dual_affine=norm(A'*z + c) / cscale,
        primal_cone=max(norm(view(s, 1:e)), packed_psd_violation(s, sides, e)) / bscale,
        dual_cone=packed_psd_violation(z, sides, e) / cscale,
        relative_gap=abs(primal - dual) / objective_scale,
        complementarity=abs(dot(s, z)) / objective_scale,
    )
    offset = document["objective_offset"]
    return (; accepted=all(x -> isfinite(x) && x <= CONIC_TOLERANCE, residuals),
        tolerance=CONIC_TOLERANCE, residuals, primal=primal + offset, dual=dual + offset)
end

function inspect_orbit_response(moment, orbit, document, indices, maps, response)
    solver_solved = response["status"] == get(response, "upstream_status", nothing) == "solved"
    if get(response, "solution_kind", nothing) != "point"
        return (; solver_solved, accepted=false, source_audit=nothing, conic_audit=nothing)
    end
    z = Float64.(response["z"])
    @assert length(z) == length(document["b"]) && all(isfinite, z)
    coordinates = zeros(ComplexF64, length(moment.linear.moments))
    coordinates[orbit.identity] = 1
    for (column, equality) in zip(orbit.columns, orbit.equalities)
        rows, factors = maps[indices[index(equality)]]
        # For max f_identity, canonical c negates that objective. MOI's
        # equality dual is -z and equals the real orbit parameter because
        # each row was built directly as the coefficient of that parameter.
        @assert factors == [-1.0]
        parameter = only(factors) * z[only(rows)]
        for (key, direction) in column
            coordinates[key] += parameter * direction
        end
    end
    moments = Dict(zip(moment.linear.moments, coordinates))
    conic_audit = conic_orbit_audit(document, response, z)
    source_energy = document["source_objective_sign"] * conic_audit.dual
    source_audit = audit_source(moment, moments, source_energy)
    accepted = solver_solved && source_audit.accepted && conic_audit.accepted
    return (; solver_solved, accepted, source_audit, conic_audit, source_energy)
end

function audit_source(moment, moments, energy)
    linear = moment.linear
    @assert length(moments) == length(linear.moments) == 885
    K = typeof(linear.identity)
    function evaluate(poly)
        result = 0.0im
        for (coefficient, monomial) in NCTSSoS.simplify(poly)
            iszero(coefficient) && continue
            result += coefficient * moments[NCTSSoS._moment_key(K, monomial)]
        end
        return result
    end

    polynomial_energy = evaluate(moment.objective)
    adjoint_error(key) = abs(evaluate(adjoint(Polynomial(linear.key_to_monomial[key]))) -
        conj(moments[key]))
    worst_adjoint_error = maximum(adjoint_error, linear.moments)
    worst_orphan_adjoint_error = maximum(adjoint_error, linear.free_keys)
    hermitian_error = 0.0
    zero_error = 0.0
    minimum_eigenvalue = Inf
    block = 0
    for (cone, matrix) in moment.constraints
        values = map(evaluate, matrix)
        if cone == :Zero
            zero_error = max(zero_error, maximum(abs, values))
        elseif cone in (:PSD, :HPSD)
            block += 1
            hermitian_error = max(hermitian_error, maximum(abs, values - values'))
            minimum_eigenvalue = min(minimum_eigenvalue,
                eigmin(Hermitian((values + values') / 2)))
        else
            error("unexpected polynomial cone " * string(cone))
        end
    end
    @assert block == 487
    residuals = (
        normalization = abs(moments[linear.identity] - 1),
        energy = abs(polynomial_energy - energy),
        reference = abs(polynomial_energy - REFERENCE),
        adjoint = worst_adjoint_error,
        orphan_adjoint = worst_orphan_adjoint_error,
        hermitian = hermitian_error,
        psd = max(0.0, -minimum_eigenvalue),
        zero_matrix = zero_error,
    )
    accepted = all(x -> isfinite(x) && x <= POLYNOMIAL_TOLERANCE, residuals)
    return (; accepted, tolerance=POLYNOMIAL_TOLERANCE, residuals, checked_psd_blocks=block,
        checked_moments=length(moments), checked_orphans=length(linear.free_keys))
end

function run_benchmark(action, library, model_path, response_path)
    moment = order3_moment()
    @assert length(moment.linear.moments) == 885
    @assert length(moment.linear.free_keys) == 662
    orbit = orbit_sos(moment)
    document, indices, maps = canonical_orbit(library, orbit)
    if action == "export"
        write(model_path, NCTSSoS.Hermiferro.JSON.json(document))
        return (; accepted=true, nctssos_revision=REVISION, model_sha256=file_hash(model_path),
            matrix_shape=document["A"]["shape"], equality_rows=document["zero_rows"],
            orbit.negative_adjoint_keys)
    end

    @assert document == NCTSSoS.Hermiferro.JSON.parsefile(model_path) "Stored and rebuilt models differ"
    response = NCTSSoS.Hermiferro.JSON.parsefile(response_path)
    audit = inspect_orbit_response(moment, orbit, document, indices, maps, response)
    full_sos = if get(response, "solution_kind", nothing) == "point"
        check_full_sos_coefficients(library, moment, document, Float64.(response["x"]))
    else
        (; accepted=false)
    end
    return (; audit..., full_sos, accepted=audit.accepted && full_sos.accepted,
        nctssos_revision=REVISION, model_sha256=file_hash(model_path),
        response_sha256=file_hash(response_path), orbit.negative_adjoint_keys,
        solver_status=response["status"], upstream_status=get(response, "upstream_status", nothing),
        kkt_backend=get(response, "kkt_backend", nothing), iterations=get(response, "iterations", nothing),
        seconds=get(response, "seconds", nothing))
end

valid_args = (length(ARGS) == 3 && ARGS[1] == "export") ||
    (length(ARGS) == 4 && ARGS[1] == "audit")
valid_args || error("Usage: julia native_sos.jl export LIB MODEL | audit LIB MODEL RESPONSE")
action, library, model_path = ARGS[1], realpath(ARGS[2]), abspath(ARGS[3])
response_path = action == "audit" ? realpath(ARGS[4]) : nothing
BLAS.set_num_threads(1)
report = redirect_stdout(stderr) do
    load_order3_example(pinned_checkout())
    Base.invokelatest(run_benchmark, action, library, model_path, response_path)
end
println(NCTSSoS.Hermiferro.JSON.json(report, 2))
exit(report.accepted ? 0 : 1)
