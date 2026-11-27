# The identity has coordinate 1 and value 1. Each remaining coordinate is a
# real moment parameter. For m† = phase * n, E(n) = conj(phase) * conj(E(m)).
function _native_sos_coordinates(L::MomentLinearData{K,C}) where {K,C}
    n = length(L.moments)
    partners = Vector{Int}(undef, n)
    phases = Vector{C}(undef, n)
    for (i, key) in enumerate(L.moments)
        adjoint_poly = simplify(adjoint(Polynomial(L.key_to_monomial[key])))
        length(adjoint_poly.terms) == 1 || return nothing
        coefficient, monomial = only(adjoint_poly)
        phase = _moment_linear_unit_phase(C, coefficient)
        phase === nothing && return nothing
        j = get(L.moment_index, _moment_key(K, monomial), 0)
        iszero(j) && return nothing
        partners[i] = j
        phases[i] = phase
    end

    identity = _sos_moment_index(L, L.identity)
    partners[identity] == identity && isone(phases[identity]) || return nothing

    inactive = 1 => zero(C)
    coordinates = fill((inactive, inactive), n)
    coordinates[identity] = (1 => one(C), inactive)
    n_coordinates = 1
    for i in eachindex(partners)
        j = partners[i]
        phase = phases[i]
        partners[j] == i && phases[j] == phase || return nothing
        (i == identity || j < i) && continue
        n_coordinates += 1
        if i == j
            # Pick a direction d satisfying conj(d) = phase * d.
            direction = phase == -1 ? convert(C, im) : one(C) + conj(phase)
            phase == 1 && (direction = one(C))
            coordinates[i] = (n_coordinates => direction, inactive)
        else
            coordinates[i] = (n_coordinates => one(C), (n_coordinates + 1) => convert(C, im))
            coordinates[j] = (n_coordinates => conj(phase), (n_coordinates + 1) => -im * conj(phase))
            n_coordinates += 1
        end
    end
    return coordinates, n_coordinates
end

function _native_sos_gram!(matches, model, block, L, coordinates)
    gram = _declare_psd_block_variable!(model, block.meta.cone, block.size)
    for j in 1:block.size, i in 1:j
        gram_re, gram_im = real(gram[i, j]), imag(gram[i, j])
        weight = i == j ? 1 : 2
        for (key, coefficient) in block.entries[i, j]
            for (row, direction) in coordinates[_sos_moment_index(L, key)]
                iszero(direction) && continue
                projected = coefficient * direction
                # Re(conj(G[i,j]) * H[i,j]) pairs the Gram and moment matrices.
                add_to_expression!(matches[row], -weight * real(projected), gram_re)
                add_to_expression!(matches[row], -weight * imag(projected), gram_im)
            end
        end
    end
    return nothing
end

function _project_native_sos_form!(projected, form, L, coordinates)
    empty!(projected)
    for (key, coefficient) in form
        for (row, direction) in coordinates[_sos_moment_index(L, key)]
            iszero(direction) && continue
            projected[row] = get(projected, row, zero(coefficient)) + coefficient * direction
        end
    end
    return nothing
end

function _native_sos_zero!(matches, model, projected, part)
    any(value -> !iszero(part(value)), values(projected)) || return nothing
    multiplier = @variable(model, set_string_name=false)
    for (row, coefficient) in projected
        add_to_expression!(matches[row], -part(coefficient), multiplier)
    end
    return nothing
end

function _sos_dualize_native(mp::MomentProblem)
    L = mp.linear
    C = _sos_coeff_type(L)
    C <: Complex || return nothing
    RC = _sos_real_type(L)
    iszero(mp.objective - adjoint(mp.objective)) || return nothing
    for (cone, mat) in mp.constraints
        cone in (:Zero, :PSD, :HPSD) || return nothing
        _is_hermitian_poly_matrix(mat) || return nothing
    end

    orbit_data = _native_sos_coordinates(L)
    orbit_data === nothing && return nothing
    coordinates, n_coordinates = orbit_data
    model = GenericModel{RC}()
    matches = [zero(GenericAffExpr{RC,GenericVariableRef{RC}}) for _ in 1:n_coordinates]
    projected = Dict{Int,C}()

    _project_native_sos_form!(projected, L.objective_lin, L, coordinates)
    for (row, coefficient) in projected
        add_to_expression!(matches[row], real(coefficient))
    end

    for block in L.psd_blocks_lin
        _native_sos_gram!(matches, model, block, L, coordinates)
        if block.meta.cone == :PSD
            # A real PSD block also requires zero imaginary entries.
            for j in 1:block.size, i in 1:j-1
                _project_native_sos_form!(projected, block.entries[i, j], L, coordinates)
                _native_sos_zero!(matches, model, projected, imag)
            end
        end
    end

    K = typeof(L.identity)
    for (cone, mat) in mp.constraints
        cone == :Zero || continue
        # Use the original entry so the adjoint phase in its real and imaginary
        # parts is supplied by the physical moment coordinates.
        for j in axes(mat, 2), i in 1:j
            form = _linearize_moment_polynomial(K, C, mat[i, j])
            _project_native_sos_form!(projected, form, L, coordinates)
            _native_sos_zero!(matches, model, projected, real)
            i == j || _native_sos_zero!(matches, model, projected, imag)
        end
    end

    @objective(model, Max, first(matches))
    equalities = @constraint(model, matches[2:end] .== 0)
    moment_keys = L.moments
    model.ext[:NCTSSoS_sos_moments] = function (result_index)
        # The conic dual of max f₀ subject to fᵢ = 0 minimizes the original
        # moment objective with the equality dual as the moment parameter.
        parameters = RC[one(RC); [dual(eq; result=result_index) for eq in equalities]]
        return Dict(
            key => sum(parameters[row] * direction for (row, direction) in coordinates[idx])
            for (idx, key) in enumerate(moment_keys)
        )
    end
    return SOSProblem(model, length(L.moments))
end
