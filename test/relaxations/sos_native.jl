using Test, NCTSSoS, JuMP

@testset "Native Hermitian SOS" begin
    moment_key(monomial) = symmetric_canon(NCTSSoS.expval(monomial))
    function expectation(poly, moments)
        return sum(c * moments[moment_key(m)] for (c, m) in simplify(poly); init=0.0im)
    end

    @testset "Pauli phases through cs_nctssos" begin
        reg, (x, y, z) = create_pauli_variables(1:1)
        objective = 1.0 * x[1] + 2.0im * (x[1] * y[1])
        config = SolverConfig(optimizer=SOLVER, order=1)
        pop = polyopt(objective, reg)
        native = cs_nctssos(pop, config; dualize=true, representation=:complex)
        stock = cs_nctssos(pop, config; dualize=true)

        cone = JuMP.MOI.HermitianPositiveSemidefiniteConeTriangle
        types = JuMP.MOI.get(JuMP.backend(native.model), JuMP.MOI.ListOfConstraintTypesPresent())
        @test any(last(pair) == cone for pair in types)
        @test num_variables(native.model) < num_variables(stock.model)
        @test native.objective ≈ -sqrt(5.0) atol=1e-6
        @test native.objective ≈ stock.objective atol=1e-6
        @test native.n_unique_moment_matrix_elements == stock.n_unique_moment_matrix_elements

        moments = sos_moments(native)
        @test sos_moments(native.model) == moments
        @test sos_moments(stock) === nothing
        @test moments[moment_key(one(x[1]))] == 1
        @test moments[moment_key(x[1])] ≈ -1 / sqrt(5) atol=1e-6
        @test moments[moment_key(z[1])] ≈ 2 / sqrt(5) atol=1e-6
        @test expectation(objective, moments) ≈ native.objective atol=1e-6
    end

    @testset "Fermionic adjoints and one-sided moment equalities" begin
        reg, (a, _) = create_fermionic_variables(1:2)
        pair = a[1] * a[2]
        objective = 1.0im * (pair - adjoint(pair))
        config = SolverConfig(optimizer=SOLVER, order=1)
        opts = (; dualize=true, representation=:complex)

        native = cs_nctssos(polyopt(objective, reg), config; opts...)
        moments = sos_moments(native)
        @test native.objective ≈ -1 atol=1e-6
        @test expectation(pair, moments) ≈ 0.5im atol=1e-6
        @test expectation(adjoint(pair), moments) ≈ -0.5im atol=1e-6
        @test abs(moments[moment_key(a[1])]) ≤ 1e-6

        pop = polyopt(objective, reg; moment_eq_constraints=[objective])
        constrained = cs_nctssos(pop, config; opts...)
        @test constrained.objective ≈ 0 atol=1e-6
        @test expectation(objective, sos_moments(constrained)) ≈ 0 atol=1e-6
    end

    @testset "Mixed real and Hermitian PSD cones" begin
        _, (b, b_dag) = create_bosonic_variables(1:1)
        objective = (1.0 + im) * b[1] + (1.0 - im) * b_dag[1]
        P = typeof(objective)
        identity = one(P)
        annihilation = convert(P, 1.0 * b[1])
        creation = adjoint(annihilation)
        real_block = [identity annihilation; creation identity]
        complex_block = [identity (im * annihilation); (-im * creation) identity]
        mp = NCTSSoS.MomentProblem(
            objective,
            [(:PSD, real_block), (:HPSD, complex_block)],
            [one(b[1]), b[1], b_dag[1]],
            3,
        )

        sos = NCTSSoS.sos_dualize(mp; representation=:complex)
        set_optimizer(sos.model, SOLVER)
        optimize!(sos.model)
        NCTSSoS._check_solver_status(sos.model)
        @test objective_value(sos.model) ≈ -2 atol=1e-6
        moments = sos_moments(sos)
        @test moments[moment_key(b[1])] ≈ -1 atol=1e-6
        @test moments[moment_key(b_dag[1])] ≈ -1 atol=1e-6
    end

    @testset "Zero rows eliminate pinned complex coordinates" begin
        _, (b, b_dag) = create_bosonic_variables(1:3)
        u, v, w = (ComplexF64(1) * monomial for monomial in b)
        u_re, u_im = (u + adjoint(u)) / 2, (u - adjoint(u)) / (2im)
        v_re, v_im = (v + adjoint(v)) / 2, (v - adjoint(v)) / (2im)
        w_re = (w + adjoint(w)) / 2
        objective = -u_re - w_re + 7 * u_im + 3 * v_re
        identity = one(objective)
        z = zero(objective)
        cross_term = 2 * u_im + im * (v_re + u_im)
        affine = v_re + w_re - 0.25 * identity
        coupled = u_re + v_im
        redundant = u_im + v_re
        constraints = [
            (:HPSD, [identity u; adjoint(u) identity]),
            (:HPSD, [identity v; adjoint(v) identity]),
            (:HPSD, [identity w; adjoint(w) identity]),
            (:Zero, reshape([redundant], 1, 1)),
            (:Zero, [z cross_term; adjoint(cross_term) z]),
            (:Zero, reshape([affine], 1, 1)),
            (:Zero, reshape([coupled], 1, 1)),
        ]
        mp = NCTSSoS.MomentProblem(objective, constraints, [one(b[1]); b; b_dag], 7)
        sos = NCTSSoS.sos_dualize(mp; representation=:complex)

        # Three 2x2 Hermitian Gram blocks, one affine row and one coupled row.
        @test num_variables(sos.model) == 14
        @test num_constraints(sos.model, AffExpr, JuMP.MOI.EqualTo{Float64}) == 4
        set_optimizer(sos.model, SOLVER)
        optimize!(sos.model)
        NCTSSoS._check_solver_status(sos.model)

        moments = sos_moments(sos)
        @test objective_value(sos.model) ≈ -1.25 atol=1e-6
        @test expectation(objective, moments) ≈ -1.25 atol=1e-6
        @test iszero(imag(moments[moment_key(b[1])]))
        @test iszero(real(moments[moment_key(b[2])]))
        @test moments[moment_key(b[2])] ≈ -1.0im atol=1e-6
        @test real(moments[moment_key(b[3])]) ≈ 0.25 atol=1e-6
        for zero_poly in (cross_term, affine, coupled, redundant)
            @test abs(expectation(zero_poly, moments)) ≤ 1e-6
        end
    end

    @testset "Real and state problems use their real SOS formulations" begin
        reg, (u,) = create_unipotent_variables([("u", 1:1)])
        config = SolverConfig(optimizer=SOLVER, order=1)
        for objective in (1.0 * u[1], 1.0 * ς(u[1]))
            pop = polyopt(objective, reg)
            result = cs_nctssos(pop, config; representation=:complex)
            @test result.objective ≈ -1 atol=1e-6
            @test sos_moments(result) === nothing
        end
    end
end
