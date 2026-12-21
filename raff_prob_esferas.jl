using LinearAlgebra

function maga_sort(P::Matrix{Float64})
    m, n = size(P)
    M = zeros(n+2, n+2)
    D = Matrix{Float64}(undef, m, n+2)

    M[1:n, 1:n] = I(n)
    M[n+2, n+1] = -1.0
    M[n+1, n+2] = -1.0 

    for i in 1:m
        p_i = P[i, :]
        D[i, 1:n] = p_i
        D[i, n+1] = 0.5 * norm(p_i)^2
        D[i, n+2] = 1.0
    end 

    T = (1/m) * D' * D * M
    F = eigen(T)
    vals = real.(F.values)
    vecs = real.(F.vectors)
        
    return (vecs[:, 2], vecs[:, 3], vals[2], vals[3])
 
end

function sort_final(P::Matrix{Float64}, k::Int, S; ϵ::Float64)
    m, n = size(P) 
    res = zeros(m)
    M = zeros(n+2, n+2)
    M[1:n, 1:n] = I(n)
    M[n+2, n+1] = -1.0
    M[n+1, n+2] = -1.0 

    u = S[1] / sqrt(dot(S[1], M * S[1]))
    

    if abs(S[3] - S[4]) < ϵ 
        v = S[2] / sqrt(dot(S[2], M * S[2]))
        for i in 1:m
            p = P[i, :]
            res[i] = 0.5 * ((dot(p, u[1:n]) - u[n+1] - 0.5 * norm(p)^2 * u[n+2])^2 + (dot(p, v[1:n]) - v[n+1] - 0.5 * norm(p)^2 * v[n+2])^2)
        end
    else 
        for i in 1:m
            p = P[i, :]
            res[i] = (dot(p, u[1:n]) - u[n+1] - 0.5 * norm(p)^2 * u[n+2])^2
        end
    end

    ind_ord = sortperm(res)
    ind_k_men = ind_ord[1:k]
    P_men = P[ind_k_men, :]
    soma_res = sum(res[ind_k_men])

    return P_men, ind_k_men, soma_res, res

end

function transphere(np)
    npnorm = np / np[end]
    centernp = npnorm[1:end-2]
    hj = push!(centernp, √(norm(centernp, 2)^2 - 2.0 * npnorm[end-1]))
    return hj
end


function classification_lovo(S)
    x = transphere(S[1])

    if abs(S[3] - S[4]) < 1.0
        if 1/x[end] < 1.0e-3
            return "Line"
        end
        return "Circle"
    else
        if 1/x[end] < 1.0e-3
            return "Plane"
        end
        return "Sphere"
    end     
    
end

function LOVO_TRUE(P::Matrix{Float64}, k::Int; ϵ=1.0e-4, max_iter::Int=50)
    S = maga_sort(P)
    ordres = sort_final(P, k, S, ϵ=Inf)
    iter1 = 1
    antres = Inf

    while abs(ordres[3] - antres) > ϵ && iter1 < max_iter
        antres = ordres[3]
        S = maga_sort(ordres[1])
        ordres = sort_final(P, k, S, ϵ=Inf)
        iter1 += 1
    end
    S_final = maga_sort(ordres[1])
    Z = classification_lovo(S_final)

    if Z == "Circle" || Z == "Line"
        sres = sort_final(P, k, S_final, ϵ=1.0)
        return Z, S_final, iter1, sres[3], sres[4], S_final[3], S_final[4]
    else
        S = maga_sort(P)
        ordres = sort_final(P, k, S, ϵ=-1.0)
        iter2 = 1
        antres = Inf
        while abs(ordres[3] - antres) > ϵ && iter2 < max_iter
            antres = ordres[3]
            S = maga_sort(ordres[1])
            ordres = sort_final(P, k, S,ϵ=-1.0)
            iter2 += 1
        end
        S_final = maga_sort(ordres[1])
        sres = sort_final(P, k, S_final, ϵ=1.0)
        Z = classification_lovo(S_final)
        return Z, S_final, iter1+iter2, sres[3], sres[4], S_final[3], S_final[4]
    end
end

function filtro(P::Matrix{Float64})
    m = size(P, 1)
    k_min = div(m, 2)
    k_max = m
    s = k_max - k_min + 1
    ks = collect(k_min:k_max)
    classes = fill("", s)
    modelos = Vector{Any}(undef, s)
    somas = fill(Inf, s)
    residuos = Vector{Vector{Float64}}(undef, s)
    valido = trues(s)

    for i in 1:s
        k = ks[i]
        lv = LOVO_TRUE(P, k)
        classes[i] = lv[1]
        modelos[i] = lv[2]
        somas[i] = lv[4]
        residuos[i] = lv[5]
    end

    for i in 1:s-1
        for j in i+1:s
            if somas[i] > somas[j]
                valido[i] = false
                break
            end
        end
    end

    menor_soma = Inf
    i_til = 0

    for i in 1:s-1
        if valido[i] == true && somas[i] < menor_soma
            menor_soma = somas[i]
            i_til = i
        end
    end

    if i_til != 0
        if somas[i_til] < somas[s]
            a = count(residuos[i_til] .< residuos[s])
            if a >= m/2
                valido[s] = false
            end
        end
    end

    return ks, classes, modelos, somas, residuos, valido
end

function matriz_similaridade(modelos, participa::AbstractVector{Bool}, pos::Int)
    s = length(modelos)
    M = fill(Inf, s, s)
    for i in 1:s
        if participa[i]
        M[i, i] = 0.0
        for j in (i+1):s
            if participa[j]
            u_i = modelos[i][pos]
            u_j = modelos[j][pos]
            d = min(norm(u_i - u_j), norm(u_i + u_j))
            M[i, j] = M[j, i] = d
            end
        end
        end 
    end

    return M
end

function votacao(M, k_max::Int)
    s = size(M, 1)
    votos = zeros(Int, s)
    vals = Float64[]
    for i in 2:s
        for j in 1:(i-1)
            if isfinite(M[i, j])
                push!(vals, M[i, j])
            end
        end
    end

    if isempty(vals)
        ϵ = 0.0
    else
        ϵ = minimum(vals) + (sum(vals) / length(vals)) / (1 + √k_max)
    end

    for i in 1:s
        for j in 1:s
            if M[i, j] <= ϵ
                votos[i] += 1
            end
        end
    end

    max_vts = 1
    i_max = 0

    for i in 1:s
        if votos[i] >= max_vts
            max_vts = votos[i]
            i_max = i
        end
    end

    return i_max, votos, ϵ
end

function raff(P::Matrix{Float64})

    ks, classes, modelos, somas, residuos, valido = filtro(P)
    s = length(ks)
    k_max = ks[end]
    part_c2 = [valido[i] && (classes[i] == "Circle" || classes[i] == "Line") for i in 1:s]
    prop_c2 = count(c -> c == "Circle" || c == "Line", classes) / s

    if prop_c2 >= 0.40 && any(part_c2)
        part1 = part_c2
    else
        part1 = valido
    end

    M1 = matriz_similaridade(modelos, part1, 1)
    i1, votos1, ϵ1 = votacao(M1, k_max)

    if i1 == 0
        idx = s
    elseif classes[i1] == "Sphere" || classes[i1] == "Plane"
        idx = i1
    else
        part2 = falses(s)
        for i in 1:s
            if valido[i] && (classes[i] == "Circle" || classes[i] == "Line") && M1[i1, i] <= ϵ1
                part2[i] = true
            end
        end
        M2 = matriz_similaridade(modelos, part2, 2)
        i2, votos2, ϵ2 = votacao(M2, k_max)
        if i2 == 0
            idx = i1
        else
            idx = i2
        end
    end
    return classes[idx], modelos[idx], ks[idx]
end




"SCRIPT DE AVALIAÇÃO"

using LinearAlgebra
using Printf
using Statistics

# 1. Leitura dos arquivos .csv da base GeometricFittingProblems
function ler_matriz_csv(caminho::String)
    conteudo = read(caminho, String)
    m_data = match(r"(?ims)^\s*\"?data\"?\s*[:;,\t]+\s*\"?\[([^\]]+)\]", conteudo)
    isnothing(m_data) && error("Campo 'data' não encontrado em: $caminho")

    bloco = replace(m_data.captures[1], '"' => "")
    linhas = filter(!isempty, strip.(split(bloco, ';')))
    m = length(linhas)
    primeira = parse.(Float64, split(linhas[1], r"[\s,]+", keepempty = false))
    n = length(primeira)

    P = Matrix{Float64}(undef, m, n)
    P[1, :] .= primeira
    for i in 2:m
        P[i, :] .= parse.(Float64, split(linhas[i], r"[\s,]+", keepempty = false))
    end
    return P
end

function ler_problema_csv(caminho::String)
    conteudo = read(caminho, String)
    P = ler_matriz_csv(caminho)
    m = size(P, 1)

    m_nout = match(r"(?im)\bnout\b\s*[,;:\t\"']*\s*(\d+)", conteudo)
    if !isnothing(m_nout)
        nout = parse(Int, m_nout.captures[1])
    else
        m_fn = match(r"_(\d+)\.csv$"i, basename(caminho))
        nout = isnothing(m_fn) ? 0 : parse(Int, m_fn.captures[1])
    end

    m_noise = match(r"(?im)\bnoise\b\s*[,;:\t\"']*\s*(true|false)", conteudo)
    if !isnothing(m_noise)
        noise = lowercase(m_noise.captures[1]) == "true"
    else
        noise = occursin("noise_on", lowercase(caminho))
    end

    m_sol = match(r"(?im)\bsolution\b[^\n\r\[]*\[([^\]]+)\]", conteudo)
    isnothing(m_sol) && error("Campo 'solution' não encontrado em: $caminho")
    sol_str = replace(m_sol.captures[1], '"' => "")
    solution = parse.(Float64, split(sol_str, r"[\s,;]+", keepempty = false))

    m_mod = match(r"(?im)^\s*\"?model\"?\s*[:;,\t]+[\s\"]*(.+)$", conteudo)
    model_str = isnothing(m_mod) ? "" : String(rstrip(m_mod.captures[1], ['"', ' ', '\r', '\n']))

    m_desc = match(r"(?im)^\s*\"?description\"?\s*[:;,\t]+[\s\"]*(.+)$", conteudo)
    desc = Float64[]
    if !isnothing(m_desc)
        for num in eachmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", m_desc.captures[1])
            push!(desc, parse(Float64, num.match))
        end
    end

    return (P = P, npts = m, nout = nout, noise = noise, solution = solution, model_str = model_str, desc = desc)
end

function listar_arquivos_classe(dir_classe::String)
    arquivos = String[]
    !isdir(dir_classe) && return arquivos

    for (root, _, files) in walkdir(dir_classe)
        for f in files
            if endswith(lowercase(f), ".csv")
                arq = joinpath(root, f)
                txt = read(arq, String)
                if occursin(r"(?im)^\s*\"?data\"?\s*[:;,\t]", txt) && occursin(r"(?im)^\s*\"?solution\"?\s*[:;,\t]", txt)
                    push!(arquivos, arq)
                end
            end
        end
    end
    sort!(arquivos)
    return arquivos
end

# 2. Distância euclidiana real e extração dos parâmetros da AGC
function distancias_euclidianas(P::Matrix{Float64}, classe::String, params)
    m = size(P, 1)
    d = Vector{Float64}(undef, m)

    if classe == "Sphere"
        c, r = params
        for i in 1:m
            d[i] = abs(sqrt((P[i,1]-c[1])^2 + (P[i,2]-c[2])^2 + (P[i,3]-c[3])^2) - r)
        end
    elseif classe == "Plane"
        n, dist = params
        for i in 1:m
            d[i] = abs(n[1]*P[i,1] + n[2]*P[i,2] + n[3]*P[i,3] - dist)
        end
    elseif classe == "Line"
        p0, w = params
        for i in 1:m
            vx = P[i,1] - p0[1]; vy = P[i,2] - p0[2]; vz = P[i,3] - p0[3]
            proj = vx*w[1] + vy*w[2] + vz*w[3]
            d[i] = sqrt((vx - proj*w[1])^2 + (vy - proj*w[2])^2 + (vz - proj*w[3])^2)
        end
    elseif classe == "Circle"
        n, c, r = params
        for i in 1:m
            vx = P[i,1] - c[1]; vy = P[i,2] - c[2]; vz = P[i,3] - c[3]
            z_perp = vx*n[1] + vy*n[2] + vz*n[3]
            rx = vx - z_perp*n[1]; ry = vy - z_perp*n[2]; rz = vz - z_perp*n[3]
            d[i] = hypot(z_perp, sqrt(rx^2 + ry^2 + rz^2) - r)
        end
    else
        error("Classe desconhecida: $classe")
    end
    return d
end

function extrair_parametros_agc(classe::String, modelo)
    u = Float64.(modelo[1])
    v = Float64.(modelo[2])

    if classe == "Sphere"
        abs(u[5]) < 1e-12 && return nothing
        c = u[1:3] ./ u[5]
        r2 = dot(c, c) - 2.0 * (u[4] / u[5])
        (!isfinite(r2) || r2 < 0.0) && return nothing
        return (c, sqrt(r2))

    elseif classe == "Plane"
        α = norm(u[1:3])
        α < 1e-12 && return nothing
        return (u[1:3] ./ α, u[4] / α)

    elseif classe == "Line"
        α1 = norm(u[1:3]); α2 = norm(v[1:3])
        (α1 < 1e-12 || α2 < 1e-12) && return nothing
        n1 = u[1:3] ./ α1; d1 = u[4] / α1
        n2 = v[1:3] ./ α2; d2 = v[4] / α2
        w_raw = cross(n1, n2)
        nw = norm(w_raw)
        nw < 1e-12 && return nothing
        w = w_raw ./ nw
        p0 = vcat(n1', n2') \ [d1, d2]
        !all(isfinite, p0) && return nothing
        return (p0, w)

    elseif classe == "Circle"
        β = hypot(u[5], v[5])
        β < 1e-12 && return nothing
        c1 = u[5] / β; c2 = v[5] / β

        π_vec = c2 .* u .- c1 .* v
        α = norm(π_vec[1:3])
        α < 1e-12 && return nothing
        n = π_vec[1:3] ./ α; d = π_vec[4] / α

        s_raw = c1 .* u .+ c2 .* v
        cs = s_raw[1:3] ./ s_raw[5]
        Rs2 = dot(cs, cs) - 2.0 * (s_raw[4] / s_raw[5])

        h = dot(n, cs) - d
        c = cs .- h .* n
        r2 = Rs2 - h^2
        (!isfinite(r2) || r2 < 0.0) && return nothing
        return (n, c, sqrt(r2))
    end
    return nothing
end

# 3. Extração do ground truth (com correção de line3d)
function _avaliar_model_pontos(f, P::Matrix{Float64}, sol::Vector{Float64})
    m = size(P, 1)
    res = Vector{Float64}(undef, m)
    for i in 1:m
        res[i] = norm(f(P[i, :], sol))
    end
    return res
end

function ajustar_referencia_inliers(P_in::Matrix{Float64}, classe_real::String)
    k = size(P_in, 1)
    if classe_real == "Line"
        p0 = vec(mean(P_in, dims = 1))
        F = svd(P_in .- p0')
        return (p0, F.V[:, 1])
    elseif classe_real == "Plane"
        p0 = vec(mean(P_in, dims = 1))
        F = svd(P_in .- p0')
        n = F.V[:, 3]
        return (n, dot(n, p0))
    elseif classe_real == "Sphere"
        A = hcat(2.0 .* P_in, ones(k))
        b = vec(sum(P_in .^ 2, dims = 2))
        θ = A \ b
        c = θ[1:3]
        r = sqrt(max(0.0, θ[4] + dot(c, c)))
        return (c, r)
    elseif classe_real == "Circle"
        p0 = vec(mean(P_in, dims = 1))
        X = P_in .- p0'
        F = svd(X)
        b1, b2, n = F.V[:, 1], F.V[:, 2], F.V[:, 3]
        U = X * b1; V = X * b2
        θ = hcat(2.0 .* U, 2.0 .* V, ones(k)) \ (U .^ 2 .+ V .^ 2)
        cu, cv = θ[1], θ[2]
        r = sqrt(max(0.0, θ[3] + cu^2 + cv^2))
        c = p0 .+ cu .* b1 .+ cv .* b2
        return (n, c, r)
    end
    error("Classe desconhecida: $classe_real")
end

function extrair_ground_truth(
    P::Matrix{Float64}, classe_real::String, sol::Vector{Float64},
    model_str::AbstractString, k_real::Int, desc::Vector{Float64} = Float64[]
)
    if classe_real == "Line" && length(sol) == 4 && length(desc) >= 3
        candidatos_line = Any[]
        norm(desc[1:3]) > 1e-12 && push!(candidatos_line, (sol[1:3], desc[1:3] ./ norm(desc[1:3])))
        norm(sol[1:3])  > 1e-12 && push!(candidatos_line, (desc[1:3], sol[1:3] ./ norm(sol[1:3])))

        melhor_rmse = Inf
        params_real = candidatos_line[1]
        idx_inliers = collect(1:k_real)
        for cand in candidatos_line
            d_all = distancias_euclidianas(P, "Line", cand)
            idx = sortperm(d_all)[1:k_real]
            rmse = sqrt(mean(d_all[idx] .^ 2))
            if rmse < melhor_rmse
                melhor_rmse = rmse; params_real = cand; idx_inliers = idx
            end
        end
        return idx_inliers, params_real, melhor_rmse
    end

    idx_inliers = nothing
    if !isempty(model_str)
        try
            f_mod = Core.eval(Main, Meta.parse(String(model_str)))
            res_real = Base.invokelatest(_avaliar_model_pontos, f_mod, P, sol)
            all(isfinite, res_real) && (idx_inliers = sortperm(res_real)[1:k_real])
        catch
            idx_inliers = nothing
        end
    end

    P_ref = isnothing(idx_inliers) ? P : P[idx_inliers, :]
    agregador = isnothing(idx_inliers) ? median : (v -> sqrt(mean(v .^ 2)))

    candidatos = Any[]
    !isnothing(idx_inliers) && push!(candidatos, ajustar_referencia_inliers(P_ref, classe_real))

    if classe_real == "Sphere" && length(sol) == 4
        push!(candidatos, (sol[1:3], abs(sol[4])))
    elseif classe_real == "Plane"
        if length(sol) == 4
            α = norm(sol[1:3]); n = sol[1:3] ./ α; d0 = sol[4] / α
            push!(candidatos, (n, d0), (n, -d0))
        elseif length(sol) == 6
            n1 = sol[1:3] ./ norm(sol[1:3]); n2 = sol[4:6] ./ norm(sol[4:6])
            push!(candidatos, (n1, dot(n1, sol[4:6])), (n2, dot(n2, sol[1:3])))
        end
    elseif classe_real == "Line" && length(sol) == 6
        w1 = sol[1:3] ./ norm(sol[1:3]); w2 = sol[4:6] ./ norm(sol[4:6])
        push!(candidatos, (sol[4:6], w1), (sol[1:3], w2))
    elseif classe_real == "Circle" && length(sol) == 7
        n1 = sol[1:3] ./ norm(sol[1:3]); n2 = sol[4:6] ./ norm(sol[4:6])
        push!(candidatos, (n1, sol[4:6], abs(sol[7])), (n2, sol[1:3], abs(sol[7])))
    end

    melhor_score = Inf
    params_real = candidatos[1]
    for cand in candidatos
        sc = agregador(distancias_euclidianas(P_ref, classe_real, cand))
        if sc < melhor_score
            melhor_score = sc; params_real = cand
        end
    end

    if isnothing(idx_inliers)
        d_all = distancias_euclidianas(P, classe_real, params_real)
        idx_inliers = sortperm(d_all)[1:k_real]
    end

    d_real_in = distancias_euclidianas(P[idx_inliers, :], classe_real, params_real)
    return idx_inliers, params_real, sqrt(mean(d_real_in .^ 2))
end

# 4. Benchmark completo de classificação e convergência real para o RAFF
function avaliar_convergencia(
    metodo,
    pasta_base::String = "GeometricFittingProblems/classification_lovo";
    tol_sem_ruido::Float64 = 0.1,
    fator_ruido::Float64 = 1.5
)
    pastas = [
        ("circle", "Circle"),
        ("line",   "Line"),
        ("plane",  "Plane"),
        ("sphere", "Sphere")
    ]

    registros = NamedTuple[]

    println("=== Avaliação de Convergência Real: $(nameof(metodo)) ===")
    @printf("Critério -> sem ruído: RMSE <= %.3f | com ruído: RMSE <= max(%.2f * RMSE_real, %.3f)\n\n",
            tol_sem_ruido, fator_ruido, tol_sem_ruido)

    println("Classe   | Total |   Class. (%)    |    Conv. (%)    | Conv|Class | Med RMSE | |k*-kr| | Inliers% | Erros")
    println("-"^106)

    for (subpasta, classe_real) in pastas
        arquivos = listar_arquivos_classe(joinpath(pasta_base, subpasta))
        n_tot = length(arquivos)
        n_cls = 0; n_conv = 0; n_err = 0
        rmses = Float64[]; erros_k = Float64[]; rec_inliers = Float64[]

        for arq in arquivos
            prob = ler_problema_csv(arq)
            P = prob.P
            m = prob.npts
            k_real = m - prob.nout
            idx_inliers, _, rmse_real = extrair_ground_truth(P, classe_real, prob.solution, prob.model_str, k_real, prob.desc)
            limiar = prob.noise ? max(fator_ruido * rmse_real, tol_sem_ruido) : tol_sem_ruido

            try
                out = metodo(P)
                classe_pred = out[1]
                modelo_pred = out[2]
                k_star      = out[3]

                acertou_cls = (classe_pred == classe_real)
                convergiu = false
                rmse_pred = Inf
                inlier_rec = 0.0

                if acertou_cls
                    n_cls += 1
                    params_pred = extrair_parametros_agc(classe_pred, modelo_pred)
                    if !isnothing(params_pred)
                        d_in = distancias_euclidianas(P[idx_inliers, :], classe_pred, params_pred)
                        rmse_pred = sqrt(mean(d_in .^ 2))
                        convergiu = (rmse_pred <= limiar)

                        d_all = distancias_euclidianas(P, classe_pred, params_pred)
                        idx_pred = sortperm(d_all)[1:clamp(k_star, 1, m)]
                        set_real = Set(idx_inliers)
                        inlier_rec = 100.0 * count(i -> i in set_real, idx_pred) / k_real
                    end
                end

                if convergiu
                    n_conv += 1
                    push!(rmses, rmse_pred)
                    push!(erros_k, abs(k_star - k_real))
                    push!(rec_inliers, inlier_rec)
                end

                push!(registros, (
                    arquivo = arq, classe_real = classe_real, classe_pred = classe_pred,
                    acertou_cls = acertou_cls, convergiu = convergiu,
                    rmse_pred = rmse_pred, rmse_real = rmse_real, limiar = limiar,
                    k_star = k_star, k_real = k_real, erro_k = abs(k_star - k_real),
                    inlier_rec = inlier_rec, erro_exec = false
                ))
            catch
                n_err += 1
                push!(registros, (
                    arquivo = arq, classe_real = classe_real, classe_pred = "ERRO",
                    acertou_cls = false, convergiu = false,
                    rmse_pred = Inf, rmse_real = rmse_real, limiar = limiar,
                    k_star = 0, k_real = k_real, erro_k = k_real,
                    inlier_rec = 0.0, erro_exec = true
                ))
            end
        end

        @printf("%-8s | %5d | %3d/%-3d (%6.2f%%) | %3d/%-3d (%6.2f%%) |   %6.2f%%  | %8.4f | %7.2f |  %6.2f%% | %5d\n",
                classe_real, n_tot,
                n_cls, n_tot, 100.0 * n_cls / max(n_tot, 1),
                n_conv, n_tot, 100.0 * n_conv / max(n_tot, 1),
                100.0 * n_conv / max(n_cls, 1),
                isempty(rmses) ? NaN : median(rmses),
                isempty(erros_k) ? NaN : mean(erros_k),
                isempty(rec_inliers) ? NaN : mean(rec_inliers),
                n_err)
    end

    n_tot  = length(registros)
    n_cls  = count(r -> r.acertou_cls, registros)
    n_conv = count(r -> r.convergiu, registros)
    n_err  = count(r -> r.erro_exec, registros)
    conv_r = filter(r -> r.convergiu, registros)

    println("-"^106)
    @printf("%-8s | %5d | %3d/%-3d (%6.2f%%) | %3d/%-3d (%6.2f%%) |   %6.2f%%  | %8.4f | %7.2f |  %6.2f%% | %5d\n\n",
            "TOTAL", n_tot,
            n_cls, n_tot, 100.0 * n_cls / max(n_tot, 1),
            n_conv, n_tot, 100.0 * n_conv / max(n_tot, 1),
            100.0 * n_conv / max(n_cls, 1),
            isempty(conv_r) ? NaN : median(r.rmse_pred for r in conv_r),
            isempty(conv_r) ? NaN : mean(r.erro_k for r in conv_r),
            isempty(conv_r) ? NaN : mean(r.inlier_rec for r in conv_r),
            n_err)

    return registros
end


"CHAMAR"

#pasta = "GeometricFittingProblems/classification_lovo"
#reg2 = avaliar_convergencia(raff, pasta);