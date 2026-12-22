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

function filtro(P::Matrix{Float64}; k_min::Int=div(size(P,1),2), k_max::Int=size(P,1))
    m = size(P, 1)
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

function raff(P::Matrix{Float64};out_min::Int=0, out_max::Int=size(P,1)-div(size(P,1),2))
    m = size(P,1)
    k_min = m - out_max
    k_max = m - out_min
    ks, classes, modelos, somas, residuos, valido = filtro(P, k_min=k_min, k_max=k_max)
    s = length(ks)
    k_max = ks[end]
    part_c2 = [valido[i] && (classes[i] == "Circle" || classes[i] == "Line") for i in 1:s]
    c1 = count(c -> c == "Sphere", classes) 
    c2 = count(c -> c == "Plane", classes) 
    c3 = count(c -> c == "Circle", classes) 
    c4 = count(c -> c == "Line", classes) 

    c = max(c1, c2, c3, c4)

    if (c == c3 || c == c4) && any(part_c2)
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

    k_star = ks[idx]
    ord = sortperm(residuos[idx])
    idx_outliers = sort(ord[(k_star+1):end])
    n_out = length(idx_outliers)

    return classes[idx], modelos[idx], n_out, idx_outliers
end
