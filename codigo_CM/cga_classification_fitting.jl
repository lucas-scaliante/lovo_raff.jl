
using DelimitedFiles, LinearAlgebra

"""
    FitProbType

It is an immutable type used by main functions of this package.

"""
struct FitProbType
    name::String
    data::Array{Float64,2}
    npts::Int
    nout::Int
    model::Function
    dim::Int
    cluster::Bool
    noise::Bool
    solution::Array{Float64,1}
    description::String
    sandbox::Vector{Vector{Any}}
    function FitProbType(_name, _data, _npts, _nout, _model, _dim, _cluster, _noise, _solution, _description)
        new(_name, _data, _npts, _nout, _model, _dim, _cluster, _noise, _solution, _description, [["NONE"]])
    end
end

"""
    FitProbType

It is an immutable type used for control the output of functions related to this package.
"""
struct FitOutputType
    object::String 
    solution::Vector{Vector{Float64}}
    res::Float64
end


"""
    load_problem(filename::String)

This function is used to load a problem from a csv file and convert to FitProbType. It is an important function because FitProbType is the unique supported format in this package. 

# Examples
```
julia-repl

julia> prob = load_problem("line3d_-0.2_6.4_-4.0_0.csv")
```
returns a FitProbType
"""
function load_problem(filename::String)
    prob_matrix = readdlm(filename, ':')
    (m, n) = size(prob_matrix)
    if m == 10
        return FitProbType(prob_matrix[1, 2], eval(Meta.parse(prob_matrix[2, 2])), prob_matrix[3, 2], prob_matrix[4, 2], eval(Meta.parse(prob_matrix[5, 2])), prob_matrix[6, 2], prob_matrix[7, 2], prob_matrix[8, 2], eval(Meta.parse(prob_matrix[9, 2])), prob_matrix[10, 2])
    elseif m == 11
        return FitProbType(prob_matrix[1, 2], eval(Meta.parse(prob_matrix[2, 2])), prob_matrix[3, 2], prob_matrix[4, 2], eval(Meta.parse(prob_matrix[5, 2])), prob_matrix[6, 2], prob_matrix[7, 2], prob_matrix[8, 2], eval(Meta.parse(prob_matrix[9, 2])), prob_matrix[10, 2], eval(Meta.parse(prob_matrix[11, 2])))
    else
        error("No type identified!!")
    end
end

"""
    cga_classification_fitting(prob::FitProbType;ε1=1.0e-3,ε2=1.0e0,ε3=1.0e0)

This is the main function and it is used to classify and, in the time, promote the fitting. 

# Examples 
```
julia-repl 

julia> prob = load_problem("line3d_-0.2_6.4_-4.0_0.csv")

julia> s = cga_classification_fitting(prob)

```
returns a FitOutputType

If you want to plot the solution, just run the commands.

```
julia> draw3d(prob.data,s)

```
"""
function cga_classification_fitting(prob::FitProbType;ε1=1.0e-6,ε2=1.0,ε3=0.5)
    DATA = prob.data 
    (m,n) = size(DATA)

    W = Matrix{Float64}(undef, m, n + 2)
    H = Matrix{Float64}(undef, n + 2, n + 2)

    W[:, 1:n] .= DATA
    W[:, n+1] .= [-0.5 * sum(DATA[i, :] .^ 2) for i = 1:m]
    W[:, n+2] .= -1.0

    for i = 1:n+2
        H[i, i] = sum(W[k, i] * W[k, i] for k = 1:m)
        for j = i+1:n+2
            H[i, j] = sum(W[k, i] * W[k, j] for k = 1:m)
            H[j, i] = H[i, j]
        end

    end 
    
    D = copy(H)
    D[n+1,:] .= -H[n+2,:]
    D[n+2,:] .= -H[n+1,:]

    F = eigen(D)
    display(F)
#    display(norm(F.vectors[:,2][end],2)) 
#    xnorm = (1.0 / (F.vectors[:, 2][end-1])) * F.vectors[:, 2]
#    center = xnorm[1:end-2]
#    r = √(sum(center .^ 2) - 2.0 * xnorm[end])
    
    if abs(F.vectors[:,2][end-1])>ε1 
        if abs(F.values[2]-F.values[3]) < ε2*m  
            return FitOutputType("Circle",[F.vectors[:,2],F.vectors[:,3]],F.values[2]+F.values[3])
        else 
            return FitOutputType("Sphere",[F.vectors[:,2]],F.values[2])
        end 
    else 
        A3 = H[1:n,1:n]
        u = H[1:n,n+2]
        a44 = H[n+2,n+2]
        E = eigen(A3-(u*u')/a44)
        
        if abs(E.values[1]-E.values[2])<ε3*m 
            return FitOutputType("Line",[[E.vectors[:,1];(u'*E.vectors[:,1])/a44;0.0],[E.vectors[:,2];(u'*E.vectors[:,2])/a44;0.0]],E.values[1]+E.values[2])
        else 
            return FitOutputType("Plane",[[E.vectors[:,1];(u'*E.vectors[:,1])/a44;0.0]],E.values[1])
        end
    end

end

