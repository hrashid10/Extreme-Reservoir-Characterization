# alpha_sensitivity_one_epoch.jl
# Purpose: scan alpha_coeff values using exactly the same data, initial model,
# and one-epoch minibatch order for each alpha. The goal is to find an alpha
# such that alpha * perm_loss is comparable to pressure_loss.
#
# This script is based on the original PI training script, but it only trains
# for one epoch per alpha value and records raw and scaled loss terms.

using Random
using Statistics: mean, std
using Flux
using Zygote
using DPFEHM
using GaussianRandomFields
using BSON
using PyPlot
using LaTeXStrings
# -----------------------------
# User settings
# -----------------------------
N_train    = 50000
N_val      = 200
num_mon    = 200
λ_cov = 100.0

n           = 51
ns          = (n, n)
sidelength  = 100.0
thickness   = 1.0
num_eig     = 200
num_cells   = n * n

lr             = 1e-4
batchsize      = 5
frac_per_epoch = 0.01
n_epochs       = 1

# Candidate alpha values. Add/remove values as needed.
alpha_values = [ 1e-3,  1e-2, 1e-1, 1.0,  1e1, 1e2]

# Fixed seeds keep all non-alpha factors identical.
dataset_seed = 1256879
model_seed   = 1256879
batch_seed   = 1256879

# -----------------------------
# Grid and physics setup
# -----------------------------
println("  > Generating 2D regular grid ...")
coords, neighbors, areasoverlengths, volumes = DPFEHM.regulargrid2d(
    [-sidelength, -sidelength],
    [ sidelength,  2sidelength],
    ns,
    thickness,
)

steadyhead = 0.0
dirichletnodes = Int[]
dirichleths = zeros(size(coords, 2))
injection_node = 26

for i in 1:size(coords, 2)
    if coords[1, i] == sidelength
        push!(dirichletnodes, i)
        dirichleths[i] = steadyhead
    end
end

for i in 1:size(coords, 2)
    if coords[1, i] == -sidelength
        push!(dirichletnodes, i)
        dirichleths[i] = 10.0
    end
end

for i in 1:size(coords, 2)
    if coords[2, i] == maximum(coords[2, :])
        push!(dirichletnodes, i)
        dirichleths[i] = 0.5
    elseif coords[2, i] == minimum(coords[2, :])
        push!(dirichletnodes, i)
        dirichleths[i] = 0.0
    end
end

injrate = 0.0

Random.seed!(dataset_seed)
monitoring_nodes = sort!(randperm(num_cells)[1:num_mon])
println("    Selected ", num_mon, " monitoring nodes.")

println("  > Building GaussianRandomFields KL basis ...")
σ_cov = 1.0
cov_func = GaussianRandomFields.CovarianceFunction(
                2,
                GaussianRandomFields.Matern(λ_cov, 1; σ = σ_cov)
                )

x_min, x_max = minimum(coords[1, :]), maximum(coords[1, :])
y_min, y_max = minimum(coords[2, :]), maximum(coords[2, :])
x_pts = range(x_min, x_max; length=n)
y_pts = range(y_min, y_max; length=n)

grf = GaussianRandomFields.GaussianRandomField(
    cov_func,
    GaussianRandomFields.KarhunenLoeve(num_eig),
    x_pts,
    y_pts,
)

ϕ_matrix = grf.data.eigenfunc
σ_vec  = grf.data.eigenval
function getQs(Qs, is)
    sum(Qs .* ((collect(1:size(coords, 2)) .== i) for i in is))
end

logKs2Ks_neighbors(Ks) = exp.(0.5 .* (Ks[map(p -> p[1], neighbors)] .+ Ks[map(p -> p[2], neighbors)]))

function solve_bhp(x_pred_i)
    logK_vec = ϕ_matrix * (σ_vec .* Float64.(x_pred_i))
    Q_vec = getQs([injrate], [injection_node])
    Ks_neighbors = logKs2Ks_neighbors(reshape(logK_vec,n,n))
    P_full = DPFEHM.groundwater_steadystate(Ks_neighbors,neighbors,areasoverlengths,dirichletnodes,dirichleths,Q_vec)
    return P_full[monitoring_nodes]
end

function add_white_noise(y; sigma=nothing, rel_std=nothing, snr_db=nothing)
    yy = copy(y)
    if (sigma === nothing) + (rel_std === nothing) + (snr_db === nothing) != 2
        error("Provide exactly one of sigma, rel_std, or snr_db")
    end
    μ = mean(abs, yy)
    σ = sigma !== nothing ? sigma :
        rel_std !== nothing ? rel_std * max(μ, eps()) :
        begin
            rms = sqrt(mean((yy .- mean(yy)).^2))
            rms / (10.0^(snr_db/20))
        end
    return yy .+ σ .* randn(size(yy))
end

println("  > Testing solver once ...")
x_test = randn(Float32, num_eig)
bhp_test = solve_bhp(x_test)
println("    Solver OK. Returned BHP size: ", size(bhp_test))

# -----------------------------
# Generate data once only
# -----------------------------
println("  > Generating ", N_train, " training samples ...")
train_bhps  = Matrix{Float32}(undef, num_mon, N_train)
train_coeff = Matrix{Float32}(undef, num_eig, N_train)

for i in 1:N_train
    x_true = randn(Float32, num_eig)
    bhp_vec = solve_bhp(x_true)
    bhp_vec = add_white_noise(bhp_vec; rel_std=0.1)
    train_bhps[:, i] = Float32.(bhp_vec)
    train_coeff[:, i] = x_true
end
println("    Training data ready.")

println("  > Generating ", N_val, " validation samples ...")
val_bhps  = Matrix{Float32}(undef, num_mon, N_val)
val_coeff = Matrix{Float32}(undef, num_eig, N_val)

for i in 1:N_val
    x_true = randn(Float32, num_eig)
    bhp_vec = solve_bhp(x_true)
    bhp_vec = add_white_noise(bhp_vec; rel_std=0.1)
    val_bhps[:, i] = Float32.(bhp_vec)
    val_coeff[:, i] = x_true
end
println("    Validation data ready.")

# -----------------------------
# Fixed one-epoch batch order
# -----------------------------
M = round(Int, N_train * frac_per_epoch)
Random.seed!(batch_seed)
subset_idx  = randperm(N_train)[1:M]
shuffle_idx = randperm(M)
n_batches   = div(M, batchsize)

println("  > One epoch will use ", M, " samples and ", n_batches, " batches.")

# -----------------------------
# Initial model. Keep a copy so every alpha starts from identical weights.
# -----------------------------
Random.seed!(model_seed)
model0 = Chain(
    Dense(num_mon, 64, relu),
    Dense(64, 64, relu),
    Dense(64, num_eig),
) |> f64

# -----------------------------
# Loss helpers
# -----------------------------
function raw_loss_terms(model, bhps_batch, coeffs_batch)
    B = size(bhps_batch, 2)
    x_pred_mat = model(bhps_batch)

    bhp_loss = sum(map(1:B) do i
        sum((solve_bhp(x_pred_mat[:, i]) .- bhps_batch[:, i]).^2) / num_mon
    end) / B

    perm_loss = sum(map(1:B) do i
        sum((x_pred_mat[:, i] .- coeffs_batch[:, i]).^2) / num_eig
    end) / B

    return bhp_loss, perm_loss
end

function total_loss(model, bhps_batch, coeffs_batch, alpha_coeff)
    bhp_loss, perm_loss = raw_loss_terms(model, bhps_batch, coeffs_batch)
    return bhp_loss + alpha_coeff * perm_loss
end

function validation_raw_losses(model)
    n_val_batches = div(N_val, batchsize)
    total_bhp  = 0.0
    total_perm = 0.0

    for b in 1:n_val_batches
        starti = (b - 1) * batchsize + 1
        endi = b * batchsize
        bhps_batch = val_bhps[:, starti:endi]
        coeffs_batch = val_coeff[:, starti:endi]
        bhp_l, perm_l = raw_loss_terms(model, bhps_batch, coeffs_batch)
        total_bhp += bhp_l
        total_perm += perm_l
    end

    return total_bhp / n_val_batches, total_perm / n_val_batches
end

# Initial untrained model loss gives a direct scale estimate.
init_bhp_loss, init_perm_loss = validation_raw_losses(model0)
init_suggested_alpha = init_bhp_loss / init_perm_loss
println("\nInitial validation losses before training:")
println("  pressure loss        = ", init_bhp_loss)
println("  raw perm loss        = ", init_perm_loss)
println("  suggested alpha      = pressure_loss / raw_perm_loss = ", init_suggested_alpha)

# -----------------------------
# Alpha scan: one epoch per alpha, same data and same initial weights.
# -----------------------------
results = NamedTuple[]

for alpha_coeff in alpha_values
    println("\n========================================")
    println("Scanning alpha_coeff = ", alpha_coeff)
    println("========================================")

    model = deepcopy(model0)
    theta = Flux.params(model)
    opt = ADAM(lr)

    epoch_train_total = 0.0
    epoch_train_bhp   = 0.0
    epoch_train_perm  = 0.0

    train_time = @elapsed begin
        for b in 1:n_batches
            batch_positions = ((b - 1) * batchsize + 1):(b * batchsize)
            idxs = subset_idx[shuffle_idx[batch_positions]]
            bhps_batch = train_bhps[:, idxs]
            coeffs_batch = train_coeff[:, idxs]

            l, back = Flux.withgradient(theta) do
                total_loss(model, bhps_batch, coeffs_batch, alpha_coeff)
            end
            Flux.Optimise.update!(opt, theta, back)

            bhp_l, perm_l = raw_loss_terms(model, bhps_batch, coeffs_batch)
            epoch_train_total += l
            epoch_train_bhp   += bhp_l
            epoch_train_perm  += perm_l
        end
    end

    epoch_train_total /= n_batches
    epoch_train_bhp   /= n_batches
    epoch_train_perm  /= n_batches

    val_bhp_loss, val_perm_loss = validation_raw_losses(model)
    val_scaled_perm_loss = alpha_coeff * val_perm_loss
    val_total_loss = val_bhp_loss + val_scaled_perm_loss
    scaled_to_pressure_ratio = val_scaled_perm_loss / val_bhp_loss
    suggested_alpha_after_one_epoch = val_bhp_loss / val_perm_loss

    result = (
        alpha = alpha_coeff,
        train_time_sec = train_time,
        train_total_loss = epoch_train_total,
        train_bhp_loss_raw = epoch_train_bhp,
        train_perm_loss_raw = epoch_train_perm,
        train_perm_loss_scaled = alpha_coeff * epoch_train_perm,
        val_total_loss = val_total_loss,
        val_bhp_loss_raw = val_bhp_loss,
        val_perm_loss_raw = val_perm_loss,
        val_perm_loss_scaled = val_scaled_perm_loss,
        scaled_to_pressure_ratio = scaled_to_pressure_ratio,
        suggested_alpha_after_one_epoch = suggested_alpha_after_one_epoch,
    )
    push!(results, result)

    println("alpha                         = ", alpha_coeff)
    println("train time [s]                = ", train_time)
    println("validation pressure loss      = ", val_bhp_loss)
    println("validation raw perm loss      = ", val_perm_loss)
    println("validation alpha*perm loss    = ", val_scaled_perm_loss)
    println("scaled perm / pressure ratio  = ", scaled_to_pressure_ratio)
    println("suggested alpha after 1 epoch = ", suggested_alpha_after_one_epoch)
end

# Choose alpha that makes alpha*perm_loss closest to pressure_loss on a log scale.
ratios = [r.scaled_to_pressure_ratio for r in results]
scores = abs.(log10.(ratios))
best_idx = argmin(scores)
best_result = results[best_idx]

println("\n========================================")
println("Best alpha based on one-epoch scale matching")
println("========================================")
println("best alpha                    = ", best_result.alpha)
println("scaled perm / pressure ratio  = ", best_result.scaled_to_pressure_ratio)
println("pressure loss                 = ", best_result.val_bhp_loss_raw)
println("alpha * perm loss             = ", best_result.val_perm_loss_scaled)
println("raw perm loss                 = ", best_result.val_perm_loss_raw)
println("direct suggested alpha at init= ", init_suggested_alpha)
println("direct suggested alpha at best= ", best_result.suggested_alpha_after_one_epoch)

# Save results.
BSON.@save "alpha_sensitivity_one_epoch.bson" results best_result init_bhp_loss init_perm_loss init_suggested_alpha alpha_values

open("alpha_sensitivity_one_epoch.csv", "w") do io
    println(io, "alpha,train_time_sec,train_total_loss,train_bhp_loss_raw,train_perm_loss_raw,train_perm_loss_scaled,val_total_loss,val_bhp_loss_raw,val_perm_loss_raw,val_perm_loss_scaled,scaled_to_pressure_ratio,suggested_alpha_after_one_epoch")
    for r in results
        println(io, join([
            r.alpha,
            r.train_time_sec,
            r.train_total_loss,
            r.train_bhp_loss_raw,
            r.train_perm_loss_raw,
            r.train_perm_loss_scaled,
            r.val_total_loss,
            r.val_bhp_loss_raw,
            r.val_perm_loss_raw,
            r.val_perm_loss_scaled,
            r.scaled_to_pressure_ratio,
            r.suggested_alpha_after_one_epoch,
        ], ","))
    end
end

println("\nSaved: alpha_sensitivity_one_epoch.bson")
println("Saved: alpha_sensitivity_one_epoch.csv")

# -----------------------------
# Plotting for manuscript/revision
# -----------------------------
# These plots are generated after the alpha scan. They do not change the
# sensitivity-analysis results; they only visualize the saved results.
#
# The key target is alpha * permeability_loss ~= pressure_loss, i.e.,
# scaled_to_pressure_ratio ~= 1.

try
    # Important: set a headless backend before loading PyPlot.

    alphas = Float64.([r.alpha for r in results])
    val_bhp_losses = Float64.([r.val_bhp_loss_raw for r in results])
    val_perm_losses_scaled = Float64.([r.val_perm_loss_scaled for r in results])
    ratios = Float64.([r.scaled_to_pressure_ratio for r in results])
    suggested_alphas = Float64.([r.suggested_alpha_after_one_epoch for r in results])

    # Use a simple, journal-friendly default style.
    PyPlot.rc("font", size=11)
    PyPlot.rc("axes", titlesize=12, labelsize=11)
    PyPlot.rc("legend", fontsize=9)
    PyPlot.rc("xtick", labelsize=10)
    PyPlot.rc("ytick", labelsize=10)

    function save_current_figure(base_name)
        tight_layout()
        savefig(base_name * ".png", dpi=300, bbox_inches="tight")
        savefig(base_name * ".pdf", bbox_inches="tight")
        close("all")
    end

    # Plot 1: validation pressure loss and scaled permeability loss.
    # The best alpha is where the two curves are closest.
    figure(figsize=(5.2, 3.7))
    loglog(alphas, val_bhp_losses, marker="o", linewidth=2, label="Pressure loss")
    loglog(alphas, val_perm_losses_scaled, marker="s", linewidth=2, label="alpha_coeff * permeability loss")
    axvline(best_result.alpha, linestyle="--", linewidth=1.5, label="selected alpha = $(best_result.alpha)")
    xlabel("alpha_coeff")
    ylabel("Validation loss")
    title("Alpha sensitivity: loss-term balance")
    grid(true, which="both", linestyle=":", linewidth=0.6)
    legend(frameon=false)
    save_current_figure("alpha_sensitivity_loss_balance")

    # Plot 2: ratio between scaled permeability loss and pressure loss.
    # The horizontal line at one shows the target scale balance.
    figure(figsize=(5.2, 3.7))

    loglog(
        alphas, ratios,
        marker="o",
        linewidth=2,
        color="tab:blue",
        label="loss ratio"
    )

    axhline(
        1.0,
        linestyle="--",
        linewidth=1.5,
        color="tab:orange",
        label="target ratio = 1"
    )

    axvline(
        best_result.alpha,
        linestyle=":",
        linewidth=1.5,
        color="tab:green",
        label="selected alpha = $(best_result.alpha)"
    )

    xlabel(L"\alpha_{\mathrm{coef}}")
    ylabel(L"\alpha_{\mathrm{coef}}\,\mathcal{L}_{\mathrm{coef}} / \mathcal{L}_{\mathrm{pres}}")

    grid(true, which="both", linestyle=":", linewidth=0.6)
    legend(frameon=false)

    save_current_figure("alpha_sensitivity_ratio")


    println("Saved: alpha_sensitivity_loss_balance.png")
    println("Saved: alpha_sensitivity_loss_balance.pdf")
    println("Saved: alpha_sensitivity_ratio.png")
    println("Saved: alpha_sensitivity_ratio.pdf")
    println("Saved: alpha_sensitivity_suggested_alpha.png")
    println("Saved: alpha_sensitivity_suggested_alpha.pdf")
catch err
    @warn "Plotting skipped. Install PyPlot.jl and ensure matplotlib is available." exception = (err, catch_backtrace())
end
