################################################################################
# Architecture and activation-function ablation for DD vs PI inverse models
#
# Compares:
#   architectures: 2x32, 2x64, 2x128 MLPs
#   activations:   ReLU, tanh, GELU
#   objectives:    data-driven (DD) and physics-informed (PI)
#


using Random
using Statistics
using LinearAlgebra
using Dates
using Printf
using Flux
using Zygote
using DPFEHM
using GaussianRandomFields
using BSON
using PyPlot

# ----------------------------
# User settings
# ----------------------------
const CASE_NAME = "basecase_ablation"

# For a quick screening, use N_TRAIN = 500-1000 and EPOCHS = 5-20.
# For manuscript-quality ablation, set N_TRAIN = 5000 and EPOCHS equal to the
# training schedule used in the main experiments.
const N_TRAIN = 50
const N_VAL   = 50
const EPOCHS  = 200
const BATCH_SIZE = 5
const LR = 1.0e-4

# Loss weights. Keep these fixed across all ablation cases.
const ALPHA_COEFF = 1.0        # total_loss = BETA_PRESSURE*pressure_mse + ALPHA_COEFF*coeff_mse
const BETA_PRESSURE = 1.0

# Pressure noise added to NN inputs. Set to 0.0 if no input noise is desired.
# The clean pressures are still used as PI pressure targets.
const PRESSURE_NOISE_LEVEL = 0.10

# Problem setup
const N_GRID = 51
const NS = (N_GRID, N_GRID)
const SIDELENGTH = 100.0       # domain: [-100,100] x [-100,200]
const THICKNESS = 1.0
const NUM_EIG = 200
const NUM_CELLS = N_GRID * N_GRID
const NUM_MON = 200
const LAMBDA_COV = 100.0

# Source-free base case
const INJRATE = 0.0

# Optional log-permeability clamp for numerical stability in PI training.
# Use Inf to disable, e.g., const LOGK_CLAMP = Inf.
const LOGK_CLAMP = 8.0

const DATA_SEED = 12345
const MONITOR_SEED = 1256879
const MODEL_SEED_BASE = 24680

const ARCHITECTURES = [(n_hidden = 2, width = 32),
                       (n_hidden = 2, width = 64),
                       (n_hidden = 2, width = 128),
                       (n_hidden = 3, width = 32),
                       (n_hidden = 3, width = 64),
                       (n_hidden = 3, width = 128)]
const ACTIVATIONS = ["relu", "gelu"]
const OBJECTIVES = ["DD","PI"]

const OUTDIR = "ablation_models"
mkpath(OUTDIR)

# ----------------------------
# Grid, boundary conditions, and KL basis
# ----------------------------
println("Building grid and KL basis...")
coords, neighbors, areasoverlengths, volumes =
    DPFEHM.regulargrid2d([-SIDELENGTH, -SIDELENGTH],
                         [ SIDELENGTH, 2 * SIDELENGTH],
                         NS,
                         THICKNESS)

# Boundary values are in the same pressure units used for training/reporting.
# Here they are interpreted as MPa because the source-free equation is scale-consistent.
# Modify these values if your manuscript uses different base-case pressures.
p_left   = 10.0
p_right  = 0.0
p_top    = 0.5
p_bottom = 0.0

xmin, xmax = minimum(coords[1, :]), maximum(coords[1, :])
ymin, ymax = minimum(coords[2, :]), maximum(coords[2, :])
tol = 1.0e-8

# Use a dictionary to avoid duplicate Dirichlet entries at corner nodes.
bc_values = Dict{Int, Float64}()
for i in 1:size(coords, 2)
    if isapprox(coords[1, i], xmax; atol = tol)
        bc_values[i] = p_right
    end
end
for i in 1:size(coords, 2)
    if isapprox(coords[1, i], xmin; atol = tol)
        bc_values[i] = p_left
    end
end
for i in 1:size(coords, 2)
    if isapprox(coords[2, i], ymax; atol = tol)
        bc_values[i] = p_top
    end
end
for i in 1:size(coords, 2)
    if isapprox(coords[2, i], ymin; atol = tol)
        bc_values[i] = p_bottom
    end
end

dirichletnodes = sort(collect(keys(bc_values)))
dirichleths = zeros(Float64, NUM_CELLS)
for i in dirichletnodes
    dirichleths[i] = bc_values[i]
end

# Source/sink vector: source-free base case.
Q_vec = zeros(Float64, NUM_CELLS)

# Fixed monitoring nodes.
Random.seed!(MONITOR_SEED)
monitoring_nodes = sort(randperm(NUM_CELLS)[1:NUM_MON])
println("Selected ", NUM_MON, " monitoring nodes.")

# KL basis for Gaussian random field.
cov_func = GaussianRandomFields.CovarianceFunction(
    2,
    GaussianRandomFields.Matern(LAMBDA_COV, 1; σ = 1.0)
)
x_pts = range(xmin, xmax; length = N_GRID)
y_pts = range(ymin, ymax; length = N_GRID)
gr = GaussianRandomFields.GaussianRandomField(
    cov_func,
    GaussianRandomFields.KarhunenLoeve(NUM_EIG),
    x_pts,
    y_pts
)
phi_matrix = gr.data.eigenfunc
sigma_vec = gr.data.eigenval

first_nodes  = [p[1] for p in neighbors]
second_nodes = [p[2] for p in neighbors]

# ----------------------------
# Forward model and data generation
# ----------------------------
function logKs2Ks_neighbors(logK_cell::AbstractVector)
    edge_logK = 0.5 .* (logK_cell[first_nodes] .+ logK_cell[second_nodes])
    if isfinite(LOGK_CLAMP)
        edge_logK = clamp.(edge_logK, -LOGK_CLAMP, LOGK_CLAMP)
    end
    return exp.(edge_logK)
end

function logK_from_coeffs(x_coeff::AbstractVector)
    return phi_matrix * (sigma_vec .* x_coeff)
end

function solve_pressure_from_logK(logK_cell::AbstractVector)
    Ks_neighbors = logKs2Ks_neighbors(logK_cell)
    P_full = DPFEHM.groundwater_steadystate(
        Ks_neighbors ,
        neighbors,
        areasoverlengths,
        dirichletnodes,
        dirichleths,
        Q_vec
    )
    return P_full
end

function solve_bhp_from_coeffs(x_coeff::AbstractVector)
    logK_cell = logK_from_coeffs(x_coeff)
    P_full = solve_pressure_from_logK(logK_cell)
    return P_full[monitoring_nodes]
end

function generate_clean_dataset(N::Int, seed0::Int)
    coeffs = Matrix{Float64}(undef, NUM_EIG, N)
    bhps_clean = Matrix{Float64}(undef, NUM_MON, N)

    for i in 1:N
        Random.seed!(seed0 + i)
        x_true = randn(Float64, NUM_EIG)
        coeffs[:, i] .= x_true
        bhps_clean[:, i] .= solve_bhp_from_coeffs(x_true)
    end
    return (coeffs = coeffs, bhps_clean = bhps_clean)
end

function add_pressure_noise(bhps_clean::AbstractMatrix, noise_std::Float64, seed::Int)
    Random.seed!(seed)
    if noise_std == 0.0
        return copy(bhps_clean)
    end
    return bhps_clean .+ noise_std .* randn(Float64, size(bhps_clean))
end

println("Generating train/validation data...")
train_clean = generate_clean_dataset(N_TRAIN, DATA_SEED)
val_clean   = generate_clean_dataset(N_VAL, DATA_SEED + 1_000_000)

pressure_noise_std = PRESSURE_NOISE_LEVEL * std(vec(train_clean.bhps_clean))
train_bhps_input = add_pressure_noise(train_clean.bhps_clean, pressure_noise_std, DATA_SEED + 2_000_000)
val_bhps_input   = add_pressure_noise(val_clean.bhps_clean,   pressure_noise_std, DATA_SEED + 3_000_000)

train = (bhps_input = train_bhps_input,
         bhps_target = train_clean.bhps_clean,
         coeffs = train_clean.coeffs)
val = (bhps_input = val_bhps_input,
       bhps_target = val_clean.bhps_clean,
       coeffs = val_clean.coeffs)

println("Pressure input noise std = ", pressure_noise_std)

# ----------------------------
# Model builders
# ----------------------------
gelu_scalar(x) = 0.5 * x * (1.0 + tanh(sqrt(2.0 / pi) * (x + 0.044715 * x^3)))

function activation_from_name(name::String)
    lname = lowercase(name)
    if lname == "relu"
        return Flux.relu
    elseif lname == "tanh"
        return tanh
    elseif lname == "gelu"
        return gelu_scalar
    else
        error("Unknown activation: $name")
    end
end

function build_mlp(input_dim::Int, output_dim::Int, n_hidden::Int, width::Int, activation_name::String)
    act = activation_from_name(activation_name)
    layers = Any[]
    push!(layers, Dense(input_dim, width, act))
    for _ in 2:n_hidden
        push!(layers, Dense(width, width, act))
    end
    push!(layers, Dense(width, output_dim))
    return f64(Chain(layers...))
end

count_params(model) = sum(length, Flux.params(model))

# ----------------------------
# Losses and metrics
# ----------------------------
function coefficient_mse(model, bhp_input_batch, coeff_batch)
    x_pred = model(bhp_input_batch)
    return sum((x_pred .- coeff_batch).^2) / length(x_pred)
end

function pressure_mse_from_predicted_coeffs(x_pred_mat, bhp_target_batch)
    B = size(x_pred_mat, 2)
    vals = map(1:B) do i
        p_pred = solve_bhp_from_coeffs(x_pred_mat[:, i])
        sum((p_pred .- bhp_target_batch[:, i]).^2) / length(p_pred)
    end
    return sum(vals) / B
end

function pi_loss(model, bhp_input_batch, bhp_target_batch, coeff_batch)
    x_pred = model(bhp_input_batch)
    p_mse = pressure_mse_from_predicted_coeffs(x_pred, bhp_target_batch)
    c_mse = sum((x_pred .- coeff_batch).^2) / length(x_pred)
    return BETA_PRESSURE * p_mse + ALPHA_COEFF * c_mse
end

function evaluate_model(model, data)
    x_pred = model(data.bhps_input)
    coeff_mse = sum((x_pred .- data.coeffs).^2) / length(x_pred)
    pressure_mse = pressure_mse_from_predicted_coeffs(x_pred, data.bhps_target)
    total_loss = BETA_PRESSURE * pressure_mse + ALPHA_COEFF * coeff_mse
    return (total_loss = Float64(total_loss),
            pressure_mse = Float64(pressure_mse),
            pressure_rmse = sqrt(Float64(pressure_mse)),
            coeff_mse = Float64(coeff_mse),
            coeff_rmse = sqrt(Float64(coeff_mse)))
end

# ----------------------------
# Training and output helpers
# ----------------------------
function train_one_model(objective::String,
                         activation::String,
                         n_hidden::Int,
                         width::Int,
                         model_seed::Int)

    Random.seed!(model_seed)
    model = build_mlp(NUM_MON, NUM_EIG, n_hidden, width, activation)
    npar = count_params(model)

    opt = ADAM(LR)
    ps = Flux.params(model)

    best_metric = Inf
    best_epoch = 0
    best_model = deepcopy(model)
    best_val = evaluate_model(model, val)

    t0 = time()

    for epoch in 1:EPOCHS
        batch_order = shuffle(1:N_TRAIN)
        epoch_losses = Float64[]

        for inds_iter in Iterators.partition(batch_order, BATCH_SIZE)
            inds = collect(inds_iter)
            bhp_in = train.bhps_input[:, inds]
            bhp_tg = train.bhps_target[:, inds]
            coeffs = train.coeffs[:, inds]

            if objective == "DD"
                loss_value = coefficient_mse(model, bhp_in, coeffs)
            elseif objective == "PI"
                loss_value = pi_loss(model, bhp_in, bhp_tg, coeffs)
            else
                error("Unknown objective: $objective")
            end

            grads = gradient(ps) do
                if objective == "DD"
                    return coefficient_mse(model, bhp_in, coeffs)
                elseif objective == "PI"
                    return pi_loss(model, bhp_in, bhp_tg, coeffs)
                else
                    error("Unknown objective: $objective")
                end
            end
            Flux.Optimise.update!(opt, ps, grads)
            push!(epoch_losses, Float64(loss_value))
        end

        val_metrics = evaluate_model(model, val)

        # Use the same selection criterion as the corresponding objective.
        selection_metric = objective == "DD" ? val_metrics.coeff_mse : val_metrics.total_loss

        if isfinite(selection_metric) && selection_metric < best_metric
            best_metric = selection_metric
            best_epoch = epoch
            best_model = deepcopy(model)
            best_val = val_metrics
        end

        @printf("%-2s act=%-4s arch=%dx%-3d epoch=%3d train_loss=%.6e val_pRMSE=%.6e val_cRMSE=%.6e\n",
                objective, activation, n_hidden, width, epoch, mean(epoch_losses),
                val_metrics.pressure_rmse, val_metrics.coeff_rmse)
    end

    train_time_sec = time() - t0

    model = best_model
    best_model_file = joinpath(OUTDIR, "best_$(CASE_NAME)_$(objective)_$(activation)_$(n_hidden)x$(width).bson")
    best_metrics = best_val
    BSON.@save best_model_file model best_metrics objective activation n_hidden width model_seed

    return (case = CASE_NAME,
            objective = objective,
            activation = activation,
            hidden_layers = n_hidden,
            hidden_width = width,
            n_params = npar,
            model_seed = model_seed,
            best_epoch = best_epoch,
            train_time_sec = train_time_sec,
            val_total_loss = best_val.total_loss,
            val_pressure_mse_mpa2 = best_val.pressure_mse,
            val_pressure_rmse_mpa = best_val.pressure_rmse,
            val_coeff_mse = best_val.coeff_mse,
            val_coeff_rmse = best_val.coeff_rmse,
            best_model_file = best_model_file)
end


function plot_summary(results)
    labels = ["$(r.objective)-$(r.activation)-$(r.hidden_layers)x$(r.hidden_width)" for r in results]
    x = collect(1:length(results))

    fig, ax = subplots(figsize = (max(10, 0.45 * length(results)), 4.5), constrained_layout = true)
    ax.bar(x, [r.val_coeff_rmse for r in results])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation = 90, fontsize = 8)
    ax.set_ylabel("Validation KL-coefficient RMSE")
    ax.grid(true, axis = "y", alpha = 0.3)
    fig.savefig("ablation_coeff_rmse.pdf", bbox_inches = "tight")
    close(fig)
end

# ----------------------------
# Run ablation
# ----------------------------
results = NamedTuple[]
results_csv = "ablation_results.csv"

println("Starting ablation at ", now())
println("Total runs = ", length(ARCHITECTURES) * length(ACTIVATIONS) * length(OBJECTIVES))

for (ai, arch) in enumerate(ARCHITECTURES)
    for (ki, act) in enumerate(ACTIVATIONS)
        shared_seed = MODEL_SEED_BASE + 1000 * ai + 100 * ki

        # Same initialization for DD and PI for this architecture/activation.
        for obj in OBJECTIVES
            println("\n============================================================")
            println("Running objective=$obj, activation=$act, architecture=$(arch.n_hidden)x$(arch.width)")
            println("============================================================")

            res = train_one_model(obj, act, arch.n_hidden, arch.width, shared_seed)
            push!(results, res)
            plot_summary(results)
        end
    end
end

println("\nAblation complete.")
println("Saved: ablation_coeff_rmse.pdf")
println("Saved best models in: ", OUTDIR)
