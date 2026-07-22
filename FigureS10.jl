################################################################################
# KL retained variance for different covariance correlation lengths
#
# Purpose:
#   Compute the cumulative variance captured by the first KL modes, especially
#   the first 200 modes, for each correlation length used in the manuscript.
#
# Notes:
#   In the existing manuscript code, the log-permeability field is generated as
#       Y = phi_matrix * (sigma_vec .* xi)
#   Therefore, sigma_vec is treated as the KL amplitude, and the variance
#   contribution of mode m is proportional to sigma_vec[m]^2.
################################################################################

using GaussianRandomFields
using Statistics
using Printf
using PyPlot

# ----------------------------
# User settings
# ----------------------------
n = 51
sidelength = 100.0
sigma_cov = 1.0
matern_nu = 1

# Correlation lengths used in the manuscript [m]
lambda_values = [10.0, 100.0]

# Number of KL modes used in the neural-network model
num_keep_report = 200

# Number of KL modes to compute for plotting the cumulative curve.
# Use 200 if you only need the retained variance at 200 modes.
# Use a larger number to estimate modes needed for 90%, 95%, etc.
num_modes_compute = min(1000, n * n)

# Output files
csv_file = "kl_cumulative_variance.csv"
summary_file = "kl_retained_variance_summary.txt"
fig_pdf = "kl_cumulative_variance.pdf"
fig_png = "kl_cumulative_variance.png"

# ----------------------------
# Grid setup: same rectangular domain used in the manuscript
# x in [-100, 100], y in [-100, 200]
# ----------------------------
x_pts = range(-sidelength, sidelength; length = n)
y_pts = range(-sidelength, 2.0 * sidelength; length = n)
num_cells = n * n

# For a stationary covariance with point variance sigma_cov^2, the total pointwise
# variance over all grid cells is trace(C) = num_cells * sigma_cov^2.
total_variance_grid = num_cells * sigma_cov^2

function build_grf(lambda_cov::Float64, num_modes::Int)
    cov_func = GaussianRandomFields.CovarianceFunction(
        2,
        GaussianRandomFields.Matern(lambda_cov, matern_nu; σ = sigma_cov)
    )

    return GaussianRandomFields.GaussianRandomField(
        cov_func,
        GaussianRandomFields.KarhunenLoeve(num_modes),
        x_pts,
        y_pts
    )
end

function kl_variance_curve(lambda_cov::Float64; num_modes::Int = num_modes_compute)
    grf = build_grf(lambda_cov, num_modes)

    phi_matrix = Array(grf.data.eigenfunc)      # expected size: num_cells x num_modes
    sigma_vec = vec(Array(grf.data.eigenval))   # KL amplitudes used in field generation

    n_modes_available = min(size(phi_matrix, 2), length(sigma_vec))
    phi_matrix = phi_matrix[:, 1:n_modes_available]
    sigma_vec = sigma_vec[1:n_modes_available]

    # Variance contribution of each KL mode to the discretized field:
    #   E[ || sigma_m phi_m xi_m ||^2 ] = sigma_m^2 * ||phi_m||^2
    # This is robust even if the eigenfunctions are not exactly normalized to unit norm.
    phi_norm2 = vec(sum(abs2, phi_matrix; dims = 1))
    mode_variance = abs2.(sigma_vec) .* phi_norm2

    cumulative_variance = cumsum(mode_variance)
    cumulative_fraction = cumulative_variance ./ total_variance_grid

    return mode_variance, cumulative_fraction
end

function modes_to_reach(cum_pct::AbstractVector, threshold_pct::Float64)
    idx = findfirst(x -> x >= threshold_pct, cum_pct)
    return isnothing(idx) ? ">$(length(cum_pct))" : string(idx)
end

# ----------------------------
# Compute and save results
# ----------------------------
results = Dict{Float64, NamedTuple}()

open(csv_file, "w") do io
    println(io, "lambda_m,mode,mode_variance,cumulative_variance_fraction,cumulative_variance_percent")

    for lambda_cov in lambda_values
        @printf("Computing KL retained variance for lambda = %.1f m ...\n", lambda_cov)

        mode_var, cum_frac = kl_variance_curve(lambda_cov; num_modes = num_modes_compute)
        cum_pct = 100.0 .* cum_frac

        results[lambda_cov] = (
            mode_variance = mode_var,
            cumulative_fraction = cum_frac,
            cumulative_percent = cum_pct,
        )

        for m in 1:length(mode_var)
            @printf(io, "%.6g,%d,%.16e,%.16e,%.8f\n",
                    lambda_cov, m, mode_var[m], cum_frac[m], cum_pct[m])
        end
    end
end

open(summary_file, "w") do io
    println(io, "KL retained variance summary")
    println(io, "Grid size: $(n) x $(n) = $(num_cells) cells")
    println(io, "Domain: x in [-$(sidelength), $(sidelength)], y in [-$(sidelength), $(2.0 * sidelength)] m")
    println(io, "Covariance variance sigma^2: $(sigma_cov^2)")
    println(io, "Reported retained modes: $(num_keep_report)")
    println(io)

    for lambda_cov in lambda_values
        cum_pct = results[lambda_cov].cumulative_percent
        m_report = min(num_keep_report, length(cum_pct))

        @printf(io, "lambda = %.1f m\n", lambda_cov)
        @printf(io, "  cumulative variance captured by first %d KL modes = %.4f %%\n",
                m_report, cum_pct[m_report])
        @printf(io, "  modes needed for 90%% variance: %s\n", modes_to_reach(cum_pct, 90.0))
        @printf(io, "  modes needed for 95%% variance: %s\n", modes_to_reach(cum_pct, 95.0))
        @printf(io, "  modes needed for 99%% variance: %s\n", modes_to_reach(cum_pct, 99.0))
        println(io)
    end
end

# Print summary to terminal
println("\n================ KL RETAINED VARIANCE SUMMARY ================")
for lambda_cov in lambda_values
    cum_pct = results[lambda_cov].cumulative_percent
    m_report = min(num_keep_report, length(cum_pct))
    @printf("lambda = %.1f m: first %d KL modes capture %.4f %% of total variance\n",
            lambda_cov, m_report, cum_pct[m_report])
end
println("===============================================================\n")
println("Saved: $(csv_file)")
println("Saved: $(summary_file)")

# ----------------------------
# Plot cumulative retained variance
# ----------------------------
fig, ax = subplots(figsize = (6.8, 4.2), dpi = 300)

for lambda_cov in lambda_values
    cum_pct = results[lambda_cov].cumulative_percent
    ax.plot(1:length(cum_pct), cum_pct, linewidth = 2,
            label = "Correlation length = $(Int(lambda_cov)) m")
end

ax.axvline(num_keep_report, linestyle = "--", linewidth = 1.2, label = "200 modes")
ax.set_xlabel("Number of retained KL modes")
ax.set_ylabel("Cumulative variance captured (%)")
ax.set_xlim(1, num_modes_compute)
ax.set_ylim(0, 100)
ax.grid(true, alpha = 0.3)
ax.legend(fontsize = 9)

fig.savefig(fig_pdf, bbox_inches = "tight")
fig.savefig(fig_png, dpi = 300, bbox_inches = "tight")
close(fig)

println("Saved: $(fig_pdf)")
println("Saved: $(fig_png)")

################################################################################
# Suggested manuscript wording after running the script:
#
# The cumulative retained variance of the KL expansion was computed from the KL
# modal variance contributions for each covariance correlation length. The first
# 200 KL modes retain XX% of the total variance for lambda = 10 m and YY% for
# lambda = 100 m. As expected, the shorter correlation length requires more KL
# modes to capture the same fraction of total variance because it introduces more
# small-scale spatial variability.
################################################################################
