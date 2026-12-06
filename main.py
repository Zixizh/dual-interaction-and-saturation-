"""
Main experimental pipeline for investigating the effects
of dual species interactions on ecological stability.

Usage in terminal:
    python main.py --experiment reproduction --pilot
    python main.py --experiment reproduction
    python main.py --experiment 1 --pilot
    python main.py --experiment 1
    python main.py --experiment 2 --pilot
    python main.py --experiment 2
"""
# Import necessary libraries
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import config

from community import generate_community
from models import build_model_A, build_model_B, build_model_C

from analysis import (
    analyze_stability,
    analyze_interactions,
    select_perturbed_species,
    apply_perturbation,
    calculate_simulation_duration,
    simulate_population_dynamics,
    analyze_recovery
)
# 1. Output directories

PROJECT_DIR = Path(__file__).resolve().parent

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"


def create_output_directories():
    """Create output directories if they don't exist."""
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

# 2. Baseline experiment


def run_baseline_experiment(N, n_replicates, theta_p_values, rng):
    """
    Investigate the relationship between interaction duality
    and local stability using Model A.

    Returns:
        raw_results: Individual community results.
        summary_results: Aggregated results for each theta_p.
    """
    raw_results = []
    summary_results = []

    start_time = time.perf_counter()

    for theta_p in theta_p_values:

        setting_start = time.perf_counter()

        stable_count = 0
        unstable_count = 0
        inconclusive_count = 0

        alpha_values = []
        resilience_values = []

        for replicate in range(n_replicates):

            # Generate a random ecological community.
            community = generate_community(
                theta_p=theta_p,
                rng=rng,
                N=N
            )

            # Construct the baseline model.
            model = build_model_A(community)

            # Analyze local stability.
            results = analyze_stability(model["J"])

            alpha = results["alpha"]
            stability = results["stability"]
            resilience = results["resilience"]

            alpha_values.append(alpha)

            # Count stability classifications.
            if stability == "stable":
                stable_count += 1
                resilience_values.append(resilience)

            elif stability == "unstable":
                unstable_count += 1

            else:
                inconclusive_count += 1

            # Record individual community results.
            raw_results.append({
                "N": N,
                "C": config.C,
                "theta_p": theta_p,
                "replicate": replicate + 1,
                "alpha": alpha,
                "stability": stability,
                "stable": results["stable"],
                "resilience": resilience
            })

        # Calculate summary statistics.
        probability_stable = stable_count / n_replicates

        mean_alpha = float(np.mean(alpha_values))

        if resilience_values:
            mean_resilience = float(
                np.mean(resilience_values)
            )
        else:
            mean_resilience = np.nan

        summary_results.append({
            "N": N,
            "C": config.C,
            "theta_p": theta_p,
            "n_replicates": n_replicates,
            "stable_count": stable_count,
            "unstable_count": unstable_count,
            "inconclusive_count": inconclusive_count,
            "probability_stable": probability_stable,
            "mean_alpha": mean_alpha,
            "mean_resilience": mean_resilience
        })

        elapsed = time.perf_counter() - setting_start

        print(
            f"theta_p = {theta_p:>6} | "
            f"Stable: {stable_count:>4}/{n_replicates} | "
            f"P(stable): {probability_stable:.4f} | "
            f"Mean alpha: {mean_alpha:.4f} | "
            f"Time: {elapsed:.2f}s",
            flush=True
        )

    total_time = time.perf_counter() - start_time

    print(f"\nTotal experiment time: {total_time:.2f}s")

    return raw_results, summary_results

# 3. Export experimental results

def save_results_csv(results, filename):
    """
    Save a list of result dictionaries as a CSV file
    :param results:
    :param filename:
    :return:
    """
    if not results:
        raise ValueError("No results available to save")
    output_path = RESULTS_DIR / filename
    with open(output_path, "w", newline = "", encoding = "utf-8") as file:
        write = csv.DictWriter(
            file,
            fieldnames = results[0].keys()
        )
        write.writeheader()
        write.writerows(results)
    print(f"Results saved to: {output_path}")

#4. Baseline visualization
def plot_baseline_results(summary_results, prefix):
    """
    Generate figures showing the effects of interaction
    duality on local stability and asymptotic resilience
    :param summary_results:
    :param prefix:
    :return:
    """
    theta_p_values = [
        row["theta_p"] for row in summary_results
    ]
    probabilities = [
        row["probability_stable"] for row in summary_results
    ]
    mean_alphas = [
        row["mean_alpha"] for row in summary_results
    ]
    mean_resilience = [
        row["mean_resilience"] for row in summary_results
    ]
    # Use categorical positions to include both zero
    # and infinity on the horizontal axis
    positions = np.arange(len(theta_p_values))
    labels = [
        "inf" if value == float("inf") else str(value)
        for value in theta_p_values
    ]

    # Figure 1: Probability of local stability.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        positions,
        probabilities,
        marker="o",
        linewidth=2
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45)

    ax.set_xlabel("Interaction duality parameter (θₚ)")
    ax.set_ylabel("Probability of local stability")

    ax.set_title("Interaction duality and community stability")

    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{prefix}_stability.png",
        dpi=300
    )

    plt.close(fig)

    # Figure 2: Mean spectral abscissa.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        positions,
        mean_alphas,
        marker="o",
        linewidth=2
    )

    ax.axhline(
        y=0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45)

    ax.set_xlabel("Interaction duality parameter (θₚ)")
    ax.set_ylabel("Mean spectral abscissa")

    ax.set_title("Interaction duality and spectral abscissa")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{prefix}_spectral_abscissa.png",
        dpi=300
    )

    plt.close(fig)

    # Figure 3: Mean asymptotic resilience.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        positions,
        mean_resilience,
        marker="o",
        linewidth=2
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45)

    ax.set_xlabel("Interaction duality parameter (θₚ)")
    ax.set_ylabel("Mean asymptotic resilience")

    ax.set_title("Resilience among locally stable communities")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{prefix}_resilience.png",
        dpi=300
    )

    plt.close(fig)

    print(f"Figures saved to: {FIGURES_DIR}")

# ===================================================
# 5. Experiment 1: Effects of nonlinear saturation
# =================================================

def summarize_exp1_results(results):
    """Summarize community replicates for one experimental setting."""

    n_replicates = len(results)

    # Stability counts
    stable_count = sum(
        row["stability"] == "stable" for row in results
    )

    unstable_count = sum(
        row["stability"] == "unstable" for row in results
    )

    inconclusive_count = sum(
        row["stability"] == "inconclusive" for row in results
    )

    # Collect metric values
    alpha_values = [
        row["alpha"] for row in results
    ]

    resilience_values = [
        row["resilience"] for row in results
        if row["stable"]
    ]

    interaction_values = [
        row["mean_absolute_interaction"] for row in results
        if not np.isnan(row["mean_absolute_interaction"])
    ]

    signed_interaction_values = [
        row["mean_signed_interaction"] for row in results
        if not np.isnan(row["mean_signed_interaction"])
    ]

    reversal_values = [
        row["sign_reversal_frequency"] for row in results
        if not np.isnan(row["sign_reversal_frequency"])
    ]

    # Calculate means
    mean_resilience = (
        float(np.mean(resilience_values))
        if resilience_values else np.nan
    )

    mean_interaction = (
        float(np.mean(interaction_values))
        if interaction_values else np.nan
    )

    mean_signed_interaction = (
        float(np.mean(signed_interaction_values))
        if signed_interaction_values else np.nan
    )

    mean_reversal_frequency = (
        float(np.mean(reversal_values))
        if reversal_values else np.nan
    )

    # Return summarized results
    return {
        "N": results[0]["N"],
        "C": results[0]["C"],
        "theta_p": results[0]["theta_p"],
        "saturation_level": results[0]["saturation_level"],
        "scenario": results[0]["scenario"],
        "h_B": results[0]["h_B"],
        "h_H": results[0]["h_H"],
        "n_replicates": n_replicates,
        "stable_count": stable_count,
        "unstable_count": unstable_count,
        "inconclusive_count": inconclusive_count,
        "probability_stable": stable_count / n_replicates,
        "mean_alpha": float(np.mean(alpha_values)),
        "mean_resilience": mean_resilience,
        "mean_absolute_interaction": mean_interaction,
        "mean_signed_interaction": mean_signed_interaction,
        "mean_sign_reversal_frequency": mean_reversal_frequency
    }
def run_exp1(N, n_replicates, theta_p_values, rng):
    """
    Evaluate the effects of saturation type and intensity
    on ecological community stability.
    :param N:
    :param n_replicates:
    :param theta_p_values:
    :param rng:
    :return:
    """

    raw_results = []
    summary_results = []

    start_time = time.perf_counter()

    # Define all experimental treatments
    treatments = [
        (0.0, "none", 0.0, 0.0)
    ]

    for h in config.EXP1_SATURATION_LEVELS:
        treatments.extend([
            (h, "beneficial_only", h, 0.0),
            (h, "harmful_only", 0.0, h),
            (h, "both", h, h)
        ])

    # Loop over interaction duality settings
    for theta_p in theta_p_values:

        setting_start = time.perf_counter()

        # Store results separately for each treatment
        scenario_results = {
            (h, scenario): []
            for h, scenario, h_B, h_H in treatments
        }

        # Generate independent community replicates
        for replicate in range(n_replicates):

            community = generate_community(
                theta_p=theta_p,
                rng=rng,
                N=N,
                include_saturation=True
            )

            G = community["G"]

            # Build the baseline model once
            model_A = build_model_A(community)
            J_baseline = model_A["J"]

            # Evaluate all saturation treatments
            for h, scenario, h_B, h_H in treatments:

                if scenario == "none":
                    model = model_A
                else:
                    model = build_model_B(
                        community,
                        h_B=h_B,
                        h_H=h_H
                    )

                # Calculate stability metrics
                stability = analyze_stability(model["J"])

                # Calculate marginal interaction metrics
                interactions = analyze_interactions(
                    J_baseline,
                    model["J"],
                    G
                )

                # Store individual replicate results
                result = {
                    "N": N,
                    "C": config.C,
                    "theta_p": theta_p,
                    "replicate": replicate + 1,
                    "saturation_level": h,
                    "scenario": scenario,
                    "h_B": h_B,
                    "h_H": h_H,
                    "alpha": stability["alpha"],
                    "stability": stability["stability"],
                    "stable": stability["stable"],
                    "resilience": stability["resilience"],
                    "mean_absolute_interaction":
                        interactions["mean_absolute_interaction"],
                    "mean_signed_interaction":
                        interactions["mean_signed_interaction"],
                    "sign_reversal_frequency":
                        interactions["sign_reversal_frequency"]
                }

                raw_results.append(result)

                scenario_results[(h, scenario)].append(result)

        # Report runtime for the current duality setting
        elapsed = time.perf_counter() - setting_start

        print(
            f"\ntheta_p = {theta_p} | Time: {elapsed:.2f}s",
            flush=True
        )

        # Summarize each experimental treatment
        for h, scenario, h_B, h_H in treatments:

            summary = summarize_exp1_results(
                scenario_results[(h, scenario)]
            )

            summary_results.append(summary)

            print(
                f"  h = {h:<4} | "
                f"{scenario:<18} | "
                f"Stable: {summary['stable_count']:>4}/{n_replicates} | "
                f"P(stable): {summary['probability_stable']:.4f} | "
                f"Mean alpha: {summary['mean_alpha']:.6f} | "
                f"Mean signed: {summary['mean_signed_interaction']:.6f} | "
                f"Sign reversals: "
                f"{summary['mean_sign_reversal_frequency']:.2%}",
                flush=True
            )

    # Report total runtime
    total_time = time.perf_counter() - start_time

    print(f"\nTotal experiment time: {total_time:.2f}s")

    return raw_results, summary_results


def plot_exp1_metric(
    summary_results,
    metric,
    ylabel,
    title,
    filename,
    saturation_level,
    ylim = None,
    zero_line = False
):
    """Plot one Experiment 1 metric at a given saturation intensity."""

    theta_p_values = config.THETA_P_VALUES

    positions = np.arange(len(theta_p_values))

    labels = [
        "∞" if value == float("inf") else str(value)
        for value in theta_p_values
    ]

    # Plot styles for each saturation scenario
    styles = {
        "none": {
            "color": "black",
            "linestyle": "--",
            "marker": "o"
        },
        "beneficial_only": {
            "color": "forestgreen",
            "linestyle": "-",
            "marker": "s"
        },
        "harmful_only": {
            "color": "firebrick",
            "linestyle": "-",
            "marker": "^"
        },
        "both": {
            "color": "royalblue",
            "linestyle": "-",
            "marker": "D"
        }
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    for scenario in config.EXP1_SCENARIOS:

        # The baseline is shared across all saturation intensities
        target_level = (
            0.0 if scenario == "none"
            else saturation_level
        )

        scenario_values = {
            row["theta_p"]: row[metric]
            for row in summary_results
            if row["scenario"] == scenario
            and row["saturation_level"] == target_level
        }

        values = [
            scenario_values[theta_p]
            for theta_p in theta_p_values
        ]

        ax.plot(
            positions,
            values,
            label=config.EXP1_SCENARIO_LABELS[scenario],
            linewidth=2,
            markersize=5,
            **styles[scenario]
        )

    # Optional horizontal reference line
    if zero_line:
        ax.axhline(
            y=0,
            color="gray",
            linestyle=":",
            linewidth=1
        )

    # Axis labels and title

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45)

    ax.set_xlabel("Interaction duality parameter (θₚ)")
    ax.set_ylabel(ylabel)

    ax.set_title(f"{title}\nMaximum saturation intensity h = {saturation_level:g}")

    if ylim is not None:
        ax.set_ylim(ylim)

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)
def plot_exp1_results(summary_results, prefix):
    """
    Generate Experiment 1 figures for all saturation intensities.
    :param summary_results:
    :param prefix:
    :return:
    """

    for h in config.EXP1_SATURATION_LEVELS:

        # Create a filename-friendly saturation label
        h_label = f"{h:g}".replace(".", "p")

        figure_prefix = f"{prefix}_h{h_label}"

        # 1. Probability of local stability
        plot_exp1_metric(
            summary_results,
            metric="probability_stable",
            ylabel="Probability of local stability",
            title="Effects of saturation on community stability",
            filename=f"{figure_prefix}_stability.png",
            saturation_level=h,
            ylim=(-0.02, 1.02)
        )

        # 2. Spectral abscissa
        plot_exp1_metric(
            summary_results,
            metric="mean_alpha",
            ylabel="Mean spectral abscissa",
            title="Effects of saturation on spectral abscissa",
            filename=f"{figure_prefix}_spectral_abscissa.png",
            saturation_level=h,
            zero_line=True
        )

        # 3. Asymptotic resilience
        plot_exp1_metric(
            summary_results,
            metric="mean_resilience",
            ylabel="Mean asymptotic resilience",
            title="Resilience among locally stable communities",
            filename=f"{figure_prefix}_resilience.png",
            saturation_level=h
        )

        # 4. Absolute marginal interaction strength
        plot_exp1_metric(
            summary_results,
            metric="mean_absolute_interaction",
            ylabel="Mean absolute marginal interaction strength",
            title="Effects of saturation on marginal interactions",
            filename=f"{figure_prefix}_interaction_strength.png",
            saturation_level=h
        )

        # 5. Signed marginal interaction strength
        plot_exp1_metric(
            summary_results,
            metric="mean_signed_interaction",
            ylabel="Mean signed marginal interaction strength",
            title="Effects of saturation on signed marginal interactions",
            filename=f"{figure_prefix}_signed_interaction_strength.png",
            saturation_level=h,
            zero_line=True
        )

        # 6. Interaction sign reversals
        plot_exp1_metric(
            summary_results,
            metric="mean_sign_reversal_frequency",
            ylabel="Mean sign reversal frequency",
            title="Marginal interaction sign reversals",
            filename=f"{figure_prefix}_sign_reversals.png",
            saturation_level=h,
            ylim=(-0.02, 1.02)
        )

    print(f"Figures saved to: {FIGURES_DIR}")
# ======================================
# 6. Experiment 2: Disturbance recovery
# ======================================
def run_exp2(N, n_replicates, theta_p_values, rng,
             S_max_values=None):
    """
    Compare recovery dynamics of Models B and C.

    Runs every theta_p setting under each self-regulation
    regime in S_max_values.
    :param N:
    :param n_replicates:
    :param theta_p_values:
    :param rng:
    :param S_max_values:
    :returns:
        raw_results: One row per simulation.
        acceptance_results: Stable-community acceptance rate
            for each (S_max, theta_p) setting.
    """
    if S_max_values is None:
        S_max_values = config.EXP2_S_MAX_VALUES

    raw_results = []
    acceptance_results = []

    experiment_start = time.perf_counter()

    settings = [
        (S_max, theta_p)
        for S_max in S_max_values
        for theta_p in theta_p_values
    ]

    for S_max, theta_p in settings:

        setting_start = time.perf_counter()

        accepted = 0
        attempted = 0

        # Prevent an indefinitely running rejection loop
        max_attempts = 100 * n_replicates

        print(
            f"\n--- Experiment 2: S_max = {S_max}, "
            f"theta_p = {theta_p} ---"
        )

        while accepted < n_replicates:

            attempted += 1

            if attempted > max_attempts:
                raise RuntimeError(
                    "Unable to generate enough stable communities."
                )

            # 1. Generate a random community
            community = generate_community(
                theta_p=theta_p,
                rng=rng,
                N=N,
                S_max=S_max,
                include_saturation=True
            )

            # 2. Construct Model B
            model_B = build_model_B(
                community,
                h_B=config.EXP2_H_B,
                h_H=config.EXP2_H_H
            )

            # 3. Check local stability
            stability = analyze_stability(model_B["J"])

            if not stability["stable"]:
                continue

            accepted += 1

            alpha = stability["alpha"]

            # 4. Construct jacobian matched Model C
            model_C = build_model_C(model_B)

            X_star = model_B["X_star"]

            duration = calculate_simulation_duration(alpha)

            # 5. Select random species for selective perturbations
            selected_species = select_perturbed_species(
                N = N,
                fraction = config.EXP2_SELECTIVE_FRACTION,
                rng = rng
            )

            # 6. iterate over perturbation types
            for perturbation_type in config.EXP2_PERTURBATION_TYPES:

                if perturbation_type == "community_wide":
                    affected_species = None
                elif perturbation_type == "selective":
                    affected_species = selected_species
                else:
                    raise ValueError("Unknown perturbation type.")

                # 7. Iterate over perturbation magnitudes
                for magnitude in config.EXP2_PERTURBATION_LEVELS:

                    X_initial = apply_perturbation(
                        X_star,
                        magnitude,
                        affected_species
                    )

                    # 8. Simulate both models
                    for model in (model_B, model_C):

                        result = simulate_population_dynamics(
                            model,
                            X_initial,
                            duration
                        )

                        metrics = analyze_recovery(
                            result,
                            X_star
                        )

                        # 9. Store results
                        raw_results.append({
                            "N": N,
                            "C": community["C"],
                            "S_max": S_max,
                            "theta_p": theta_p,
                            "replicate": accepted,
                            "model": model["name"],
                            "h_B": config.EXP2_H_B,
                            "h_H": config.EXP2_H_H,
                            "alpha": alpha,
                            "resilience": stability["resilience"],
                            "perturbation_type": perturbation_type,
                            "perturbation_magnitude": magnitude,
                            "n_perturbed_species": (
                                N if affected_species is None
                                else len(affected_species)
                            ),
                            "duration": duration,
                            "final_time": result["final_time"],
                            "nfev": result["nfev"],
                            **metrics
                        })

            # Display teh progress
            if accepted % 10 == 0 or accepted == n_replicates:

                elapsed = time.perf_counter() - setting_start

                print(
                    f"Accepted: {accepted}/{n_replicates} | "
                    f"Attempted: {attempted} | "
                    f"Elapsed: {elapsed:.2f}s"
                )

        setting_elapsed = time.perf_counter() - setting_start

        print(f"Stable communities: {accepted}/{attempted}")
        print(f"Acceptance rate: {accepted / attempted:.2%}")
        print(f"Setting runtime: {setting_elapsed:.2f}s")

        acceptance_results.append({
            "N": N,
            "C": config.C,
            "S_max": S_max,
            "theta_p": theta_p,
            "accepted": accepted,
            "attempted": attempted,
            "acceptance_rate": accepted / attempted,
            "runtime_s": setting_elapsed
        })

    total_elapsed = time.perf_counter() - experiment_start

    print(f"\nTotal simulations: {len(raw_results)}")
    print(f"Experiment 2 runtime: {total_elapsed:.2f}s")

    return raw_results, acceptance_results

def _mean_or_nan(values):
    """Mean of a list, or NaN if the list is empty."""
    return float(np.mean(values)) if values else np.nan


def summarize_exp2_results(raw_results):
    """
    Summarize recovery metrics by experimental conditions
    :param raw_results:
    :return:
    """

    groups = {}
    for row in raw_results:

        key = (
            row["S_max"],
            row["theta_p"],
            row["perturbation_type"],
            row["perturbation_magnitude"],
            row["model"]
        )

        groups.setdefault(key, []).append(row)
    summary_results = []

    for key, rows in groups.items():

        S_max, theta_p, perturbation_type, magnitude, model = key
        n = len(rows)

        completed = [
            row for row in rows
            if row["status"] == "completed"
        ]
        recovered = [
            row for row in completed
            if row["recovered"]
        ]

        outcome_counts = {
            outcome: sum(row["outcome"] == outcome for row in rows)
            for outcome in config.EXP2_OUTCOMES
        }
        # Solver failures are excluded from probabilities
        n_valid = n - outcome_counts["solver_failure"]

        summary = {
            "N": rows[0]["N"],
            "C": rows[0]["C"],
            "S_max": S_max,
            "theta_p": theta_p,
            "perturbation_type": perturbation_type,
            "perturbation_magnitude": magnitude,
            "model": model,
            "h_B": rows[0]["h_B"],
            "h_H": rows[0]["h_H"],
            "n_replicates": n,
            "completed_count": len(completed),
            "capped_count": sum(row["capped"] for row in rows),
        }

        for outcome in config.EXP2_OUTCOMES:
            summary[f"{outcome}_count"] = outcome_counts[outcome]
        for outcome in config.EXP2_OUTCOMES:
            if outcome == "solver_failure":
                continue
            summary[f"probability_{outcome}"] = (
                outcome_counts[outcome] / n_valid
                if n_valid > 0 else np.nan
            )
        summary.update({
            "mean_recovery_time": _mean_or_nan([
                row["recovery_time"] for row in recovered
            ]),
            "median_recovery_time": (
                float(np.median([
                    row["recovery_time"] for row in recovered
                ]))
                if recovered else np.nan
            ),
            "mean_final_deviation": _mean_or_nan([
                row["final_deviation"] for row in completed
            ]),
            "mean_transient_amplification": _mean_or_nan([
                row["transient_amplification"] for row in completed
            ]),
            "mean_transient_near_extinction_count": _mean_or_nan([
                row["transient_near_extinction_count"]
                for row in completed
            ]),
            "mean_final_extinction_count": _mean_or_nan([
                row["final_extinction_count"] for row in completed
            ])
        })


        summary_results.append(summary)
    return summary_results

def summarize_exp2_paired_results(raw_results):
    """
    Compare outcomes within matched B-C pairs.

    For each condition, counts every combination of
    (Model B outcome, Model C outcome) and summarizes
    recovery-time differences amongst pairs in which both
    models recovered
    :param raw_results:
    :return:
    """

    pairs = {}
    for row in raw_results:

        key = (
            row["S_max"],
            row["theta_p"],
            row["replicate"],
            row["perturbation_type"],
            row["perturbation_magnitude"]
        )

        pairs.setdefault(key, {})[row["model"]] = row

    groups = {}

    for key, pair in pairs.items():

        S_max, theta_p, replicate, perturbation_type, magnitude = key
        group_key = (
            S_max,
            theta_p,
            perturbation_type,
            magnitude
        )

        groups.setdefault(group_key, []).append(
            (pair["B"], pair["C"])
        )

    outcomes = config.EXP2_OUTCOMES

    paired_results = []

    for key, model_pairs in groups.items():

        S_max, theta_p, perturbation_type, magnitude = key

        differences = []
        relative_differences = []

        contingency = {
            (b, c): 0 for b in outcomes for c in outcomes
        }
        for B, C in model_pairs:
            contingency[(B["outcome"], C["outcome"])] += 1
            if B["recovered"] and C["recovered"]:

                difference = B["recovery_time"] - C["recovery_time"]
                differences.append(difference)

                if C["recovery_time"] > 0:
                    relative_differences.append(
                        difference / C["recovery_time"]
                    )

        row = {
            "S_max": S_max,
            "theta_p": theta_p,
            "perturbation_type": perturbation_type,
            "perturbation_magnitude": magnitude,
            "n_pairs": len(model_pairs),
            "same_outcome": sum(
                contingency[(o, o)] for o in outcomes
            ),
            "different_outcome": len(model_pairs) - sum(
                contingency[(o, o)] for o in outcomes
            ),
            "both_recovered": contingency[("recovered", "recovered")],
            "mean_recovery_time_difference":
                _mean_or_nan(differences),
            "median_recovery_time_difference": (
                float(np.median(differences))
                if differences else np.nan
            ),
            "median_relative_recovery_time_difference": (
                float(np.median(relative_differences))
                if relative_differences else np.nan
            )
        }

        # Full outcome table, e.g. "B_recovered__C_species_loss"
        for b in outcomes:
            for c in outcomes:
                row[f"B_{b}__C_{c}"] = contingency[(b, c)]

        paired_results.append(row)

    return paired_results

# 7. Command-line arguments
def parse_arguments():
    """Read experimental options from the command line."""
    parser = argparse.ArgumentParser(
        description="Ecological community stability experiments."
    )

    parser.add_argument(
        "--experiment",
        choices=["reproduction", "1", "2"],
        default="reproduction",
        help="Experiment to perform."
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run a reduced number of replicates."
    )

    return parser.parse_args()


# visualization for experiment 2
def plot_exp2_metric(summary_results,
                    metric,
                    ylabel,
                    title,
                    filename,
                    ylim=None,
                    S_max=None):
    """
    Plot recovery metrics across experimental conditions.

    If S_max is given, only that self-regulation regime is plotted.
    :param summary_results:
    :param metric:
    :param ylabel:
    :param title:
    :param filename:
    :param ylim:
    :param S_max:
    :return:
    """

    if S_max is not None:
        summary_results = [
            row for row in summary_results
            if row["S_max"] == S_max
        ]
        title = f"{title} (S_max = {S_max})"

    theta_values = config.EXP2_THETA_P_VALUES
    perturbation_types = config.EXP2_PERTURBATION_TYPES

    fig, axes = plt.subplots(
        len(perturbation_types),
        len(theta_values),
        figsize=(15, 9),
        sharex=True,
        sharey=True,
        squeeze=False
    )

    model_styles = {
        "B": {
            "color": "royalblue",
            "marker": "o",
            "linestyle": "-",
            "label": "Model B (Saturating)"
        },
        "C": {
            "color": "darkorange",
            "marker": "s",
            "linestyle": "--",
            "label": "Model C (Matched GLV)"
        }
    }

    for i, perturbation_type in enumerate(perturbation_types):

        for j, theta_p in enumerate(theta_values):

            ax = axes[i, j]

            for model, style in model_styles.items():

                rows = [
                    row for row in summary_results
                    if row["theta_p"] == theta_p
                    and row["perturbation_type"] == perturbation_type
                    and row["model"] == model
                ]

                rows.sort(
                    key=lambda row: row["perturbation_magnitude"]
                )

                x = [
                    100 * row["perturbation_magnitude"]
                    for row in rows
                ]

                y = [
                    row[metric]
                    for row in rows
                ]

                ax.plot(x, y, **style)

            theta_label = (
                "∞" if np.isinf(theta_p)
                else str(theta_p)
            )

            perturbation_label = (
                perturbation_type.replace("_", " ").title()
            )

            ax.set_title(
                f"{perturbation_label}, θp = {theta_label}"
            )

            ax.grid(alpha=0.3)

            if ylim is not None:
                ax.set_ylim(ylim)

            if j == 0:
                ax.set_ylabel(ylabel)

            if i == len(perturbation_types) - 1:
                ax.set_xlabel("Population reduction (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=2
    )

    fig.suptitle(title, fontsize=16)

    fig.tight_layout(rect=[0, 0, 1, 0.88])

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_exp2_results(summary_results, prefix):
    """
    Generate Experiment 2 figures, one set per S_max (2 sets).
    :param summary_results:
    :param prefix:
    :return:
    """

    probability_ylim = (-0.02, 1.02)

    figures = [
        ("probability_recovered", "Probability of recovery",
         "Recovery Probability Following Population Perturbations",
         "recovery_probability", probability_ylim),
        ("probability_species_loss", "Probability of species loss",
         "Species Loss Following Population Perturbations",
         "species_loss", probability_ylim),
        ("probability_alternative_state",
         "Probability of alternative state",
         "Alternative Stable States Following Perturbations",
         "alternative_state", probability_ylim),
        ("probability_unresolved", "Probability unresolved",
         "Unresolved Trajectories at the End of the Simulation",
         "unresolved", probability_ylim),
        ("probability_runaway", "Probability of runaway growth",
         "Runaway Population Growth Following Perturbations",
         "runaway", probability_ylim),
        ("median_recovery_time", "Median recovery time",
         "Recovery Time Following Population Perturbations",
         "recovery_time", None),
        ("mean_transient_amplification",
         "Mean transient amplification",
         "Transient Amplification of Population Perturbations",
         "transient_amplification", None),
        ("mean_final_deviation", "Mean final relative deviation",
         "Final Deviation from Equilibrium",
         "final_deviation", None),
        ("mean_transient_near_extinction_count",
         "Mean transient near-extinction count",
         "Species Falling Below 1% of Equilibrium During Recovery",
         "transient_near_extinctions", None),
    ]

    S_max_values = sorted(
        {row["S_max"] for row in summary_results},
        reverse=True
    )

    for S_max in S_max_values:

        for metric, ylabel, title, name, ylim in figures:

            plot_exp2_metric(
                summary_results,
                metric,
                ylabel,
                title,
                f"{prefix}_smax{S_max}_{name}.png",
                ylim=ylim,
                S_max=S_max
            )

#8. Main experiment pipeline
def main():
    """
    Configure and execute the selected experiment.
    """

    args = parse_arguments()

    create_output_directories()

    N = config.N
    theta_p_values = config.THETA_P_VALUES

    # =====================
    # Baseline experiment
    # ===================

    if args.experiment == "reproduction":

        rng = np.random.default_rng(
            config.RANDOM_SEED
        )

        if args.pilot:

            n_replicates = config.TEST_REPLICATES
            prefix = "baseline_pilot"

        else:

            n_replicates = config.N_REPLICATES
            prefix = "baseline"

        print("=" * 65)
        print("BASELINE ECOLOGICAL STABILITY EXPERIMENT")
        print("=" * 65)

        print(f"Pilot experiment: {args.pilot}")
        print(f"Number of species: {N}")
        print(f"Connectance: {config.C}")
        print(f"Replicates per setting: {n_replicates}")
        print(f"Number of settings: {len(theta_p_values)}")

        print(
            f"Total communities: "
            f"{len(theta_p_values) * n_replicates}"
        )

        print(f"Random seed: {config.RANDOM_SEED}")
        print("=" * 65)

        raw_results, summary_results = run_baseline_experiment(
            N=N,
            n_replicates=n_replicates,
            theta_p_values=theta_p_values,
            rng=rng
        )

        save_results_csv(
            raw_results,
            f"{prefix}_raw.csv"
        )

        save_results_csv(
            summary_results,
            f"{prefix}_summary.csv"
        )

        plot_baseline_results(
            summary_results,
            prefix
        )

    # =============================
    # Experiment 1: Local stability
    # ==============================

    elif args.experiment == "1":

        rng = np.random.default_rng(
            config.EXP1_RANDOM_SEED
        )

        if args.pilot:

            n_replicates = config.EXP1_PILOT_REPLICATES
            prefix = "exp1_sensitivity_pilot"

        else:

            n_replicates = config.EXP1_REPLICATES
            prefix = "exp1_sensitivity"

        n_communities = (
            len(theta_p_values) * n_replicates
        )

        n_evaluations = (
            n_communities * len(config.EXP1_SCENARIOS)
        )

        print("=" * 65)
        print("EXPERIMENT 1: NONLINEAR SATURATION AND STABILITY")
        print("=" * 65)

        print(f"Pilot experiment: {args.pilot}")
        print(f"Number of species: {N}")
        print(f"Connectance: {config.C}")
        print(f"Replicates per setting: {n_replicates}")
        print(f"Number of settings: {len(theta_p_values)}")

        print(
            f"Number of saturation treatments: "
            f"{len(config.EXP1_SCENARIOS)}"
        )

        print(f"Total communities: {n_communities}")
        print(f"Total model evaluations: {n_evaluations}")
        print(f"Random seed: {config.EXP1_RANDOM_SEED}")

        print("\nSaturation treatments:")

        for scenario in config.EXP1_SCENARIOS:

            h_B, h_H = config.SATURATION_SCENARIOS[
                scenario
            ]

            print(
                f"  {scenario}: "
                f"h_B = {h_B}, h_H = {h_H}"
            )

        print("=" * 65)

        raw_results, summary_results = run_exp1(
            N=N,
            n_replicates=n_replicates,
            theta_p_values=theta_p_values,
            rng=rng
        )

        save_results_csv(
            raw_results,
            f"{prefix}_raw.csv"
        )

        save_results_csv(
            summary_results,
            f"{prefix}_summary.csv"
        )

        plot_exp1_results(
            summary_results,
            prefix
        )
    # Experiment 2
    elif args.experiment == "2":

        rng = np.random.default_rng(
            config.EXP2_RANDOM_SEED
        )

        n_replicates = (
            config.EXP2_PILOT_REPLICATES
            if args.pilot
            else config.EXP2_REPLICATES
        )

        prefix = (
            "exp2_pilot"
            if args.pilot
            else "exp2"
        )

        print("=" * 65)
        print("EXPERIMENT 2: DISTURBANCE RECOVERY (MODEL B vs C)")
        print("=" * 65)
        print(f"Pilot experiment: {args.pilot}")
        print(f"Number of species: {config.EXP2_N}")
        print(f"Connectance: {config.C}")
        print(f"S_max regimes: {config.EXP2_S_MAX_VALUES}")
        print(f"theta_p values: {config.EXP2_THETA_P_VALUES}")
        print(f"Stable communities per setting: {n_replicates}")
        print(f"Random seed: {config.EXP2_RANDOM_SEED}")
        print("=" * 65)

        raw_results, acceptance_results = run_exp2(
            N=config.EXP2_N,
            n_replicates=n_replicates,
            theta_p_values=config.EXP2_THETA_P_VALUES,
            rng=rng
        )

        summary_results = summarize_exp2_results(
            raw_results
        )

        paired_results = summarize_exp2_paired_results(
            raw_results
        )

        save_results_csv(
            raw_results,
            f"{prefix}_raw.csv"
        )

        save_results_csv(
            summary_results,
            f"{prefix}_summary.csv"
        )

        save_results_csv(
            paired_results,
            f"{prefix}_paired_summary.csv"
        )

        save_results_csv(
            acceptance_results,
            f"{prefix}_acceptance.csv"
        )

        plot_exp2_results(
            summary_results,
            prefix
        )

    print("\nExperiment completed successfully.")

if __name__ == "__main__":
    main()