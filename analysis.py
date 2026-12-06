"""
Analysis tools for ecological community dynamics.

Includes local stability analysis, asymptotic resilience,
population perturbations and numerical simulations.

These functions are shared across Models A, B and C.
"""
import numpy as np
from scipy.integrate import solve_ivp

import config
from models import dynamics_B, dynamics_glv


# 1. Eigenvalue calculation
def calculate_eigenvalues(J):
    """
    Calculate the eigenvalues of an equilibrium Jacobian.

    :param J:
    :return:
        Eigenvalue array of length N.
    """
    eigenvalues = np.linalg.eigvals(J)
    return eigenvalues


# 2. Spectral abscissa
def spectral_abscissa(eigenvalues):
    """
    Calculate the largest real part of the eigenvalues.

    :param eigenvalues:
    :return:
        alpha: Spectral abscissa.
    """
    alpha = float(np.max(eigenvalues.real))
    return alpha


# 3. Local stability classification
def classify_stability(alpha, tolerance=1e-10):
    """
    Classify local stability using the spectral abscissa.

    :param alpha:
    :param tolerance:
    :return:
        "stable", "unstable" or "inconclusive"
    """
    if alpha < -tolerance:
        return "stable"
    elif alpha > tolerance:
        return "unstable"
    return "inconclusive"


# 4. Asymptotic resilience
def asymptotic_resilience(alpha, tolerance=1e-10):
    """
    Calculate the asymptotic recovery rate of a locally stable
    equilibrium.

    :param alpha:
    :param tolerance:
    :return:
        Resilience (-alpha) if stable.
        NaN otherwise.
    """
    if classify_stability(alpha, tolerance) == "stable":
        return -alpha
    return np.nan


# 5. Combined stability analysis
def analyze_stability(J, tolerance=1e-10):
    """
    Perform local stability analysis of an equilibrium.

    :param J: Equilibrium Jacobian matrix (N x N)
    :param tolerance: Numerical stability threshold
    :return:
        Dictionary containing eigenvalues, spectral
        abscissa, stability and asymptotic resilience.
    """
    eigenvalues = calculate_eigenvalues(J)
    alpha = spectral_abscissa(eigenvalues)
    stability = classify_stability(alpha, tolerance)
    resilience = asymptotic_resilience(alpha, tolerance)
    return {
        "eigenvalues": eigenvalues,
        "alpha": alpha,
        "stability": stability,
        "stable": stability == "stable",
        "resilience": resilience
    }


# 6. Marginal interaction strength

def mean_absolute_interaction(J, G):
    """
    Calculate the mean absolute marginal interaction
    strength among connected directional effects.
    """

    interactions = J[G]

    if interactions.size == 0:
        return np.nan

    return float(np.mean(np.abs(interactions)))


def mean_signed_interaction(J, G):
    """Calculate the mean signed marginal interaction strength
    among connected directional effects."""
    interactions = J[G]

    if interactions.size == 0:
        return np.nan

    return float(np.mean(interactions))


# 7. Interaction sign reversals

def interaction_sign_reversal_frequency(
        J_baseline, J_treatment, G):
    """
    Calculate the proportion of connected directional
    effects that reverse their marginal signs relative
    to the baseline model.
    """

    baseline_interactions = J_baseline[G]
    treatment_interactions = J_treatment[G]

    if baseline_interactions.size == 0:
        return np.nan

    sign_reversals = (
            np.sign(baseline_interactions)
            * np.sign(treatment_interactions) < 0
    )

    return float(np.mean(sign_reversals))


# 8. Combined interaction analysis

def analyze_interactions(J_baseline, J_treatment, G):
    """Calculate marginal interaction statistics for a treatment."""

    mean_strength = mean_absolute_interaction(J_treatment, G)

    mean_signed_strength = mean_signed_interaction(J_treatment, G)

    reversal_frequency = interaction_sign_reversal_frequency(
        J_baseline, J_treatment, G
    )

    return {
        "mean_absolute_interaction": mean_strength,
        "mean_signed_interaction": mean_signed_strength,
        "sign_reversal_frequency": reversal_frequency
    }


# 9. Population perturbations
# for disturbance experiments.
def select_perturbed_species(N, fraction, rng):
    """Randomly select a fraction of species without replacement."""

    if not 0 < fraction <= 1:
        raise ValueError("Fraction must be between 0 and 1.")

    n_selected = max(1, int(round(N * fraction)))

    selected_species = rng.choice(
        N,
        size=n_selected,
        replace=False
    )

    return selected_species


def apply_perturbation(X_star, magnitude, selected_species=None):
    """Reduce equilibrium abundances by a specified fraction."""

    if not 0 <= magnitude < 1:
        raise ValueError("Perturbation magnitude must be in [0, 1).")

    X_initial = X_star.copy()

    if selected_species is None:

        # Community-wide perturbation
        X_initial *= (1 - magnitude)

    else:

        # Selective perturbation
        X_initial[selected_species] *= (1 - magnitude)

    return X_initial


# 10. Numerical integration
#  for disturbance experiments.
def calculate_simulation_duration(alpha):
    """Calculate simulation duration from local resilience."""

    if not np.isfinite(alpha) or alpha >= -1e-10:
        raise ValueError("Community must be locally stable.")

    duration = config.EXP2_RECOVERY_TIMESCALES / abs(alpha)

    return min(duration, config.EXP2_MAX_TIME)


def simulate_population_dynamics(model, X_initial, duration):
    """Simulate population dynamics following a perturbation."""

    X_star = model["X_star"]

    # Select the wanted differential equation
    if model["name"] == "B":

        def rhs(t, X):
            return dynamics_B(
                t,
                X,
                model["B"],
                model["H"],
                model["P"],
                model["s"],
                model["S_B"],
                model["S_H"],
                model["r"]
            )

    elif model["name"] in ("A", "C"):

        def rhs(t, X):
            return dynamics_glv(
                t,
                X,
                model["A"],
                model["r"]
            )

    else:
        raise ValueError("Unknown model type.")

    # Define the runaway population threshold
    runaway_limit = (
            config.EXP2_RUNAWAY_THRESHOLD * np.max(X_star)
    )

    def runaway_event(t, X):
        return runaway_limit - np.max(X)

    runaway_event.terminal = True
    runaway_event.direction = -1

    # Define recorded time points
    time_points = np.linspace(
        0,
        duration,
        config.EXP2_TIME_POINTS
    )

    # Numerically integrate the differential equations
    solution = solve_ivp(
        fun = rhs,
        t_span = (0, duration),
        y0 = X_initial,
        method = config.EXP2_SOLVER,
        t_eval = time_points,
        rtol = config.EXP2_RTOL,
        atol= config.EXP2_ATOL,
        events = runaway_event
    )

    # classify the integration outcome
    if solution.status == 1:
        status = "runaway"

    elif not solution.success:
        status = "solver_failure"

    else:
        status = "completed"

    # include the terminal event in the recorded trajectory
    times = solution.t
    populations = solution.y

    if status == "runaway":

        event_time = solution.t_events[0][0]
        event_population = solution.y_events[0][0]

        if event_time > times[-1]:
            times = np.append(times, event_time)

            populations = np.column_stack(
                (populations, event_population)
            )

    # Population growth rates at the final recorded state
    # used to decide whether the trajectory has settled.
    final_derivative = rhs(times[-1], populations[:, -1])

    capped = bool(duration >= config.EXP2_MAX_TIME)
    return {
        "t": times,
        "X": populations,
        "status": status,
        "success": solution.success,
        "message": solution.message,
        "duration": duration,
        "capped": capped,
        "final_time": float(times[-1]),
        "final_derivative": final_derivative,
        "nfev": solution.nfev
    }


# 11. Recovery and persistence metrics
# for disturbance experiments.
def calculate_relative_deviation(X, X_star):
    """Calculate maximum relative deviation at each time point."""

    relative_deviations = np.abs(
        (X - X_star[:, None]) / X_star[:, None]
    )
    return np.max(relative_deviations, axis=0)


def calculate_recovery_time(t, deviation, tolerance):
    """Find the first time after which recovery is maintained."""

    outside_tolerance = np.flatnonzero(
        deviation > tolerance + 1e-12
    )
    # Community was always within the recovery threshold
    if outside_tolerance.size == 0:
        return float(t[0])

    last_outside = outside_tolerance[-1]
    # Community has not recovered by the final time
    if last_outside == len(t) - 1:
        return np.nan
    return float(t[last_outside + 1])


def count_near_extinctions(X, X_star, threshold):
    """Count species that fall below the near-extinction threshold
    (relative to their own equilibrium) at any recorded time."""
    relative_abundances = X / X_star[:, None]

    near_extinction = np.any(
        relative_abundances < threshold,
        axis=1
    )
    return int(np.sum(near_extinction))


def count_final_extinctions(X_final, X_star, threshold):
    """Count species below the near-extinction threshold
    (relative to their own equilibrium) at the final time."""
    return int(np.sum(X_final / X_star < threshold))


def classify_outcome(status, recovered, X_final, X_star,
                     final_derivative,
                     extinction_threshold=None,
                     settled_tolerance=None):
    """
    Classify the final state of a perturbation simulation.

    Categories, checked in this order:
        solver_failure:    numerical integration failed.
        runaway:           an abundance exceeded the runaway limit.
        recovered:         every species returned to within the
                           recovery tolerance of X_star and stayed.
        species_loss:      at least one species is below the
                           near-extinction threshold at the end.
        alternative_state: all species persist and the system has
                           settled (max |dX/dt| below tolerance),
                           but away from X_star.
        unresolved:        still changing at the end of the run.
    """
    if extinction_threshold is None:
        extinction_threshold = config.EXP2_EXTINCTION_THRESHOLD

    if settled_tolerance is None:
        settled_tolerance = config.EXP2_SETTLED_TOLERANCE

    if status == "solver_failure":
        return "solver_failure"

    if status == "runaway":
        return "runaway"

    if recovered:
        return "recovered"

    if count_final_extinctions(
            X_final, X_star, extinction_threshold) > 0:
        return "species_loss"

    if np.max(np.abs(final_derivative)) < settled_tolerance:
        return "alternative_state"

    return "unresolved"


def analyze_recovery(result, X_star):
    """Calculate recovery metrics from a population trajectory."""

    t = result["t"]
    X = result["X"]

    deviation = calculate_relative_deviation(X, X_star)

    initial_deviation = float(deviation[0])
    final_deviation = float(deviation[-1])
    max_deviation = float(np.max(deviation))

    # Calculate transient amplification
    if initial_deviation > 0:
        amplification = max_deviation / initial_deviation
    else:
        amplification = np.nan

    # Only completed simulations can establish recovery
    if result["status"] == "completed":

        recovery_time = calculate_recovery_time(
            t,
            deviation,
            config.EXP2_RECOVERY_TOLERANCE
        )

        recovered = bool(np.isfinite(recovery_time))

    else:
        recovery_time = np.nan
        recovered = False

    transient_near_extinction_count = count_near_extinctions(
        X,
        X_star,
        config.EXP2_EXTINCTION_THRESHOLD
    )

    final_extinction_count = count_final_extinctions(
        X[:, -1],
        X_star,
        config.EXP2_EXTINCTION_THRESHOLD
    )

    final_derivative = result["final_derivative"]

    outcome = classify_outcome(
        result["status"],
        recovered,
        X[:, -1],
        X_star,
        final_derivative
    )

    return {
        "status": result["status"],
        "outcome": outcome,
        "capped": result["capped"],
        "recovered": recovered,
        "recovery_time": recovery_time,
        "initial_deviation": initial_deviation,
        "final_deviation": final_deviation,
        "max_deviation": max_deviation,
        "transient_amplification": amplification,
        "transient_near_extinction_count":
            transient_near_extinction_count,
        "final_extinction_count": final_extinction_count,
        "final_max_abs_derivative":
            float(np.max(np.abs(final_derivative)))
    }