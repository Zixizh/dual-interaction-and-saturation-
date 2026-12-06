"""
Configuration settings for the dual-interaction ecological community
stability project.

Baseline parameters are based on Mougi (2024)
Nonlinear saturation parameters define our extension.
"""

#1. Community Structure
N = 200     # Number of Species
C = 0.3     # Network connectance

#2. Interaction and abundance parameters

THETA = 5.0     # Beta distribution shape parameter

B_MAX = 0.1     # Maximum beneficial strength
H_MAX = 0.1     # Maximum harmful strength
S_MAX = 1.0      # Maximum self-regulation strength

#3. Interaction duality

THETA_P_VALUES = [
    0,
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    1,
    2,
    5,
    10,
    50,
    100,
    float("inf")
]

#4. Baseline experiment settings

N_REPLICATES = 1000     # Communities per theta_p value

#5. Development and testing settings

TEST_N = 5                  # Small community for debugging
TEST_REPLICATES = 20        # Replicates for preliminary tests

#6. Reproducibility

RANDOM_SEED = 42

#7. Nonlinear saturation parameters

H_B_DEFAULT = 2.0
H_H_DEFAULT = 2.0

# Maximum saturation strengths to investigate
# zero means linear interactions
SATURATION_LEVELS = [
    0.0, 0.5, 1.0, 2.0, 5.0, 10.0
]

#8. Saturation experiment scenarios

# Each scenario species the maximum saturation
# coefficients for beneficial and harmful effects

SATURATION_SCENARIOS = {
"none": (0.0, 0.0),
    "beneficial_only": (H_B_DEFAULT, 0.0),
    "harmful_only": (0.0, H_H_DEFAULT),
    "both": (H_B_DEFAULT, H_H_DEFAULT)
}

#9. Experiment 1: Local Stability

# Number of random communities generated per theta_p.
EXP1_REPLICATES = 500

# Number of communities per theta_p for the pilot testing (small trial).
EXP1_PILOT_REPLICATES = TEST_REPLICATES

# Maximum saturation coefficients tested in Experiment 1
EXP1_SATURATION_LEVELS = [0.25, 0.5, 1.0, 2.0]

# Saturation treatments included in Experiment 1.
EXP1_SCENARIOS = [
    "none",
    "beneficial_only",
    "harmful_only",
    "both"
]

# Display labels for experimental figures.
EXP1_SCENARIO_LABELS = {
    "none": "No saturation",
    "beneficial_only": "Beneficial saturation",
    "harmful_only": "Harmful saturation",
    "both": "Both saturated"
}

# Independent random seed for Experiment 1.
EXP1_RANDOM_SEED = 43

#10. Experiment 2: Recovery from finite population perturbations

# Community parameters
EXP2_N = 50

EXP2_THETA_P_VALUES = [
    0,
    1,
    float("inf")
]

# Self-regulation regimes (S_max values).
# 1.0: strongly self-regulated regime (same as the other experiments).
# 0.25: weakly self-regulated regime, calibrated so that about 50% of
#       singular (theta_p = 0) Model B communities are locally stable
#       (N = 50, C = 0.3, h_B = h_H = 2; 400 communities, P = 0.48).
EXP2_S_MAX_VALUES = [
    1.0,
    0.25
]

# Maximum saturation coefficients
EXP2_H_B = 2.0
EXP2_H_H = 2.0

# Number of locally stable community replicates
EXP2_REPLICATES = 300
EXP2_PILOT_REPLICATES = 20

# Perturbation magnitudes
# (0.01 is excluded because it equals the 1% recovery tolerance.)
EXP2_PERTURBATION_LEVELS = [
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90
]

# Perturbation types
EXP2_PERTURBATION_TYPES = [
    "community_wide",
    "selective"
]

EXP2_SELECTIVE_FRACTION = 0.20

# Numerical integration parameters
EXP2_SOLVER = "LSODA"
EXP2_RTOL = 1e-8
EXP2_ATOL = 1e-10

# Simulation duration
EXP2_RECOVERY_TIMESCALES = 20
# Near the stability boundary |alpha| can be ~1e-3, so the cap
# must allow many relaxation times. Capped runs are flagged.
EXP2_MAX_TIME = 30000.0
EXP2_TIME_POINTS = 1001

# Recovery and persistence thresholds
EXP2_RECOVERY_TOLERANCE = 0.01
EXP2_EXTINCTION_THRESHOLD = 0.01
EXP2_RUNAWAY_THRESHOLD = 100.0

# A trajectory is considered settled when every |dX_i/dt| at the
# final time is below this value.
EXP2_SETTLED_TOLERANCE = 1e-6

# Final-state outcome categories (see analysis.classify_outcome).
EXP2_OUTCOMES = [
    "recovered",
    "species_loss",
    "alternative_state",
    "unresolved",
    "runaway",
    "solver_failure"
]

# Random seed
EXP2_RANDOM_SEED = 44