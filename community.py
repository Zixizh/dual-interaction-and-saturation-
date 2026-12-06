"""
Random ecological community generation.

Parameter generation is based on Mougi (2024)
Dual species interactino and ecological community stability.

Matrix convention:
    Entry [i, j] represents the effects os species j on species i.
"""

import numpy as np
import config

#1. Network Generation
def generate_network(N, C, rng):
    """
    Generate a random symmetric interaction network.
    :param N:
    :param C:
    :param rng:
    :return:
        G: Boolean connectivity matrix (N x N)
    """
    G = rng.random((N, N)) < C

    # Retain only the upper triangle, excluding diagonal
    G = np.triu(G, k = 1)

    # Mirror connections to obtain a symmetric network
    G = G | G.T

    return G

#2. Beneficial and harmful interaction strengths
def generate_interaction_strengths(G, theta, B_max, H_max,
                                   rng):
    """
    Generate beneficial and harmful interaction strengths
    using symmetric Beta distributions.

    :param G:
    :param theta:
    :param B_max:
    :param H_max:
    :param rng:
    :return:
        B: Beneficial interaction matrix (N x N)
        H: Harmful interaction matrix (N x N)
    """
    B = B_max * rng.beta(theta, theta, size = G.shape)
    H = H_max * rng.beta(theta, theta, size = G.shape)
    # Remove interactions between unconnected species
    B = B * G
    H = H * G

    return B, H

#3. Interaction weights

def generate_interaction_weights(G, theta_p, rng):
    """
    Generate the relative contributions of beneficial and
    harmful effects for each directional interaction.

    theta_p = 0:
        Exclusively singular interactions.
    0 < theta_p < inf:
        All connected interactions have equal weights
    :param G:
    :param theta_p:
    :param rng:
    :return:
        P: Interaction weight matrix (N x N)
    """
    if theta_p == 0:
        P = rng.integers(0, 2, size = G.shape).astype(float)
    elif theta_p == float("inf"):
        P = np.full(G.shape, 0.5)
    else:
        P = rng.beta(theta_p, theta_p, size = G.shape)
    # Weights are irrelevant for unconnected species
    P = P * G
    return P

#4. Self-regulation

def generate_self_regulation(N, theta, S_max, rng):
    """
    Generate positive density-dependent self-regulation coefficients.

    :param N:
    :param theta:
    :param S_max:
    :param rng:
    :return:
        s: Self-regulation vector (N, 1)
    """
    s = S_max * rng.beta(theta, theta, size = N)
    return s

#5. Equilibrium abundances

def generate_equilibrium(N, theta, rng):
    """
    Generate positive equilibrium abundances.

    Intrinsic growth rates will later be calculated
    to make these abundances an equilibrium.
    :param N:
    :param theta:
    :param rng:
    :return:
        X_star: Equilibrium abundance vector (N, 1)
    """
    X_star = rng.beta(theta, theta, size = N)
    return X_star

#6. Saturation parameters

def generate_saturation(G, rng):
    """
    Generate normalized beneficial and harmful
    saturation coefficients from Uniform(0, 1)

    :param G:
    :param rng:
    :return:
        U_B: Normalized beneficial saturation matrix
        U_H: Normalized harmful saturation matrix
    """
    U_B = rng.uniform(
        0.0, 1.0, size = G.shape
    )
    U_H = rng.uniform(
        0.0, 1.0, size = G.shape
    )
    # Saturation only exists for connected species
    U_B = U_B * G
    U_H = U_H * G
    return U_B, U_H
def scale_saturation(U_B, U_H, h_B, h_H):
    """
    Scale normalized saturation matrices according to the
    selected experimental treatment

    :param U_B:
    :param U_H:
    :param h_B:
    :param h_H:
    :return:
        S_B: Beneficial saturation matrix
        S_H: Harmful saturation matrix
    """
    if not np.isfinite(h_B) or not np.isfinite(h_H):
        raise ValueError(
            "Saturation strengths must be finite"
        )
    if h_B < 0 or h_H < 0:
        raise ValueError(
            "Saturation strengths must be non-negative"
        )
    if h_B < 0 or h_H < 0:
        raise ValueError(
            "Saturation strengths must be non-negative"
        )
    S_B = h_B * U_B
    S_H = h_H * U_H

    return S_B, S_H
#7. Community assembly

def generate_community(theta_p, rng,
                       N = config.N,
                       C = config.C,
                       theta = config.THETA,
                       B_max = config.B_MAX,
                       H_max = config.H_MAX,
                       S_max = config.S_MAX,
                       include_saturation = False):
    """
    Generate all shared parameters for one random
    ecological community

    :param theta_p:
    :param rng:
    :param N:
    :param C:
    :param theta:
    :param B_max:
    :param H_max:
    :param S_max:
    :param include_saturation:
    :return:
        Dictionary containing the community parameters
    """
    G = generate_network(N, C, rng)

    B, H = generate_interaction_strengths(
        G, theta, B_max, H_max, rng
    )

    P = generate_interaction_weights(G, theta_p, rng)

    s = generate_self_regulation(N, theta, S_max, rng)

    X_star = generate_equilibrium(N, theta, rng)

    community = {
        "N": N,
        "C": C,
        "theta": theta,
        "theta_p": theta_p,
        "G": G,
        "B": B,
        "H": H,
        "P": P,
        "s": s,
        "X_star": X_star
    }
    # Generate additional parameters only when needed.
    if include_saturation:
        U_B, U_H = generate_saturation(G, rng)

        community["U_B"] = U_B
        community["U_H"] = U_H
    return community
