# Dual Interaction Stability
Investigating the effects of interaction duality and density-dependent saturation on ecological community stability using generalized Lotka–Volterra models building upon Mougi's (2024) work. BIOL 309 research project, McGill University (2026).

## Models used

- **Model A** is the Mougi linear generalized Lotka–Volterra baseline model
- **Model B** Our proposed nonlinear saturation model
- **Model C** is a linear control matched to Model B's Jacobian at the target equilibrium using Model A

## File organization

| Path | Purpose                                      |
| --- |----------------------------------------------|
| `config.py` | Experimental settings                        |
| `community.py` | Generating random ecological communities     |
| `models.py` | Code for the Models A, B, and C              |
| `analysis.py` | Stability, simulation, and recovery analysis |
| `main.py` | Experiment execution pipeline                |
| `results/` | Generated experimental results               |
| `figures/` | Generated experimental figures               |

The following libraries were used and are required to run the code:
- numpy
- scipy
- matplotlib

To run the experiments, input the experiment in the terminal like so:
- python main.py --experiment 1 --pilot
- python main.py --experiment 1
- python main.py --experiment 2 --pilot
- python main.py --experiment 2