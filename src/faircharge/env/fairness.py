"""Fairness measures: Jain's index, Gini, on-track ratio (Playbook 2.3, 2.6).

Owner: A (task A1). Contracts: Team Playbook v2.1, Section 3.
"""

# Jain:     J = (sum x)^2 / (n * sum x^2), from 1/n (one car gets everything) to 1 (equal).
# On-track: x_j = min(1, e_j / (E_j * elapsed share of the car's stay)).
# Gini of final served ratios is reported by the evaluator.

# TODO(A1)
