"""Reward (Playbook 2.3).

Owner: A (task A1). Contracts: Team Playbook v2.1, Section 3.
"""

# r_t = - w_c * (price_t * sum(p_j) * dt) / C_ref
#       - w_u * sum over departing cars of (E_j - e_j) / E_norm
#       - w_f * (1 - J_t)
# J_t: Jain's index of the on-track ratios of the cars present (J_t = 1 if fewer than 2 cars).
# C_ref = mean price * P_bar * dt. Defaults w_c = 1, w_u = 6, w_f = 0.5 (configs/env.yaml).
# info["reward_terms"] = {"cost", "unmet", "fair"}

# TODO(A1)
