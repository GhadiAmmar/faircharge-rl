"""Reward (Playbook 2.3).

Owner: A (task A1). Contracts: Team Playbook v2.1, Section 3.

r_t = - w_c * (price_t * sum(p_j) * dt) / C_ref
      - w_u * sum over departing cars of (E_j - e_j) / E_norm
      - w_f * (1 - J_t)
      - overload_penalty * overload_kw / P_bar          (power mode only, AB4; 0 otherwise)
J_t: Jain's index of the on-track ratios of the cars present (J_t = 1 if fewer than 2 cars).
C_ref = that day's mean price * P_bar * dt (same as the oracle, Playbook 9.1).
"""


def step_reward(cost_eur: float, unmet_kwh_departed: float, jain_t: float, overload_kw: float,
                weights: tuple, c_ref: float, e_norm_kwh: float, p_max_kw: float,
                overload_penalty: float) -> tuple[float, dict]:
    """Returns (reward, terms). The terms are the signed contributions, so sum(terms.values()) == reward."""
    w_c, w_u, w_f = weights
    terms = {
        "cost": -w_c * cost_eur / c_ref,
        "unmet": -w_u * unmet_kwh_departed / e_norm_kwh,
        "fair": -w_f * (1.0 - jain_t),
        "overload": -overload_penalty * overload_kw / p_max_kw,
    }
    return float(sum(terms.values())), terms
