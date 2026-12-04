"""Observation layout (fixed by Playbook 3.3) and ev_table() column constants.

Owner: A (task A1). Contracts: Team Playbook v2.1, Section 3.
"""

N_SLOTS = 16
SLOT_DIM = 7
# Per slot s, indices 7s .. 7s+6, slots sorted by laxity (most urgent first):
SLOT_FEATURES = (
    "occupied",
    "kwh_left / E_norm",
    "hours_left / T_norm",
    "laxity / T_norm",          # clipped to [-1, 1]
    "served_ratio",
    "on_track_ratio",
    "rate_needed / r_bar",
)

# Global features
PRICE_NOW = 112                # price now / mean price
PRICE_NEXT_1H = 113            # mean price next 1 h / mean
PRICE_NEXT_4H = 114            # mean price next 4 h / mean
MIN_PRICE_NEXT_4H = 115        # min price next 4 h / mean
PRICE_RANK_IN_DAY = 116
SIN_TOD = 117
COS_TOD = 118
OCCUPANCY = 119                # N_occ / N
LAST_POWER = 120               # last step's power / P_bar
OBS_DIM = 121
PREF_WEIGHTS = slice(121, 124)  # (w_c, w_u, w_f), only when cfg.pref_cond
OBS_LOW, OBS_HIGH = -1.0, 5.0   # price ratios clipped to 5

# TODO(A1): ev_table() column indices, imported by rules, MPC and D's mask:
# OCC, KWH_LEFT, LAXITY_H, ...
