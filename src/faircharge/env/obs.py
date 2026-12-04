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
PRICE_RANK_IN_DAY = 116        # share of the day's quarter-hours that are cheaper than now, in [0, 1]
SIN_TOD = 117
COS_TOD = 118
OCCUPANCY = 119                # N_occ / N
LAST_POWER = 120               # last step's power / P_bar
OBS_DIM = 121
PREF_WEIGHTS = slice(121, 124)  # (w_c, w_u, w_f) / PREF_SCALE, only when cfg.pref_cond
PREF_SCALE = (2.0, 6.0, 2.0)    # keeps the appended weights inside the observation bounds
OBS_LOW, OBS_HIGH = -1.0, 5.0   # price ratios clipped to 5
# "mean price" is the mean over the train-split prices: one constant for every env, so val/test agents see
# the same scaling they were trained with.

# ev_table() columns: raw per-slot state in SORTED order (rules, MPC, D's mask, replay tool).
# Only present-time information: estimated departures, never the real ones.
OCC = 0              # 1 if a car is plugged in
KWH_LEFT = 1         # requested minus delivered (kWh)
HOURS_LEFT = 2       # hours until the ESTIMATED departure (0 once passed)
LAXITY_H = 3         # hours_left - kwh_left / r_bar
SERVED_RATIO = 4     # delivered / requested
ON_TRACK = 5         # on-track ratio (fairness.on_track_ratio)
RATE_NEEDED_KW = 6   # kWh left / hours left (kW needed to finish on time)
ARR_STEP = 7         # arrival step
EST_DEP_STEP = 8     # estimated departure step
REQ_KWH = 9          # requested energy (kWh)
DELIVERED_KWH = 10   # delivered so far (kWh)
PORT = 11            # physical port index (stable while the car stays)
EV_TABLE_COLS = 12
