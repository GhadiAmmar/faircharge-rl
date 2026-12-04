"""One colour per method, the same in every figure (Playbook 3.6).

Owner: C (task C1). Contracts: Team Playbook v2.1, Section 3.

Two shades of each member's colour for their two methods, greys for the rules, black for MPC and dashed
black for the oracle. Method keys are the algo names of the registry plus the rule names.
"""
from __future__ import annotations

# Okabe-Ito based colours (distinguishable with the common kinds of colour blindness).
_STYLE = {
    # A, value-based: blue
    "d3qn": {"color": "#0072B2"}, "qrdqn": {"color": "#56B4E9"},
    # B, policy gradient: green
    "ppo": {"color": "#007A5A"}, "percar_ppo": {"color": "#5FCFA6"},
    # C, off-policy actor-critic: vermillion/orange (pref-SAC shares SAC's family, third shade)
    "sac": {"color": "#D55E00"}, "td3": {"color": "#F0A06A"}, "pref_sac": {"color": "#8F3E00"},
    # D, safe RL and imitation: purple
    "masked_ppo": {"color": "#8E3B8C"}, "bc": {"color": "#D9A0D7"},
    # rules: greys
    "afap": {"color": "#4D4D4D"}, "rr": {"color": "#737373"}, "edf": {"color": "#969696"},
    "llf": {"color": "#B5B5B5"}, "price_llf": {"color": "#CFCFCF"},
    # references
    "mpc": {"color": "#000000", "linestyle": "-"}, "oracle": {"color": "#000000", "linestyle": "--"},
}
LABELS = {
    "d3qn": "D3QN", "qrdqn": "QR-DQN", "ppo": "PPO", "percar_ppo": "Per-car PPO", "sac": "SAC", "td3": "TD3",
    "pref_sac": "Pref-SAC", "masked_ppo": "Masked PPO", "bc": "BC (oracle)", "afap": "AFAP", "rr": "Round-robin",
    "edf": "EDF", "llf": "LLF", "price_llf": "Price-aware LLF", "mpc": "MPC", "oracle": "LP oracle",
}
GREY_RULES = ("afap", "rr", "edf", "llf", "price_llf")
MAX_COLOURED_SERIES = 8   # per panel (member brief): use direct labels instead of more colours


def style(method: str) -> dict:
    """Matplotlib kwargs (color, linestyle) for a method key."""
    if method not in _STYLE:
        raise KeyError(f"no plot style for {method!r}; known: {sorted(_STYLE)}")
    return {"linestyle": "-", **_STYLE[method]}


def label(method: str) -> str:
    return LABELS.get(method, method)


def check_panel(methods) -> None:
    """Raises if a panel would show more than MAX_COLOURED_SERIES coloured (non-grey, non-black) series."""
    coloured = [m for m in methods if m not in GREY_RULES and m not in ("mpc", "oracle")]
    if len(coloured) > MAX_COLOURED_SERIES:
        raise ValueError(f"{len(coloured)} coloured series in one panel (max {MAX_COLOURED_SERIES})")
