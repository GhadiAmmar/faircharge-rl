"""Double + dueling DQN with n-step returns, own PyTorch code (meta action).

Owner: A (task A2-A3). Contracts: Team Playbook v2.1, Section 3.

Pieces (all in this file, no SB3):
    RunningMeanStd   observation normalisation, updated while training, frozen for evaluation and in the checkpoint
    DuelingQNet      shared MLP trunk -> value head V(s) and advantage head A(s, a); Q = V + A - mean_a A
    NStepReplay      ring buffer of n-step transitions (s, a, R_n, s_n, gamma^k or 0 at episode end)
    train()          epsilon-greedy collection, Double-DQN target, Huber loss, Adam, gradient clipping,
                     soft (Polyak) or hard target updates, periodic validation through the shared EvalTracker

Config keys (configs/algos/d3qn.yaml): net_arch, learning_rate, buffer_size, batch_size, gamma, loss (huber|mse),
target_update {type: soft, tau} | {type: hard, interval}, exploration {eps_start, eps_end, fraction}, n_step,
grad_clip, learning_starts, train_freq, gradient_steps, obs_norm, device, torch_threads.
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np

from faircharge.rl.callbacks import EpisodeReturns, EvalTracker, run_meta
from faircharge.rl.common import FrozenObsNorm
from faircharge.rl.registry import register_loader, register_trainer

DEFAULTS = {
    "net_arch": [256, 256],
    "learning_rate": 1.0e-4,
    "buffer_size": 200_000,
    "batch_size": 256,
    "gamma": None,                                  # None -> env gamma (configs/env.yaml)
    "loss": "huber",
    "target_update": {"type": "soft", "tau": 0.005},
    "exploration": {"eps_start": 1.0, "eps_end": 0.05, "fraction": 0.3},
    "n_step": 3,
    "grad_clip": 10.0,
    "learning_starts": 5000,
    "train_freq": 1,
    "gradient_steps": 1,
    "obs_norm": True,
    "obs_clip": 10.0,
    "device": "cpu",
    "torch_threads": None,
    "log_every": 5000,
}


def resolve_config(algo_cfg: dict, env_gamma: float) -> dict:
    unknown = set(algo_cfg) - set(DEFAULTS) - {"algo", "action_mode", "env", "eval_every"}
    if unknown:
        raise KeyError(f"d3qn: unknown config keys {sorted(unknown)}")
    c = {**DEFAULTS, **{k: v for k, v in algo_cfg.items() if k in DEFAULTS}}
    c["exploration"] = {**DEFAULTS["exploration"], **(algo_cfg.get("exploration") or {})}
    c["target_update"] = dict(algo_cfg.get("target_update") or DEFAULTS["target_update"])
    if c["gamma"] is None:
        c["gamma"] = env_gamma
    if c["target_update"].get("type") not in ("soft", "hard"):
        raise ValueError("target_update.type must be 'soft' or 'hard'")
    if c["loss"] not in ("huber", "mse"):
        raise ValueError("loss must be 'huber' or 'mse'")
    if int(c["n_step"]) < 1:
        raise ValueError("n_step must be >= 1")
    return c


# ----------------------------------------------------------------------------- observation normalisation
class RunningMeanStd:
    """Parallel (Chan et al.) running mean/variance, the same update SB3's VecNormalize uses."""

    def __init__(self, shape, eps: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).reshape(-1, *self.mean.shape)
        b_mean, b_var, b_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta, total = b_mean - self.mean, self.count + b_count
        self.mean = self.mean + delta * b_count / total
        m2 = self.var * self.count + b_var * b_count + delta**2 * self.count * b_count / total
        self.var, self.count = m2 / total, total

    def frozen(self, clip: float) -> FrozenObsNorm:
        return FrozenObsNorm(self.mean.copy(), self.var.copy(), clip=clip)


class _Identity:
    def __call__(self, obs):
        return np.asarray(obs, dtype=np.float32)


# ----------------------------------------------------------------------------- network
def build_qnet(obs_dim: int, n_actions: int, net_arch):
    import torch.nn as nn

    class DuelingQNet(nn.Module):
        def __init__(self):
            super().__init__()
            layers, d = [], obs_dim
            for h in net_arch[:-1]:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.trunk = nn.Sequential(*layers)
            h = net_arch[-1]
            self.value = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, 1))
            self.advantage = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, n_actions))

        def forward(self, x):
            z = self.trunk(x)
            a = self.advantage(z)
            return self.value(z) + a - a.mean(dim=1, keepdim=True)

    if not net_arch:
        raise ValueError("net_arch needs at least one layer")
    return DuelingQNet()


# ----------------------------------------------------------------------------- replay
class NStepReplay:
    """Ring buffer of n-step transitions for one environment.

    Stores (s_t, a_t, R = sum_{k<n} gamma^k r_{t+k}, s_{t+n}, disc) with disc = gamma^n, or 0 when the episode
    terminated inside the window (the end of the day is a true terminal state: the clock is in the observation).
    At an episode end the remaining 1..n-1 step windows are flushed with their shorter horizons.
    """

    def __init__(self, capacity: int, obs_dim: int, n: int, gamma: float):
        self.capacity, self.n, self.gamma = int(capacity), int(n), float(gamma)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros(self.capacity, dtype=np.int64)
        self.ret = np.zeros(self.capacity, dtype=np.float32)
        self.disc = np.zeros(self.capacity, dtype=np.float32)
        self.pos = self.size = 0
        self._window: deque = deque()

    def add(self, obs, action: int, reward: float, next_obs, terminated: bool, truncated: bool) -> None:
        self._window.append((np.asarray(obs, dtype=np.float32), int(action), float(reward)))
        if len(self._window) == self.n:
            self._emit(next_obs, terminated)
        if terminated or truncated:
            while self._window:
                self._emit(next_obs, terminated)

    def _emit(self, next_obs, terminated: bool) -> None:
        ret = sum(self.gamma**k * r for k, (_, _, r) in enumerate(self._window))
        k = len(self._window)
        obs, action, _ = self._window.popleft()
        i = self.pos
        self.obs[i], self.act[i], self.ret[i] = obs, action, ret
        self.next_obs[i] = next_obs
        self.disc[i] = 0.0 if terminated else self.gamma**k
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch_size)
        return self.obs[idx], self.act[idx], self.ret[idx], self.next_obs[idx], self.disc[idx]


def epsilon(step: int, total: int, exploration: dict) -> float:
    span = max(1.0, float(exploration["fraction"]) * total)
    frac = min(1.0, step / span)
    return float(exploration["eps_start"] + frac * (exploration["eps_end"] - exploration["eps_start"]))


# ----------------------------------------------------------------------------- checkpoint + loader
def save_checkpoint(path, qnet, norm, c: dict, obs_dim: int, n_actions: int, env_step: int) -> None:
    import torch

    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in qnet.state_dict().items()},
        "obs_dim": obs_dim, "n_actions": n_actions, "net_arch": list(c["net_arch"]), "env_step": env_step,
        "norm": None if norm is None else {"mean": norm.mean, "var": norm.var, "clip": norm.clip, "eps": norm.eps},
    }, str(path))


def policy_from_checkpoint(path):
    import torch

    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    qnet = build_qnet(ck["obs_dim"], ck["n_actions"], ck["net_arch"])
    qnet.load_state_dict(ck["state_dict"])
    qnet.eval()
    n = ck["norm"]
    norm = _Identity() if n is None else FrozenObsNorm(n["mean"], n["var"], clip=n["clip"], eps=n["eps"])
    return greedy_policy(qnet, norm, torch.device("cpu"))


def greedy_policy(qnet, norm, device):
    import torch

    def policy(obs, env=None) -> int:
        x = torch.as_tensor(norm(obs), device=device).reshape(1, -1)
        with torch.no_grad():
            return int(qnet(x).argmax(dim=1).item())

    return policy


@register_loader("d3qn")
def load(run_dir):
    return policy_from_checkpoint(Path(run_dir) / "best_model.pt")


# ----------------------------------------------------------------------------- training
@register_trainer("d3qn")
def train(cfg: dict, env_fns, run_dir) -> dict:
    import torch
    import torch.nn.functional as F

    run_dir = Path(run_dir)
    if cfg["action_mode"] != "meta":
        raise ValueError("d3qn needs action_mode: meta (Discrete(17))")
    c = resolve_config(cfg["algo_cfg"], env_fns.cfg.gamma)
    if c["torch_threads"]:
        torch.set_num_threads(int(c["torch_threads"]))
    device = torch.device("cuda" if c["device"] == "auto" and torch.cuda.is_available() else
                          "cpu" if c["device"] == "auto" else c["device"])
    seed, total = int(cfg["seed"]), int(cfg["steps"])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    env = env_fns.make(seed=seed)
    obs_dim, n_actions = env.observation_space.shape[0], int(env.action_space.n)
    qnet = build_qnet(obs_dim, n_actions, c["net_arch"]).to(device)
    target = build_qnet(obs_dim, n_actions, c["net_arch"]).to(device)
    target.load_state_dict(qnet.state_dict())
    target.eval()
    for p in target.parameters():
        p.requires_grad_(False)
    optim = torch.optim.Adam(qnet.parameters(), lr=float(c["learning_rate"]))
    buffer = NStepReplay(min(int(c["buffer_size"]), max(total, 1)), obs_dim, int(c["n_step"]), c["gamma"])
    rms = RunningMeanStd(obs_dim) if c["obs_norm"] else None
    tracker = EvalTracker(run_dir, env_fns, cfg["eval_every"], run_meta(cfg))
    returns = EpisodeReturns()
    print(f"[d3qn] obs {obs_dim}, actions {n_actions}, net {c['net_arch']}, n_step {c['n_step']}, "
          f"gamma {c['gamma']}, target {c['target_update']}, device {device}")

    def norm_now():
        return rms.frozen(c["obs_clip"]) if rms is not None else _Identity()

    def to_t(x, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype, device=device)

    tau = float(c["target_update"].get("tau", 0.005))
    hard_every = int(c["target_update"].get("interval", 2000))
    losses, qmax = deque(maxlen=1000), deque(maxlen=1000)
    grad_updates = 0

    def evaluate(step):
        norm = norm_now()
        qnet.eval()
        tracker.evaluate(step, greedy_policy(qnet, norm, device),
                         lambda: save_checkpoint(run_dir / "best_model.pt", qnet, None if rms is None else norm,
                                                 c, obs_dim, n_actions, step),
                         returns.mean(), round(epsilon(step, total, c["exploration"]), 4))
        qnet.train()

    obs, _ = env.reset(seed=seed)
    if rms is not None:
        rms.update(obs)
    start, last_log = time.time(), 0
    for step in range(1, total + 1):
        eps = epsilon(step - 1, total, c["exploration"])
        if rng.random() < eps:
            action = int(rng.integers(n_actions))
        else:
            norm = norm_now()
            with torch.no_grad():
                action = int(qnet(to_t(norm(obs)).reshape(1, -1)).argmax(dim=1).item())
        next_obs, reward, terminated, truncated, _ = env.step(action)
        buffer.add(obs, action, reward, next_obs, terminated, truncated)
        returns.add(reward, terminated or truncated)
        if terminated or truncated:
            obs, _ = env.reset()
        else:
            obs = next_obs
        if rms is not None:
            rms.update(obs)

        if step >= int(c["learning_starts"]) and step % int(c["train_freq"]) == 0 and buffer.size >= c["batch_size"]:
            norm = norm_now()
            for _ in range(int(c["gradient_steps"])):
                o, a, r, o2, d = buffer.sample(int(c["batch_size"]), rng)
                o, o2 = to_t(norm(o)), to_t(norm(o2))
                a, r, d = to_t(a, torch.int64), to_t(r), to_t(d)
                q = qnet(o).gather(1, a.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    a_star = qnet(o2).argmax(dim=1, keepdim=True)                  # Double DQN: online picks,
                    y = r + d * target(o2).gather(1, a_star).squeeze(1)           # target evaluates
                loss = F.smooth_l1_loss(q, y) if c["loss"] == "huber" else F.mse_loss(q, y)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(qnet.parameters(), float(c["grad_clip"]))
                optim.step()
                grad_updates += 1
                losses.append(float(loss.item()))
                qmax.append(float(q.detach().mean().item()))
                if c["target_update"]["type"] == "soft":
                    with torch.no_grad():
                        for p_t, p in zip(target.parameters(), qnet.parameters()):
                            p_t.mul_(1.0 - tau).add_(p, alpha=tau)
                elif grad_updates % hard_every == 0:
                    target.load_state_dict(qnet.state_dict())

        if step - last_log >= int(c["log_every"]) or step == total:
            last_log = step
            sps = step / max(time.time() - start, 1e-9)
            print(f"[d3qn] step {step:>8,}  eps {eps:.3f}  ep_return {returns.mean():9.3f}  "
                  f"loss {np.mean(losses) if losses else float('nan'):.4f}  "
                  f"Q(s,a) {np.mean(qmax) if qmax else float('nan'):8.3f}  {sps:,.0f} steps/s", flush=True)
        if step % int(cfg["eval_every"]) == 0:
            evaluate(step)

    if tracker.last_step != total:
        evaluate(total)
    save_checkpoint(run_dir / "last_model.pt", qnet, None if rms is None else norm_now(), c, obs_dim, n_actions,
                    total)
    env.close()
    return tracker.finish(load(run_dir), total)
