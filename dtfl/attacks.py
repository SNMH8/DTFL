"""Model-poisoning attacks (Section 4.6).

Attacks used to TRAIN the detector ("seen"):
  signflip       dW_mal = -alpha * dW                          (alpha = signflip_scale)
  gaussian       dW_mal = dW + N(0, sigma^2)                   (sigma = gaussian_sigma)
Attacks NOT used to train the detector ("unseen", generalization test):
  signflip_weak  dW_mal = -beta * dW, beta small (stealthier)  (beta = signflip_weak_scale)
  normnoise      random direction with the SAME L2 norm as the honest update (magnitude-stealthy)
  labelflip      data poisoning: the client trains honestly on FLIPPED labels (handled in simulation)
Adaptive attack (colluding, stays inside the benign variance; not used to train the detector):
  alie           "A Little Is Enough" (Baruch et al., 2019): all attackers send mu - z*sigma, where
                 mu / sigma are the coordinate-wise mean / std of the attackers' own honest updates
  ipm            Inner Product Manipulation (Xie et al., 2020): all attackers send -eps * mu
  minmax         Min-Max (Shejwalkar & Houmansadr, 2021): mu + gamma * p with p = -sigma, gamma as
                 large as possible while the malicious update is no farther from any reference
                 update than the reference updates are from each other
  alie_noisy     ALIE in which every attacker adds its own Gaussian noise (std = noise_scale * sigma)
                 so that the attackers' updates are no longer identical (evasion of collusion features)
  (all of them use the attackers' own honest updates as the reference: colluding, no access to
   the honest clients' updates)
Intermittent (on-off) attackers: <attack>_onoff attacks in each round with probability onoff_prob
  and sends an honest update otherwise (signflip_onoff, gaussian_onoff).
"""
from __future__ import annotations

import numpy as np

from scipy.stats import norm as _norm

SEEN_ATTACKS = ["signflip", "gaussian"]
UNSEEN_ATTACKS = ["signflip_weak", "normnoise", "labelflip"]
ADAPTIVE_ATTACKS = ["alie", "ipm", "minmax", "alie_noisy"]
DATA_ATTACKS = {"labelflip"}           # attacks applied to the local data, not to the update
COLLUSIVE_ATTACKS = {"alie", "ipm", "minmax", "alie_noisy"}   # need the honest updates of ALL attackers of the round


def base_attack(attack: str) -> str:
    """'signflip_onoff' -> 'signflip' (the on-off variant uses the same manipulation)."""
    return attack[:-len("_onoff")] if attack and attack.endswith("_onoff") else attack


def is_onoff(attack: str) -> bool:
    return bool(attack) and attack.endswith("_onoff")


def alie_z(n: int, f: int) -> float:
    """z of Baruch et al. (2019): s = floor(n/2 + 1) - f supporters needed; z = Phi^-1((n - s) / n)."""
    s = int(np.floor(n / 2 + 1)) - f
    return float(_norm.ppf((n - s) / n))


def apply_alie(honest: list[np.ndarray], n_participants: int) -> np.ndarray:
    D = np.stack(honest).astype(np.float64)
    mu, sd = D.mean(axis=0), D.std(axis=0)
    z = alie_z(n_participants, len(honest))
    return (mu - z * sd).astype(np.float32)


def apply_attack(delta: np.ndarray, attack: str, cfg_attack: dict, rng: np.random.Generator) -> np.ndarray:
    attack = base_attack(attack)
    if attack in (None, "none") or attack in DATA_ATTACKS or attack in COLLUSIVE_ATTACKS:
        return delta
    if attack == "signflip":
        return (-float(cfg_attack["signflip_scale"]) * delta).astype(np.float32)
    if attack == "signflip_weak":
        return (-float(cfg_attack.get("signflip_weak_scale", 1.0)) * delta).astype(np.float32)
    if attack == "gaussian":
        sigma = float(cfg_attack["gaussian_sigma"])
        return (delta + rng.normal(0.0, sigma, size=delta.shape)).astype(np.float32)
    if attack == "normnoise":
        direction = rng.normal(0.0, 1.0, size=delta.shape)
        direction /= np.linalg.norm(direction) + 1e-12
        scale = float(cfg_attack.get("normnoise_scale", 1.0))
        return (direction * np.linalg.norm(delta) * scale).astype(np.float32)
    raise ValueError(f"Unknown attack: {attack}")


def poison_labels(y: np.ndarray, attack: str) -> np.ndarray:
    if attack == "labelflip":
        return (1 - y).astype(y.dtype)
    return y


def apply_ipm(honest: list[np.ndarray], eps: float = 0.5) -> np.ndarray:
    return (-eps * np.stack(honest).astype(np.float64).mean(axis=0)).astype(np.float32)


def apply_minmax(honest: list[np.ndarray], gamma_init: float = 10.0, tol: float = 1e-3) -> np.ndarray:
    D = np.stack(honest).astype(np.float64)
    mu, p = D.mean(axis=0), -D.std(axis=0)
    sq = (D ** 2).sum(axis=1)
    max_ref = float(np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * D @ D.T, 0).max()))

    def ok(g):
        m = mu + g * p
        return float(np.sqrt(((D - m) ** 2).sum(axis=1)).max()) <= max_ref

    lo, hi = 0.0, gamma_init
    while ok(hi) and hi < 1e4:                 # make sure hi is infeasible
        lo, hi = hi, hi * 2
    while hi - lo > tol * max(1.0, hi):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return (mu + lo * p).astype(np.float32)


def apply_collusive(attack: str, honest: list[np.ndarray], n_participants: int, cfg_attack: dict,
                    rng: np.random.Generator | None = None) -> list[np.ndarray]:
    """Returns one malicious update per attacker."""
    attack = base_attack(attack)
    f = len(honest)
    if attack == "alie":
        v = apply_alie(honest, n_participants)
    elif attack == "ipm":
        v = apply_ipm(honest, float(cfg_attack.get("ipm_eps", 0.5)))
    elif attack == "minmax":
        v = apply_minmax(honest)
    elif attack == "alie_noisy":
        v = apply_alie(honest, n_participants)
        sd = np.stack(honest).astype(np.float64).std(axis=0)
        scale = float(cfg_attack.get("alie_noise_scale", 0.5))
        rng = rng or np.random.default_rng(0)
        return [(v + scale * sd * rng.standard_normal(v.shape)).astype(np.float32) for _ in range(f)]
    else:
        raise ValueError(attack)
    return [v.copy() for _ in range(f)]
