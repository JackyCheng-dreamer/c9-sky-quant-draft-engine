"""Empirical-Bayes shrinkage LoL draft win-prob model + MCTS pick optimizer + Macro Objective EV."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


DEFAULT_CHAMP_POOL: Dict[str, Dict[str, object]] = {
    "Azir": {"role": "MID", "base_wr": 0.515, "tags": ("poke", "scaling", "engage")},
    "Orianna": {"role": "MID", "base_wr": 0.510, "tags": ("scaling", "teamfight", "control")},
    "Ahri": {"role": "MID", "base_wr": 0.506, "tags": ("pick", "mobility")},
    "Sejuani": {"role": "JGL", "base_wr": 0.512, "tags": ("frontline", "engage", "cc")},
    "Vi": {"role": "JGL", "base_wr": 0.508, "tags": ("pick", "dive", "engage")},
    "Viego": {"role": "JGL", "base_wr": 0.503, "tags": ("skirmish", "reset")},
    "Jinx": {"role": "ADC", "base_wr": 0.516, "tags": ("scaling", "teamfight")},
    "Kaisa": {"role": "ADC", "base_wr": 0.507, "tags": ("dive", "scaling")},
    "Varus": {"role": "ADC", "base_wr": 0.504, "tags": ("poke", "control")},
    "Rell": {"role": "SUP", "base_wr": 0.514, "tags": ("frontline", "engage", "teamfight")},
    "Nautilus": {"role": "SUP", "base_wr": 0.509, "tags": ("pick", "frontline", "engage")},
    "Lulu": {"role": "SUP", "base_wr": 0.505, "tags": ("enchanter", "scaling")},
    "KSante": {"role": "TOP", "base_wr": 0.511, "tags": ("frontline", "skirmish")},
    "Gnar": {"role": "TOP", "base_wr": 0.508, "tags": ("engage", "teamfight")},
    "Rumble": {"role": "TOP", "base_wr": 0.513, "tags": ("teamfight", "control", "early")},
}

SYNERGY_LOG_ODDS: Dict[Tuple[str, str], Tuple[float, int]] = {
    ("Azir", "Rell"): (0.14, 180),
    ("Orianna", "Sejuani"): (0.15, 160),
    ("Vi", "Ahri"): (0.18, 140),
    ("Jinx", "Lulu"): (0.16, 210),
    ("Kaisa", "Nautilus"): (0.13, 220),
    ("Rumble", "Gnar"): (0.10, 90),
    ("Sejuani", "Jinx"): (0.11, 150),
    ("Vi", "Kaisa"): (0.12, 175),
}

COUNTER_LOG_ODDS: Dict[Tuple[str, str], Tuple[float, int]] = {
    ("Rumble", "KSante"): (0.11, 120),
    ("Vi", "Azir"): (0.12, 130),
    ("Azir", "Orianna"): (0.05, 250),
    ("Rell", "Nautilus"): (0.08, 190),
    ("Gnar", "KSante"): (0.07, 140),
    ("Varus", "Jinx"): (0.09, 160),
}


def _logit(p: float) -> float:
    p_c = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p_c / (1.0 - p_c))


def _sigmoid(x: float) -> float:
    x_c = max(min(x, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-x_c))


def _shrink(raw_log_odds: float, n_games: int, prior_strength: float = 100.0) -> float:
    """Empirical-Bayes shrinkage toward 0 log-odds to prevent small-sample draft overfitting."""
    if n_games <= 0:
        return 0.0
    return raw_log_odds * (float(n_games) / (float(n_games) + float(prior_strength)))


def _lookup_pair(table: Dict[Tuple[str, str], Tuple[float, int]], a: str, b: str) -> Tuple[float, int]:
    if (a, b) in table:
        return table[(a, b)]
    if (b, a) in table:
        return table[(b, a)]
    return (0.0, 0)


def empirical_bayes_win_prob(
    blue_picks: List[str],
    red_picks: List[str],
    champ_pool: Dict[str, Dict[str, object]] = DEFAULT_CHAMP_POOL,
    prior_strength: float = 100.0,
) -> float:
    """Compute calibrated Blue-side win probability in (0, 1) using shrunk base + synergy + counter log-odds."""
    score = 0.0
    for c in blue_picks:
        score += _logit(float(champ_pool.get(c, {}).get("base_wr", 0.5)))
    for c in red_picks:
        score -= _logit(float(champ_pool.get(c, {}).get("base_wr", 0.5)))

    for i in range(len(blue_picks)):
        for j in range(i + 1, len(blue_picks)):
            lo, n = _lookup_pair(SYNERGY_LOG_ODDS, blue_picks[i], blue_picks[j])
            score += _shrink(lo, n, prior_strength)
    for i in range(len(red_picks)):
        for j in range(i + 1, len(red_picks)):
            lo, n = _lookup_pair(SYNERGY_LOG_ODDS, red_picks[i], red_picks[j])
            score -= _shrink(lo, n, prior_strength)

    for b in blue_picks:
        for r in red_picks:
            if (b, r) in COUNTER_LOG_ODDS:
                lo, n = COUNTER_LOG_ODDS[(b, r)]
                score += _shrink(lo, n, prior_strength)
            elif (r, b) in COUNTER_LOG_ODDS:
                lo, n = COUNTER_LOG_ODDS[(r, b)]
                score -= _shrink(lo, n, prior_strength)

    return _sigmoid(score)


@dataclass(frozen=True)
class DraftState:
    blue_picks: Tuple[str, ...] = ()
    red_picks: Tuple[str, ...] = ()
    bans: Tuple[str, ...] = ()
    side_to_pick: str = "BLUE"

    def available(self, champ_pool: Dict[str, Dict[str, object]] = DEFAULT_CHAMP_POOL) -> List[str]:
        used = set(self.blue_picks) | set(self.red_picks) | set(self.bans)
        used_roles = set(
            str(champ_pool[c]["role"])
            for c in (self.blue_picks if self.side_to_pick == "BLUE" else self.red_picks)
            if c in champ_pool
        )
        return [c for c, meta in champ_pool.items() if c not in used and str(meta["role"]) not in used_roles]

    def apply(self, champ: str) -> "DraftState":
        if self.side_to_pick == "BLUE":
            return DraftState(self.blue_picks + (champ,), self.red_picks, self.bans, "RED")
        return DraftState(self.blue_picks, self.red_picks + (champ,), self.bans, "BLUE")


def recommend_pick_mcts(
    state: DraftState,
    iterations: int = 300,
    seed: int = 42,
    champ_pool: Dict[str, Dict[str, object]] = DEFAULT_CHAMP_POOL,
) -> List[Dict[str, object]]:
    """Run deterministic seeded rollout evaluation / UCT bandit search over legal role picks."""
    cands = state.available(champ_pool)
    if not cands:
        return []
    rng = random.Random(seed)
    visits: Dict[str, int] = {c: 0 for c in cands}
    total_val: Dict[str, float] = {c: 0.0 for c in cands}
    c_uct = 0.65

    for t in range(1, iterations + 1):
        if t <= len(cands):
            chosen = cands[t - 1]
        else:
            chosen = max(
                cands,
                key=lambda c: (total_val[c] / visits[c]) + c_uct * math.sqrt(math.log(t) / visits[c]),
            )
        cur = state.apply(chosen)
        while len(cur.blue_picks) < 5 or len(cur.red_picks) < 5:
            opts = cur.available(champ_pool)
            if not opts:
                break
            cur = cur.apply(rng.choice(opts))
        wp_blue = empirical_bayes_win_prob(list(cur.blue_picks), list(cur.red_picks), champ_pool)
        val = wp_blue if state.side_to_pick == "BLUE" else (1.0 - wp_blue)
        visits[chosen] += 1
        total_val[chosen] += val

    ranked = [
        {
            "champion": c,
            "role": champ_pool[c]["role"],
            "expected_win_prob": round(total_val[c] / max(visits[c], 1), 4),
            "visits": visits[c],
        }
        for c in cands
    ]
    ranked.sort(key=lambda x: float(x["expected_win_prob"]), reverse=True)
    return ranked


def macro_objective_ev(
    current_win_prob: float,
    contest_success_prob: float,
    win_delta_on_secure: float,
    loss_delta_on_wipe: float,
    cross_map_trade_delta: float,
) -> Dict[str, object]:
    """Compare expected win-probability change: Contest Objective vs Cross-Map Trade."""
    p_s = min(max(float(contest_success_prob), 0.0), 1.0)
    ev_contest = p_s * float(win_delta_on_secure) + (1.0 - p_s) * float(loss_delta_on_wipe)
    ev_trade = float(cross_map_trade_delta)
    action = "CONTEST" if ev_contest >= ev_trade else "CROSS_MAP_TRADE"
    return {
        "base_win_prob": round(current_win_prob, 4),
        "ev_contest_delta": round(ev_contest, 4),
        "ev_trade_delta": round(ev_trade, 4),
        "edge_vs_alternative": round(abs(ev_contest - ev_trade), 4),
        "recommended_call": action,
    }
