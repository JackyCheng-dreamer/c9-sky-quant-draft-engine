"""Empirical-Bayes shrinkage LoL draft win-prob model + true snake-draft MCTS + Macro Objective EV."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# Centered around 0.50 with explicit sample sizes for Empirical-Bayes shrinkage

ROLE_ALIASES: Dict[str, str] = {"JNG": "JGL", "BOT": "ADC"}
CHAMP_ALIASES: Dict[str, str] = {"K'Sante": "KSante", "Kai'Sa": "Kaisa"}

def normalize_role(role: str) -> str:
    r = str(role or "").strip().upper()
    return ROLE_ALIASES.get(r, r)

def normalize_champ(name: str) -> str:
    n = str(name or "").strip()
    return CHAMP_ALIASES.get(n, n)

DEFAULT_CHAMP_POOL: Dict[str, Dict[str, object]] = {
    "Azir": {"role": "MID", "base_wr": 0.508, "n_games": 320, "tags": ("poke", "scaling", "engage")},
    "Orianna": {"role": "MID", "base_wr": 0.500, "n_games": 280, "tags": ("scaling", "teamfight", "control")},
    "Ahri": {"role": "MID", "base_wr": 0.494, "n_games": 260, "tags": ("pick", "mobility")},
    "Sylas": {"role": "MID", "base_wr": 0.499, "n_games": 215, "tags": ("skirmish", "dive")},
    "Sejuani": {"role": "JGL", "base_wr": 0.504, "n_games": 300, "tags": ("frontline", "engage", "cc")},
    "Vi": {"role": "JGL", "base_wr": 0.498, "n_games": 290, "tags": ("pick", "dive", "engage")},
    "Viego": {"role": "JGL", "base_wr": 0.495, "n_games": 240, "tags": ("skirmish", "reset")},
    "Wukong": {"role": "JGL", "base_wr": 0.501, "n_games": 225, "tags": ("engage", "teamfight")},
    "Jinx": {"role": "ADC", "base_wr": 0.507, "n_games": 310, "tags": ("scaling", "teamfight")},
    "Kaisa": {"role": "ADC", "base_wr": 0.500, "n_games": 330, "tags": ("dive", "scaling")},
    "Varus": {"role": "ADC", "base_wr": 0.496, "n_games": 270, "tags": ("poke", "control")},
    "Rell": {"role": "SUP", "base_wr": 0.505, "n_games": 305, "tags": ("frontline", "engage", "teamfight")},
    "Nautilus": {"role": "SUP", "base_wr": 0.499, "n_games": 295, "tags": ("pick", "frontline", "engage")},
    "Lulu": {"role": "SUP", "base_wr": 0.497, "n_games": 250, "tags": ("enchanter", "scaling")},
    "KSante": {"role": "TOP", "base_wr": 0.503, "n_games": 340, "tags": ("frontline", "skirmish")},
    "Gnar": {"role": "TOP", "base_wr": 0.499, "n_games": 265, "tags": ("engage", "teamfight")},
    "Rumble": {"role": "TOP", "base_wr": 0.502, "n_games": 285, "tags": ("teamfight", "control", "early")},
}

# All synergy pairs strictly belong to DISTINCT roles (verified in tests)
SYNERGY_LOG_ODDS: Dict[Tuple[str, str], Tuple[float, int]] = {
    ("Azir", "Rell"): (0.14, 180),
    ("Orianna", "Sejuani"): (0.15, 160),
    ("Vi", "Ahri"): (0.18, 140),
    ("Jinx", "Lulu"): (0.16, 210),
    ("Kaisa", "Nautilus"): (0.13, 220),
    ("Rumble", "Rell"): (0.11, 135),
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

# Official LoL tournament snake draft pick sequence: B1, R1, R2, B2, B3, R3, R4, B4, B5, R5
SNAKE_PICK_ORDER: Tuple[str, ...] = ("BLUE", "RED", "RED", "BLUE", "BLUE", "RED", "RED", "BLUE", "BLUE", "RED")


def _check_finite(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    return float(val)


def _logit(p: float) -> float:
    pv = _check_finite(p, "probability")
    p_c = min(max(pv, 1e-4), 1.0 - 1e-4)
    return math.log(p_c / (1.0 - p_c))


def _sigmoid(x: float) -> float:
    x_c = max(min(_check_finite(x, "logit"), 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-x_c))


def _shrink(raw_log_odds: float, n_games: int, prior_strength: float = 100.0) -> float:
    lo = _check_finite(raw_log_odds, "raw_log_odds")
    ps = _check_finite(prior_strength, "prior_strength")
    if ps < 0.0:
        raise ValueError("prior_strength must be >= 0")
    if n_games <= 0:
        return 0.0
    if ps == 0.0:
        return lo
    return lo * (float(n_games) / (float(n_games) + ps))


def _lookup_pair(table: Dict[Tuple[str, str], Tuple[float, int]], a: str, b: str) -> Tuple[float, int]:
    na, nb = normalize_champ(a), normalize_champ(b)
    if (na, nb) in table:
        return table[(na, nb)]
    if (nb, na) in table:
        return table[(nb, na)]
    return (0.0, 0)


def _check_non_bool_int(val: object, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a non-bool number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return int(fv)


def empirical_bayes_win_prob(
    blue_picks: List[str],
    red_picks: List[str],
    champ_pool: Dict[str, Dict[str, object]] = DEFAULT_CHAMP_POOL,
    prior_strength: float = 100.0,
) -> float:
    """Compute calibrated Blue-side win probability using shrunk base + synergy + counter log-odds."""
    ps = _check_finite(prior_strength, "prior_strength")
    if ps < 0.0:
        raise ValueError("prior_strength must be >= 0")
    bp = [normalize_champ(c) for c in blue_picks]
    rp = [normalize_champ(c) for c in red_picks]
    if len(set(bp)) != len(bp) or len(set(rp)) != len(rp):
        raise ValueError("Duplicate champion in team picks")
    if set(bp) & set(rp):
        raise ValueError("Champion cannot be on both teams")

    norm_pool = {normalize_champ(k): v for k, v in champ_pool.items()}
    score = 0.0
    for c in bp:
        meta = norm_pool.get(c, {})
        score += _shrink(_logit(_check_finite(meta.get("base_wr", 0.5), "base_wr")), _check_non_bool_int(meta.get("n_games", 100), "n_games"), ps)
    for c in rp:
        meta = norm_pool.get(c, {})
        score -= _shrink(_logit(_check_finite(meta.get("base_wr", 0.5), "base_wr")), _check_non_bool_int(meta.get("n_games", 100), "n_games"), ps)

    for i in range(len(bp)):
        for j in range(i + 1, len(bp)):
            lo, n = _lookup_pair(SYNERGY_LOG_ODDS, bp[i], bp[j])
            score += _shrink(lo, n, ps)
    for i in range(len(rp)):
        for j in range(i + 1, len(rp)):
            lo, n = _lookup_pair(SYNERGY_LOG_ODDS, rp[i], rp[j])
            score -= _shrink(lo, n, ps)

    for b in bp:
        for r in rp:
            if (b, r) in COUNTER_LOG_ODDS:
                lo, n = COUNTER_LOG_ODDS[(b, r)]
                score += _shrink(lo, n, ps)
            elif (r, b) in COUNTER_LOG_ODDS:
                lo, n = COUNTER_LOG_ODDS[(r, b)]
                score -= _shrink(lo, n, ps)

    return _sigmoid(score)


def _next_side_snake(blue_count: int, red_count: int) -> str:
    if blue_count >= 5 and red_count >= 5:
        return "DONE"
    if blue_count >= 5:
        return "RED"
    if red_count >= 5:
        return "BLUE"
    idx = blue_count + red_count
    if idx < len(SNAKE_PICK_ORDER):
        target = SNAKE_PICK_ORDER[idx]
        if (target == "BLUE" and blue_count < 5) or (target == "RED" and red_count < 5):
            return target
    return "BLUE" if blue_count <= red_count else "RED"


@dataclass(frozen=True)
class DraftState:
    blue_picks: Tuple[str, ...] = ()
    red_picks: Tuple[str, ...] = ()
    bans: Tuple[str, ...] = ()
    side_to_pick: str = "BLUE"

    def available(self, champ_pool: Dict[str, Dict[str, object]] = DEFAULT_CHAMP_POOL) -> List[str]:
        if self.side_to_pick == "DONE":
            return []
        side_picks = self.blue_picks if self.side_to_pick == "BLUE" else self.red_picks
        if len(side_picks) >= 5:
            return []
        norm_pool = {normalize_champ(k): v for k, v in champ_pool.items()}
        used = {normalize_champ(c) for c in (self.blue_picks + self.red_picks + self.bans)}
        used_roles = {normalize_role(str(norm_pool[normalize_champ(c)]["role"])) for c in side_picks if normalize_champ(c) in norm_pool}
        return [
            c for c, meta in champ_pool.items()
            if normalize_champ(c) not in used and normalize_role(str(meta["role"])) not in used_roles
        ]

    def apply(self, champ: str) -> "DraftState":
        nc = normalize_champ(champ)
        if self.side_to_pick == "BLUE":
            nb = self.blue_picks + (nc,)
            nr = self.red_picks
        elif self.side_to_pick == "RED":
            nb = self.blue_picks
            nr = self.red_picks + (nc,)
        else:
            raise ValueError("Draft is already complete")
        return DraftState(nb, nr, self.bans, _next_side_snake(len(nb), len(nr)))


def recommend_pick_mcts(
    state: DraftState,
    iterations: int = 300,
    seed: int = 42,
    champ_pool: Dict[str, Dict[str, object]] = DEFAULT_CHAMP_POOL,
) -> List[Dict[str, object]]:
    """Run deterministic seeded 2-ply UCT snake-draft rollout search over legal role picks."""
    cands = state.available(champ_pool)
    if not cands:
        return []
    eff_iters = max(int(iterations), len(cands))
    rng = random.Random(seed)
    root_visits: Dict[str, int] = {c: 0 for c in cands}
    root_val: Dict[str, float] = {c: 0.0 for c in cands}
    child_stats: Dict[Tuple[str, str], List[float]] = {}
    c_uct = 0.14

    def _side_val(cur_state: DraftState, target_side: str) -> float:
        wp_blue = empirical_bayes_win_prob(list(cur_state.blue_picks), list(cur_state.red_picks), champ_pool)
        return wp_blue if target_side == "BLUE" else (1.0 - wp_blue)

    for t in range(1, eff_iters + 1):
        if t <= len(cands):
            chosen = cands[t - 1]
        else:
            chosen = max(
                cands,
                key=lambda c: (root_val[c] / root_visits[c]) + c_uct * math.sqrt(math.log(t) / root_visits[c]),
            )
        cur = state.apply(chosen)
        opp_pick = None
        if cur.side_to_pick != "DONE":
            ply2 = cur.available(champ_pool)
            if ply2:
                # 2-ply opponent/next-pick UCT selection (minimizes root value if opponent turn)
                is_root_turn = (cur.side_to_pick == state.side_to_pick)
                unvisited = [p for p in ply2 if (chosen, p) not in child_stats]
                if unvisited:
                    opp_pick = rng.choice(unvisited)
                else:
                    parent_n = max(1, root_visits[chosen])
                    opp_pick = max(
                        ply2,
                        key=lambda p: (
                            (child_stats[(chosen, p)][1] / child_stats[(chosen, p)][0])
                            if is_root_turn
                            else (1.0 - child_stats[(chosen, p)][1] / child_stats[(chosen, p)][0])
                        ) + c_uct * math.sqrt(math.log(parent_n) / child_stats[(chosen, p)][0]),
                    )
                cur = cur.apply(opp_pick)
        # Epsilon-greedy completion rollout to full 5v5
        while cur.side_to_pick != "DONE":
            opts = cur.available(champ_pool)
            if not opts:
                break
            if rng.random() < 0.25:
                nxt = rng.choice(opts)
            else:
                sample = opts if len(opts) <= 6 else rng.sample(opts, 6)
                turn_side = cur.side_to_pick
                nxt = max(sample, key=lambda o: _side_val(cur.apply(o), turn_side))
            cur = cur.apply(nxt)
        val = _side_val(cur, state.side_to_pick)
        root_visits[chosen] += 1
        root_val[chosen] += val
        if opp_pick is not None:
            st = child_stats.setdefault((chosen, opp_pick), [0.0, 0.0])
            st[0] += 1.0
            st[1] += val

    ranked = [
        {
            "champion": c,
            "role": champ_pool[c]["role"],
            "expected_win_prob": round(root_val[c] / root_visits[c], 4),
            "visits": root_visits[c],
        }
        for c in cands
        if root_visits[c] > 0
    ]
    ranked.sort(key=lambda x: (int(x["visits"]), float(x["expected_win_prob"])), reverse=True)
    return ranked


def macro_objective_ev(
    current_win_prob: float,
    contest_success_prob: float,
    win_delta_on_secure: float,
    loss_delta_on_wipe: float,
    cross_map_trade_delta: float,
) -> Dict[str, object]:
    """Compare clamped expected win-probability change: Contest Objective vs Cross-Map Trade."""
    wp = min(max(_check_finite(current_win_prob, "current_win_prob"), 0.0), 1.0)
    p_s = min(max(_check_finite(contest_success_prob, "contest_success_prob"), 0.0), 1.0)
    wd = _check_finite(win_delta_on_secure, "win_delta_on_secure")
    ld = _check_finite(loss_delta_on_wipe, "loss_delta_on_wipe")
    td = _check_finite(cross_map_trade_delta, "cross_map_trade_delta")

    eff_wd = min(max(wp + wd, 0.0), 1.0) - wp
    eff_ld = min(max(wp + ld, 0.0), 1.0) - wp
    eff_td = min(max(wp + td, 0.0), 1.0) - wp
    ev_contest = p_s * eff_wd + (1.0 - p_s) * eff_ld
    action = "CONTEST" if ev_contest >= eff_td else "CROSS_MAP_TRADE"
    return {
        "base_win_prob": round(wp, 4),
        "ev_contest_delta": round(ev_contest, 4),
        "ev_trade_delta": round(eff_td, 4),
        "edge_vs_alternative": round(abs(ev_contest - eff_td), 4),
        "recommended_call": action,
    }
