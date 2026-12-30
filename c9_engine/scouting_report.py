"""Automated Opponent Scouting Report Generator for Cloud9 × JetBrains Category 2."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

if __package__:
    from .grid_adapter import VALID_ROLES, load_grid_series, validate_grid_series
else:
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from c9_engine.grid_adapter import VALID_ROLES, load_grid_series, validate_grid_series

ROLE_HINTS = {
    "Rumble":"TOP","K'Sante":"TOP","Gnar":"TOP","Jax":"TOP","Renekton":"TOP","Aatrox":"TOP","Ambessa":"TOP",
    "Vi":"JNG","Lee Sin":"JNG","Sejuani":"JNG","Xin Zhao":"JNG","Nidalee":"JNG","Viego":"JNG","Wukong":"JNG",
    "Azir":"MID","Orianna":"MID","Ahri":"MID","Syndra":"MID","Sylas":"MID","Corki":"MID","Smolder":"MID","Taliyah":"MID",
    "Varus":"BOT","Kai'Sa":"BOT","Ezreal":"BOT","Xayah":"BOT","Caitlyn":"BOT","Jhin":"BOT",
    "Rell":"SUP","Nautilus":"SUP","Rakan":"SUP","Alistar":"SUP","Renata Glasc":"SUP","Bard":"SUP","Leona":"SUP","Poppy":"SUP",
}


def _shrunk_wr(wins: int, games: int, prior_games: float = 4.0, prior_wr: float = 0.50) -> float:
    return round((wins + prior_games * prior_wr) / (games + prior_games), 4)


def simulate_fearless_pool_pinch(
    role_pools: Dict[str, List[Dict[str, Any]]],
    games_in_series: int = 5,
    bans_per_role_per_game: int = 1,
) -> Dict[str, Any]:
    """Estimate which role runs out of comfort picks fastest in a Bo5 Fearless Draft."""
    pinch: Dict[str, Any] = {}
    worst_role = None
    worst_remaining = 999
    for role in VALID_ROLES:
        unique_comfort = len(role_pools.get(role, []))
        # Single-team comfort picks needed to play all games_in_series games under target bans
        needed = max(1, games_in_series) + max(0, bans_per_role_per_game)
        raw_margin = unique_comfort - needed
        rem = max(0, raw_margin)
        deficit = max(0, -raw_margin)
        pinch[role] = {
            "observed_comfort_picks": unique_comfort,
            "comfort_needed_for_game5": needed,
            "comfort_picks_remaining_game5": rem,
            "deficit_by_game5": deficit,
            "pinch_risk": "HIGH" if deficit >= 1 else ("MEDIUM" if rem <= 1 else "LOW"),
        }
        if raw_margin < worst_remaining:
            worst_remaining = raw_margin
            worst_role = role
    return {"series_format": f"Bo{games_in_series} Fearless", "most_vulnerable_role": worst_role, "by_role": pinch}


def generate_scouting_report(series_data: Dict[str, Any], target_team: str) -> Dict[str, Any]:
    """Generate structured opponent scouting report & ban priorities from GRID-format logs."""
    data = validate_grid_series(series_data)
    games_played = 0
    wins = 0
    blue_games = blue_wins = 0
    red_games = red_wins = 0
    fb_count = 0
    gd14_sum = 0.0
    drag_sum = 0.0
    baron_sum = 0.0
    dur_sum = 0.0

    champ_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"games": 0, "wins": 0, "roles": Counter()})
    role_champs: Dict[str, Dict[str, Dict[str, int]]] = {r: defaultdict(lambda: {"games": 0, "wins": 0}) for r in VALID_ROLES}
    role_players: Dict[str, Counter] = {r: Counter() for r in VALID_ROLES}
    banned_against: Counter = Counter()
    own_bans: Counter = Counter()
    duo_jm: Counter = Counter()
    duo_jm_w: Counter = Counter()
    duo_bs: Counter = Counter()
    duo_bs_w: Counter = Counter()

    for g in data["games"]:
        b_name = g["blueTeam"]["name"]
        r_name = g["redTeam"]["name"]
        if target_team not in (b_name, r_name):
            continue
        is_blue = target_team == b_name
        side = g["blueTeam"] if is_blue else g["redTeam"]
        opp = g["redTeam"] if is_blue else g["blueTeam"]
        won = g.get("winner") == target_team

        games_played += 1
        wins += int(won)
        if is_blue:
            blue_games += 1
            blue_wins += int(won)
        else:
            red_games += 1
            red_wins += int(won)
        if g.get("firstBloodTeam") == target_team:
            fb_count += 1
        gd14_sum += float(side.get("goldDiff14", 0.0))
        drag_sum += float(side.get("dragons", 0.0))
        baron_sum += float(side.get("barons", 0.0))
        dur_sum += float(g.get("durationSec", 1800.0))

        for bn in (opp.get("bans") or []):
            banned_against[str(bn)] += 1
        for bn in (side.get("bans") or []):
            own_bans[str(bn)] += 1

        role_alias = {"JGL": "JNG", "ADC": "BOT"}
        by_role: Dict[str, str] = {}
        for pk in (side.get("picks") or []):
            if isinstance(pk, str):
                role = ""
                champ = pk.strip()
                player = ""
            elif isinstance(pk, dict):
                raw_role = str(pk.get("role", "")).strip().upper()
                role = role_alias.get(raw_role, raw_role)
                champ = str(pk.get("champion", "")).strip()
                player = str(pk.get("player", "")).strip()
            else:
                continue
            if not champ:
                continue
            champ_stats[champ]["games"] += 1
            champ_stats[champ]["wins"] += int(won)
            if role in VALID_ROLES:
                champ_stats[champ]["roles"][role] += 1
                role_champs[role][champ]["games"] += 1
                role_champs[role][champ]["wins"] += int(won)
                if player:
                    role_players[role][player] += 1
                by_role[role] = champ

        if "JNG" in by_role and "MID" in by_role:
            pair = f"{by_role['JNG']} + {by_role['MID']}"
            duo_jm[pair] += 1
            duo_jm_w[pair] += int(won)
        if "BOT" in by_role and "SUP" in by_role:
            pair = f"{by_role['BOT']} + {by_role['SUP']}"
            duo_bs[pair] += 1
            duo_bs_w[pair] += int(won)

    if games_played == 0:
        raise ValueError(f"No matches found for team {target_team!r}")

    # Priority Target Bans: rate-normalized across series length so rankings generalize to any N games
    scale = 12.0 / max(1, games_played)
    target_bans: List[Dict[str, Any]] = []
    for ch in sorted(set(champ_stats.keys()) | set(banned_against.keys())):
        st = champ_stats.get(ch, {"games": 0, "wins": 0, "roles": Counter()})
        eb_wr = _shrunk_wr(st["wins"], st["games"])
        respect = banned_against[ch]
        wr_bonus = max(0.0, (eb_wr - 0.48) * 100.0) if (st["games"] > 0 or respect > 0) else 0.0
        threat_score = round(wr_bonus + (st["games"] * scale) * 4.5 + (respect * scale) * 6.0, 2)
        top_role = st["roles"].most_common(1)[0][0] if st["roles"] else ROLE_HINTS.get(ch, "FLEX")
        target_bans.append({
            "champion": ch,
            "primary_role": top_role,
            "games": st["games"],
            "wins": st["wins"],
            "raw_wr": round(st["wins"] / st["games"], 4) if st["games"] else 0.0,
            "eb_shrunk_wr": eb_wr,
            "times_banned_against": respect,
            "threat_score": threat_score,
        })
    target_bans.sort(key=lambda x: (x["threat_score"], x["eb_shrunk_wr"], x["games"]), reverse=True)

    role_pools: Dict[str, List[Dict[str, Any]]] = {}
    roster_summary: Dict[str, str] = {}
    for role in VALID_ROLES:
        roster_summary[role] = role_players[role].most_common(1)[0][0] if role_players[role] else "Unknown"
        entries = []
        for ch, st in role_champs[role].items():
            entries.append({
                "champion": ch,
                "games": st["games"],
                "wins": st["wins"],
                "eb_shrunk_wr": _shrunk_wr(st["wins"], st["games"]),
            })
        entries.sort(key=lambda x: (x["games"], x["eb_shrunk_wr"]), reverse=True)
        role_pools[role] = entries

    def _top_pairs(cnt: Counter, wcnt: Counter) -> List[Dict[str, Any]]:
        out = []
        for pair, gm in cnt.most_common(4):
            out.append({"pair": pair, "games": gm, "wins": wcnt[pair], "eb_shrunk_wr": _shrunk_wr(wcnt[pair], gm)})
        return out

    return {
        "team": target_team,
        "data_note": data.get("sourceNote", "GRID SeriesState-compatible dataset"),
        "matches_analyzed": games_played,
        "overall_win_rate": round(wins / games_played, 4),
        "eb_shrunk_win_rate": _shrunk_wr(wins, games_played),
        "side_splits": {
            "blue": {"games": blue_games, "win_rate": round(blue_wins / blue_games, 4) if blue_games else 0.0},
            "red": {"games": red_games, "win_rate": round(red_wins / red_games, 4) if red_games else 0.0},
        },
        "macro_tendencies": {
            "first_blood_rate": round(fb_count / games_played, 4),
            "avg_gold_diff_14": round(gd14_sum / games_played, 1),
            "avg_dragons": round(drag_sum / games_played, 2),
            "avg_barons": round(baron_sum / games_played, 2),
            "avg_duration_min": round((dur_sum / games_played) / 60.0, 2),
        },
        "roster": roster_summary,
        "priority_target_bans": target_bans[:6],
        "opponent_common_bans": [{"champion": k, "count": v} for k, v in own_bans.most_common(5)],
        "synergy_pairs": {
            "jungle_mid": _top_pairs(duo_jm, duo_jm_w),
            "bot_sup": _top_pairs(duo_bs, duo_bs_w),
        },
        "role_pools": role_pools,
        "fearless_pool_pinch": simulate_fearless_pool_pinch(role_pools, games_in_series=5),
    }


def render_markdown_dossier(report: Dict[str, Any]) -> str:
    lines = [
        f"# Automated Coaching Scouting Dossier: {report['team']}",
        f"> Matches Analyzed: **{report['matches_analyzed']}** | Raw WR: **{report['overall_win_rate']*100:.1f}%** | EB-Shrunk WR: **{report['eb_shrunk_win_rate']*100:.1f}%**",
        f"> _{report['data_note']}_",
        "",
        "## 1. Side Splits & Macro Tendencies",
        f"- **Blue Side:** {report['side_splits']['blue']['games']}G ({report['side_splits']['blue']['win_rate']*100:.1f}% WR)",
        f"- **Red Side:** {report['side_splits']['red']['games']}G ({report['side_splits']['red']['win_rate']*100:.1f}% WR)",
        f"- **First Blood Rate:** {report['macro_tendencies']['first_blood_rate']*100:.1f}% | **Avg GD@14:** {report['macro_tendencies']['avg_gold_diff_14']:+.0f}g",
        f"- **Avg Dragons / Barons:** {report['macro_tendencies']['avg_dragons']} / {report['macro_tendencies']['avg_barons']} | **Avg Duration:** {report['macro_tendencies']['avg_duration_min']} min",
        "",
        "## 2. Priority Target Bans (Phase 1)",
        "| Rank | Champion | Role | Games | EB-WR | Banned Against | Threat Score |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for i, b in enumerate(report["priority_target_bans"], start=1):
        lines.append(f"| {i} | **{b['champion']}** | `{b['primary_role']}` | {b['games']} | {b['eb_shrunk_wr']*100:.1f}% | {b['times_banned_against']} | `{b['threat_score']}` |")
    lines.extend(["", "## 3. Bo5 Fearless Draft Pool-Pinch Alert", f"- **Most Vulnerable Role by Game 5:** **`{report['fearless_pool_pinch']['most_vulnerable_role']}`**", ""])
    for role, st in report["fearless_pool_pinch"]["by_role"].items():
        if st["deficit_by_game5"] > 0:
            lines.append(f"- `{role}` ({report['roster'][role]}): {st['observed_comfort_picks']} comfort picks → **0 left by G5 (deficit {st['deficit_by_game5']})** (`{st['pinch_risk']}`)")
        else:
            lines.append(f"- `{role}` ({report['roster'][role]}): {st['observed_comfort_picks']} comfort picks → **{st['comfort_picks_remaining_game5']} left by G5** (`{st['pinch_risk']}`)")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate GRID-schema LoL Opponent Scouting Report")
    ap.add_argument("--input", default="data/grid_pro_series_sample.json")
    ap.add_argument("--team", default="T1")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()
    import sys
    try:
        data = load_grid_series(args.input)
        rep = generate_scouting_report(data, args.team)
        md = render_markdown_dossier(rep)
        if args.out_md:
            Path(args.out_md).write_text(md, encoding="utf-8")
        print(md)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
