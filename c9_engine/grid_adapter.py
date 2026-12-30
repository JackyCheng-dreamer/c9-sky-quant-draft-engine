"""GRID Esports SeriesState-compatible JSON adapter & Bo3/Bo5 Fearless Draft helper."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

VALID_ROLES = ("TOP", "JNG", "MID", "BOT", "SUP")


def load_grid_series(path: str | Path) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_grid_series(data)


def validate_grid_series(data: Any) -> Dict[str, Any]:
    if not isinstance(data, dict) or not isinstance(data.get("games"), list) or not data["games"]:
        raise ValueError("GRID series JSON must be an object with a non-empty 'games' list")
    for idx, g in enumerate(data["games"]):
        if not isinstance(g, dict):
            raise ValueError(f"Game index {idx} must be an object")
        for sk in ("blueTeam", "redTeam"):
            side = g.get(sk)
            if not isinstance(side, dict) or not side.get("name"):
                raise ValueError(f"Game {idx} missing valid {sk}.name")
            if not isinstance(side.get("picks"), list):
                raise ValueError(f"Game {idx} {sk}.picks must be a list")
            gd = side.get("goldDiff14", 0)
            if not isinstance(gd, (int, float)) or not math.isfinite(float(gd)):
                raise ValueError(f"Game {idx} {sk}.goldDiff14 must be finite")
    return data


def list_teams(series_data: Dict[str, Any]) -> List[str]:
    names: Set[str] = set()
    for g in series_data.get("games", []):
        names.add(str(g["blueTeam"]["name"]))
        names.add(str(g["redTeam"]["name"]))
    return sorted(names)


def extract_fearless_bans(series_games: List[Dict[str, Any]]) -> Tuple[str, ...]:
    """Collect all champions locked out across prior games in a Fearless Draft series."""
    locked: Set[str] = set()
    for game in series_games:
        for side_key in ("blue_picks", "red_picks"):
            picks = game.get(side_key) or []
            if isinstance(picks, (list, tuple)):
                for ch in picks:
                    locked.add(str(ch["champion"] if isinstance(ch, dict) else ch))
        for side_key in ("blueTeam", "redTeam"):
            side = game.get(side_key) or {}
            if isinstance(side, dict):
                for ch in side.get("picks", []):
                    if isinstance(ch, dict) and ch.get("champion"):
                        locked.add(str(ch["champion"]))
                    elif isinstance(ch, str):
                        locked.add(ch)
    return tuple(sorted(locked))
