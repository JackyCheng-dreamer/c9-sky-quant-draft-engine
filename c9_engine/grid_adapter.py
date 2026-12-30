"""Clean GRID esports JSON schema adapter & Fearless Draft (Bo3/Bo5) helper."""
from __future__ import annotations

from typing import Dict, List, Set, Tuple


def extract_fearless_bans(series_games: List[Dict[str, object]]) -> Tuple[str, ...]:
    """Collect champions locked out across prior games in a Fearless Draft series."""
    locked: Set[str] = set()
    for game in series_games:
        for side_key in ("blue_picks", "red_picks"):
            picks = game.get(side_key) or []
            if isinstance(picks, (list, tuple)):
                for ch in picks:
                    locked.add(str(ch))
    return tuple(sorted(locked))
