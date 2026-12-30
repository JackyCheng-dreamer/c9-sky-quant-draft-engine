from __future__ import annotations
import unittest
from c9_engine.draft_mcts import (
    DEFAULT_CHAMP_POOL, SYNERGY_LOG_ODDS, DraftState,
    empirical_bayes_win_prob, macro_objective_ev, recommend_pick_mcts,
)
from c9_engine.grid_adapter import extract_fearless_bans


class TestDraftMCTS(unittest.TestCase):
    def test_synergy_pairs_distinct_roles(self) -> None:
        for a, b in SYNERGY_LOG_ODDS:
            self.assertNotEqual(DEFAULT_CHAMP_POOL[a]["role"], DEFAULT_CHAMP_POOL[b]["role"], f"Same-role synergy: {a},{b}")

    def test_win_prob_bounds_symmetry_and_invalid_inputs(self) -> None:
        wp_b = empirical_bayes_win_prob(["Azir", "Rell"], ["Orianna", "Nautilus"])
        wp_r = empirical_bayes_win_prob(["Orianna", "Nautilus"], ["Azir", "Rell"])
        self.assertAlmostEqual(wp_b + wp_r, 1.0, places=6)
        with self.assertRaises(ValueError):
            empirical_bayes_win_prob(["Azir"], ["Azir"])
        with self.assertRaises(ValueError):
            empirical_bayes_win_prob(["Azir"], ["Orianna"], prior_strength=-10.0)

    def test_unbalanced_snake_draft_finishes_5v5(self) -> None:
        st = DraftState(
            blue_picks=("Azir", "Sejuani", "Jinx", "Rell", "Gnar"),
            red_picks=("Orianna", "Vi", "Varus"),
            side_to_pick="RED",
        )
        nxt = st.apply("Nautilus")
        self.assertEqual(nxt.side_to_pick, "RED")  # must stay RED, not flip to full BLUE!
        self.assertEqual(len(nxt.red_picks), 4)
        rec = recommend_pick_mcts(st, iterations=40, seed=5)
        self.assertTrue(len(rec) > 0)
        self.assertTrue(all(x["visits"] > 0 for x in rec))

    def test_mcts_handles_small_iterations_and_determinism(self) -> None:
        st = DraftState(blue_picks=("Azir",), red_picks=("Orianna",), side_to_pick="BLUE")
        r_small = recommend_pick_mcts(st, iterations=2, seed=7)
        self.assertTrue(all(x["expected_win_prob"] > 0.0 for x in r_small))
        self.assertEqual(recommend_pick_mcts(st, iterations=90, seed=7), recommend_pick_mcts(st, iterations=90, seed=7))

    def test_mcts_respects_role_uniqueness_and_bans(self) -> None:
        st = DraftState(blue_picks=("Azir",), bans=("Rell", "Sejuani"), side_to_pick="BLUE")
        rec = recommend_pick_mcts(st, iterations=60, seed=11)
        self.assertNotIn("Rell", {x["champion"] for x in rec})
        self.assertNotIn("MID", {x["role"] for x in rec})

    def test_macro_ev_clamps_post_probabilities_and_rejects_nan(self) -> None:
        out = macro_objective_ev(0.95, 0.50, 0.20, -0.10, 0.01)
        # eff_wd = 0.05 (clamped to 1.0), eff_ld = -0.10 => EV = -0.025 < 0.01
        self.assertAlmostEqual(float(out["ev_contest_delta"]), -0.025, places=4)
        self.assertEqual(out["recommended_call"], "CROSS_MAP_TRADE")
        with self.assertRaises(ValueError):
            macro_objective_ev(float("nan"), 0.5, 0.1, -0.1, 0.0)
        with self.assertRaises(ValueError):
            macro_objective_ev(0.5, 0.5, float("inf"), -0.1, 0.0)

    def test_fearless_draft_grid_adapter(self) -> None:
        locked = extract_fearless_bans([{"blue_picks": ["Azir", "Rell"], "red_picks": ["Orianna"]}])
        self.assertEqual(locked, ("Azir", "Orianna", "Rell"))


if __name__ == "__main__":
    unittest.main()
