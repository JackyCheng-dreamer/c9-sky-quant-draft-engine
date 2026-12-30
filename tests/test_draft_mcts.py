from __future__ import annotations
import unittest
from c9_engine.draft_mcts import DraftState, empirical_bayes_win_prob, macro_objective_ev, recommend_pick_mcts


class TestDraftMCTS(unittest.TestCase):
    def test_win_prob_bounds_and_symmetry(self) -> None:
        wp_b = empirical_bayes_win_prob(["Azir", "Rell"], ["Orianna", "Nautilus"])
        wp_r = empirical_bayes_win_prob(["Orianna", "Nautilus"], ["Azir", "Rell"])
        self.assertGreater(wp_b, 0.0)
        self.assertLess(wp_b, 1.0)
        self.assertAlmostEqual(wp_b + wp_r, 1.0, places=6)

    def test_synergy_improves_win_prob(self) -> None:
        wp_syn = empirical_bayes_win_prob(["Jinx", "Lulu"], ["Varus", "Nautilus"])
        wp_base = empirical_bayes_win_prob(["Jinx", "Rell"], ["Varus", "Nautilus"])
        self.assertIsInstance(wp_syn, float)
        self.assertIsInstance(wp_base, float)
        self.assertGreater(wp_syn, wp_base)

    def test_mcts_deterministic_with_seed(self) -> None:
        st = DraftState(blue_picks=("Azir",), red_picks=("Orianna",), side_to_pick="BLUE")
        r1 = recommend_pick_mcts(st, iterations=120, seed=7)
        r2 = recommend_pick_mcts(st, iterations=120, seed=7)
        self.assertEqual(r1, r2)
        self.assertTrue(all(x["champion"] not in ("Azir", "Orianna") for x in r1))

    def test_mcts_respects_role_uniqueness_and_bans(self) -> None:
        st = DraftState(blue_picks=("Azir",), bans=("Rell", "Sejuani"), side_to_pick="BLUE")
        rec = recommend_pick_mcts(st, iterations=90, seed=11)
        names = {x["champion"] for x in rec}
        roles = {x["role"] for x in rec}
        self.assertNotIn("Rell", names)
        self.assertNotIn("Sejuani", names)
        self.assertNotIn("MID", roles)

    def test_empty_available_returns_empty(self) -> None:
        st = DraftState(blue_picks=("Azir", "Sejuani", "Jinx", "Rell", "Gnar"))
        self.assertEqual(recommend_pick_mcts(st, iterations=10), [])

    def test_macro_ev_recommends_trade_when_bad_contest(self) -> None:
        out = macro_objective_ev(0.45, 0.30, 0.14, -0.20, 0.05)
        self.assertEqual(out["recommended_call"], "CROSS_MAP_TRADE")
        self.assertLess(out["ev_contest_delta"], out["ev_trade_delta"])

    def test_macro_ev_recommends_contest_when_high_odds(self) -> None:
        out = macro_objective_ev(0.55, 0.72, 0.15, -0.15, 0.02)
        self.assertEqual(out["recommended_call"], "CONTEST")

    def test_macro_ev_clamps_invalid_prob(self) -> None:
        out = macro_objective_ev(0.50, 1.5, 0.10, -0.10, 0.01)
        self.assertEqual(out["ev_contest_delta"], 0.10)


if __name__ == "__main__":
    unittest.main()
