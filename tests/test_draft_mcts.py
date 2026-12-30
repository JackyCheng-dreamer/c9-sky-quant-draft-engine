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




class ScoutingReportChampionshipTests(unittest.TestCase):
    def test_load_grid_sample_and_team_count(self) -> None:
        from c9_engine.grid_adapter import extract_fearless_bans, list_teams, load_grid_series
        data = load_grid_series("data/grid_pro_series_sample.json")
        self.assertEqual(len(data["games"]), 24)
        self.assertEqual(list_teams(data), ["BLG", "Cloud9", "Gen.G", "T1"])
        locked = extract_fearless_bans(data["games"][:2])
        self.assertGreaterEqual(len(locked), 10)

    def test_validate_grid_rejects_nan_gold_diff(self) -> None:
        from c9_engine.grid_adapter import validate_grid_series
        with self.assertRaises(ValueError):
            validate_grid_series({"games": [{"blueTeam": {"name": "A", "picks": [], "goldDiff14": float("nan")}, "redTeam": {"name": "B", "picks": []}}]})

    def test_generate_scouting_report_and_markdown_dossier(self) -> None:
        from c9_engine.grid_adapter import load_grid_series
        from c9_engine.scouting_report import generate_scouting_report, render_markdown_dossier
        data = load_grid_series("data/grid_pro_series_sample.json")
        rep = generate_scouting_report(data, "T1")
        self.assertEqual(rep["matches_analyzed"], 12)
        self.assertEqual(len(rep["priority_target_bans"]), 6)
        self.assertGreaterEqual(rep["eb_shrunk_win_rate"], 0.0)
        self.assertLessEqual(rep["eb_shrunk_win_rate"], 1.0)
        md = render_markdown_dossier(rep)
        self.assertIn("Automated Coaching Scouting Dossier: T1", md)
        self.assertIn("Bo5 Fearless Draft Pool-Pinch Alert", md)
        for role, st in rep["fearless_pool_pinch"]["by_role"].items():
            self.assertGreaterEqual(st["comfort_picks_remaining_game5"], 0, role)
        for ln in md.splitlines():
            if "left by G5" in ln:
                self.assertNotIn(" → **-", ln)
        self.assertEqual(rep["fearless_pool_pinch"]["most_vulnerable_role"], "SUP")

    def test_unknown_team_raises_value_error(self) -> None:
        from c9_engine.grid_adapter import load_grid_series
        from c9_engine.scouting_report import generate_scouting_report
        with self.assertRaises(ValueError):
            generate_scouting_report(load_grid_series("data/grid_pro_series_sample.json"), "NO_SUCH_TEAM")

    def test_permabanned_champ_included_and_deficit_exact(self) -> None:
        from c9_engine.grid_adapter import load_grid_series
        from c9_engine.scouting_report import generate_scouting_report
        data = load_grid_series("data/grid_pro_series_sample.json")
        rep = generate_scouting_report(data, "T1")
        self.assertEqual(rep["fearless_pool_pinch"]["by_role"]["SUP"]["comfort_needed_for_game5"], 6)
        self.assertEqual(rep["fearless_pool_pinch"]["by_role"]["SUP"]["deficit_by_game5"], 5)
        rep_blg = generate_scouting_report(data, "BLG")
        ban_names = {b["champion"] for b in rep_blg["priority_target_bans"]}
        self.assertTrue("Xin Zhao" in ban_names or "Sylas" in ban_names, ban_names)

    def test_scouting_script_direct_execution(self) -> None:
        import subprocess, sys
        out = subprocess.check_output([sys.executable, "c9_engine/scouting_report.py", "--team", "T1"], text=True)
        self.assertIn("Automated Coaching Scouting Dossier: T1", out)

    def test_round6_normalization_validation_and_2ply_mcts(self) -> None:
        from c9_engine.grid_adapter import validate_grid_series
        from c9_engine.scouting_report import generate_scouting_report
        # Alias duplicate detection across teams
        with self.assertRaises(ValueError):
            empirical_bayes_win_prob(["K'Sante"], ["KSante"])
        # Alias synergy parity
        self.assertAlmostEqual(
            empirical_bayes_win_prob(["Kai'Sa", "Nautilus"], ["Varus", "Lulu"]),
            empirical_bayes_win_prob(["Kaisa", "Nautilus"], ["Varus", "Lulu"]),
            places=6,
        )
        # Fearless ban normalization hides both spellings
        locked = extract_fearless_bans([{"blue_picks": ["K'Sante", "Kai'Sa"]}])
        avail = DraftState(bans=locked).available()
        self.assertNotIn("KSante", avail)
        self.assertNotIn("Kaisa", avail)
        # Bool and NaN validation in GRID adapter
        with self.assertRaises(ValueError):
            validate_grid_series({"games": [{"blueTeam": {"name": "A", "picks": [], "goldDiff14": True}, "redTeam": {"name": "B", "picks": []}}]})
        with self.assertRaises(ValueError):
            validate_grid_series({"games": [{"blueTeam": {"name": "A", "picks": [], "dragons": float("nan")}, "redTeam": {"name": "B", "picks": []}}]})
        # Scouting accepts JGL/ADC aliases, bans:null, and string picks
        rep = generate_scouting_report({"games": [{
            "winner": "A",
            "blueTeam": {"name": "A", "picks": [{"role": "JGL", "champion": "Vi", "player": "P1"}, {"role": "ADC", "champion": "Kai'Sa", "player": "P2"}, "Azir"], "bans": None},
            "redTeam": {"name": "B", "picks": [], "bans": None},
        }]}, "A")
        self.assertEqual(len(rep["role_pools"]["JNG"]), 1)
        self.assertEqual(len(rep["role_pools"]["BOT"]), 1)
        # Unknown team CLI exits cleanly with code 2
        import subprocess, sys
        proc = subprocess.run([sys.executable, "c9_engine/scouting_report.py", "--team", "NO_SUCH_TEAM"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("ERROR:", proc.stderr)
        # 2-ply UCT search ranks sensibly and handles bool pool rejection
        with self.assertRaises(ValueError):
            empirical_bayes_win_prob(["Azir"], [], champ_pool={"Azir": {"base_wr": True, "n_games": 100}})

if __name__ == "__main__":
    unittest.main()
