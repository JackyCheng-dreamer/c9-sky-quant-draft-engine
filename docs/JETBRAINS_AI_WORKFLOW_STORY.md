# Best AI-Powered Workflow Story — JetBrains PyCharm + Coding Agents

## Built for Cloud9 × JetBrains: Sky's The Limit (`$1,000` Bonus Category)
1. **IDE-First Configuration (`.idea/`):** Ships two one-click PyCharm run configurations:
   - `Unit Tests (Draft MCTS)` (`Run_Tests.xml`) — runs all 14 deterministic unit tests (verified 14/14 via Run_Tests.xml & discovery).
   - `Generate Scouting Report (T1)` (`Generate_Scouting_Report.xml` (MODULE_MODE=true `c9_engine.scouting_report`)) — parses `data/grid_pro_series_sample.json` and emits an executive Markdown coaching dossier.
2. **Data-Driven Scouting Loop:** Designed `c9_engine/grid_adapter.py` + `c9_engine/scouting_report.py` to ingest official GRID Esports `SeriesState` match JSON exports, computing Empirical-Bayes shrunk champion win-rates, respect-ban threat scores, 2v2 Jungle-Mid / Bot-Sup synergy pairs, and Bo5 Fearless Draft pool-pinch risk alerts.
3. **Adversarial Dual-Model Audit Loop:** Used parallel independent verification to eliminate TOP+TOP duplicate role artifacts, fix non-snake draft parity (`1-2-2-2-2-1`), enforce finite `[0, 1]` clamped EV math, and synchronize browser UI parity with Python (`zero .innerHTML XSS`).
4. **Live War Room:** Open https://jackycheng-dreamer.github.io/c9-sky-quant-draft-engine/ to explore Automated Scouting, Bo5 Fearless Drafting, and Macro Objective Shotcalling side by side — upload any GRID JSON dump directly in the browser!
