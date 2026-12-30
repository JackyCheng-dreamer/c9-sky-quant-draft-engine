# Best AI-Powered Workflow Story — JetBrains PyCharm + Coding Agents

## Toolchain Used
- **IDE Configuration:** Pre-configured JetBrains PyCharm project under `.idea/` (`modules.xml`, `c9-sky-quant-draft-engine.iml`, and `.idea/runConfigurations/Run_Tests.xml` pointing to `$PROJECT_DIR$` with module binding).
- **AI-Assisted Engineering Loop:**
  1. **Hypothesis & Math Design:** Formulated Empirical-Bayes shrinkage log-odds (centering base win-rates around `0.50` with explicit sample-size shrinkage `n / (n + prior)`), LoL tournament `1-2-2-2-2-1` snake draft rollouts, and clamped `[0, 1]` objective EV equations.
  2. **Adversarial Dual-Model Audit:** Independent cross-check caught impossible TOP+TOP synergy (`Rumble`+`Gnar`), unbalanced `5v3 -> 5v4` rollouts, `NaN` propagation, and hardcoded JS/Python drift — every finding was fixed and locked down by regression tests.
  3. **JetBrains Verification:** One-click `Unit Tests (Draft MCTS)` run configuration in PyCharm confirms full parity alongside `c9_engine/grid_adapter.py` Fearless Draft series lockouts.
- **Note:** Record a `<3-minute` walkthrough video inside PyCharm running `Run_Tests.xml` + demonstrating the live simulator before final Devpost submission (`Jan 12, 2027`).
