# C9 Sky Quant Draft Engine & Automated Scouting War Room (`Cloud9 × JetBrains`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Live War Room](https://img.shields.io/badge/Live_War_Room-GitHub_Pages-38bdf8.svg)](https://jackycheng-dreamer.github.io/c9-sky-quant-draft-engine/)

Built for **Cloud9 × JetBrains: Sky's The Limit Hackathon** (`$25,000 USD` pool — **Category 2: League of Legends Automated Scouting Report & Draft Management** + **Bonus: Best AI-Powered Workflow Story**).

## Live 3-Tab Coaching War Room (Zero Install)
Open **https://jackycheng-dreamer.github.io/c9-sky-quant-draft-engine/**:
1. **Automated GRID Opponent Scouting Report:** Select `T1`, `Gen.G`, `BLG`, or `Cloud9` — or upload your own GRID `SeriesState` JSON file — to generate priority target bans, player comfort pools, 2v2 synergy pairs, Bo5 Fearless pool-pinch alerts, and a **1-click downloadable Markdown Coaching Dossier**.
2. **Interactive Bo5 Fearless + `1-2-2-2-2-1` Draft Board:** Advance Games `1 → 5` (locking prior-game picks automatically!), draft/ban live, and inspect fast browser log-odds recommendations (full MCTS & counter lookahead lives in Python `c9_engine/draft_mcts.py`).
3. **Macro Objective Shotcaller:** Baron / Dragon Soul contest vs cross-map trade EV + break-even smite probability calculator.

## Quick Start (PyCharm `.idea/` Included!)
```bash
python3 -m unittest discover -s tests -v
python3 -m c9_engine.scouting_report --input data/grid_pro_series_sample.json --team T1
```
> **Data Notice:** Bundled `data/grid_pro_series_sample.json` is a 24-game pro-archetype fixture formatted to the GRID `SeriesState` schema. Drop any official GRID JSON match export into the War Room uploader or `--input` flag.

## License
Apache License 2.0 — see [LICENSE](LICENSE).
