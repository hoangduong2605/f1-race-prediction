# F1 Race Prediction

Predicts the finishing order, win/podium/top-10/DNF probabilities and driver form for
an upcoming Formula 1 race. Predictions are made at three moments of the race weekend
and use only the data that was known at that moment.

**Live app:** _link added after deployment to Streamlit Community Cloud_ ·
**Prediction log:** [`predictions/`](predictions/) · **First public prediction:** 2027 Bahrain Grand Prix (12–14 March 2027)

![Walk-forward test: model against simple baselines](docs/img/backtest_spearman.png)

## What it predicts

| Output | Content |
|---|---|
| Finishing order | Expected position and the usual range (10th–90th percentile), for example "P2, usually P1–P5" |
| Probabilities | Win, podium, top 10, retirement (DNF) |
| Driver form | Index 0–100 and its trend over the last three races |
| Race context | Safety-car probability, expected pit stops, overtaking difficulty, rain |
| Teammate duel | Probability of finishing ahead of the teammate |
| Explanation | In plain words: what moves each driver up or down, in finishing places (SHAP of both rankers, blended like the score) |

Three checkpoints per weekend, each with its own model:

| Checkpoint | Data cut-off | Adds |
|---|---|---|
| Before the weekend | 1 h before first practice | history, driver form, car and engine ratings, track profile, weather forecast, FIA upgrade documents |
| After practice | 30 min after practice | long-run and one-lap pace (sprint weekends: FP1) |
| After qualifying | 1 h before the race | qualifying, sprint, starting grid |

Live, the after-qualifying prediction is published as soon as qualifying results are in
(Saturday evening), with the qualifying order standing in for the grid until the official
grid with penalties is out. A prediction made before the race is never overwritten
after the start.

## Results

Walk-forward backtest: every race of 2025 and 2026 (47 races) was predicted by models
trained only on earlier races. Hyperparameters were tuned on 2023–2024 only.

| Checkpoint | Method | Spearman | NDCG@10 | Winner | Podium hits /3 | Top-10 hits /10 | Mean position error |
|---|---|---|---|---|---|---|---|
| Before the weekend | **Model** | **0.604** | **0.853** | **28%** | **1.77** | **7.38** | **3.94** |
|  | Elo rating | 0.576 | 0.843 | 21% | 1.49 | 7.32 | 4.10 |
| After practice | **Model** | **0.630** | **0.864** | **32%** | **1.77** | **7.53** | **3.70** |
|  | Elo rating | 0.576 | 0.843 | 21% | 1.49 | 7.32 | 4.10 |
| After qualifying | **Model** | **0.688** | **0.890** | 57% | **2.09** | **7.77** | **3.30** |
|  | Starting grid | 0.651 | 0.887 | **66%** | 2.02 | 7.68 | 3.44 |
|  | Qualifying order | 0.676 | **0.890** | 64% | 1.98 | 7.72 | 3.33 |

Every driver on the entry list counts, including those who did not start: who will not
start is only known on race day, so a fair test cannot leave them out.

The model beats each baseline in about two races out of three (paired t = 2.2, 4.4
and 2.4 for the three checkpoints). Probabilities from the Monte Carlo simulation have a
log loss of 0.085 for the winner after qualifying, against 0.192 for a uniform guess.

Known weaknesses:
- After qualifying, the favourite's win probability is still a little low: predicted 48 % on average, observed 57 %.
- In the first races under new rules, the qualifying order is a better guide (2022 and 2026). 2027 keeps the 2026 rules.
- "Pole sitter wins" picks the winner more often in 2025–2026 (66 % against 57 %). In 2023–2024 the order was reversed; neither difference is significant (McNemar p = 0.22).

Details, tables and the calibration plot: [`reports/phase3/tables.md`](reports/phase3/tables.md).

## No look-ahead: how leakage is prevented and tested

Every stored record carries `available_utc`, the first moment it was known:
- a session's data, when the session is finalised;
- the starting grid, 75 min before the race;
- the entry list, two days before practice;
- an FIA document, when it was published;
- a weather forecast, when it was issued.

Features for a checkpoint are built from `Store.asof(cutoff)` and nothing else.

Weather uses archived forecasts as they were issued (Open-Meteo previous model runs),
not the weather that actually happened. Before 2024, no forecast archive exists. For
those seasons the reanalysis value is used, plus a forecast error resampled from
2024–2026.

Five checks, the first four automated in `tests/`:
1. **Truncation.** Features rebuilt from a store with every later session deleted are identical.
2. **Perturbation.** Shuffling or noising all future data changes no feature.
3. **Retraining.** Permuting the results of the predicted race and every later race changes no prediction.
4. **Positive control.** Permuting earlier results does change predictions, so the tests are able to fail.
5. **Plausibility.** Before-weekend accuracy stays clearly below after-qualifying accuracy (ratio 0.88), and the SHAP drivers of each checkpoint make sense.

## How it works

```mermaid
flowchart LR
  subgraph sources [Sources]
    A[FastF1<br/>laps, telemetry, weather] --- B[Jolpica-F1<br/>results, calendar]
    C[Open-Meteo<br/>forecasts] --- D[FIA documents<br/>car upgrades]
  end
  sources --> E[Raw cache<br/>local only]
  E --> F[Session summaries<br/>stamped available_utc]
  F --> G[Features per checkpoint<br/>Store.asof cutoff]
  G --> H[LightGBM LambdaRank<br/>+ XGBoost ranker]
  G --> I[DNF model<br/>logistic]
  H & I --> J[Monte Carlo<br/>10,000 races]
  J --> K[predictions/*.csv]
  K --> L[Streamlit app]
```

- **Features** (`src/f1pred/features.py`):
  - driver form: exponentially weighted, half-life 6 races, earlier seasons weighted 30 %;
  - Elo ratings for driver and car;
  - team pace in qualifying and race trim, corrected for fuel and traffic;
  - speed in slow, medium and fast corners from telemetry, and the match to this track;
  - practice long runs, reliability and lap-1 gains;
  - power-unit family, forecast weather and FIA upgrade submissions.
- **Ranking** (`src/f1pred/models/rankers.py`): LambdaRank and XGBoost `rank:ndcg`. Each model's scores are z-scored within the race, then averaged. Recent seasons, and seasons under the current rules, weigh more.
- **Simulation** (`src/f1pred/models/simulate.py`): score plus noise, with more noise when there is a safety car. After qualifying, stronger cars get slightly less noise. Retirements are drawn from the DNF model. The noise parameters are fitted by maximum likelihood on 2023–2024.

## Repository layout

```
app/                Streamlit app (reads predictions/ only)
src/f1pred/         package: timeline, summaries, features, ratings, weather, FIA scraper,
                    models/ (rankers, DNF, simulation, walk-forward, backtest), predict
scripts/            download, build, backtest, predict, update
predictions/        published predictions, prediction log, scores, backtest metrics
notebooks/          exploratory analysis with outputs (Phase 1)
reports/            phase reports and backtest tables
tests/              leakage, timeline, model and app tests
deploy/             systemd timers for the scheduled update
```

## Running it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/python -m fastf1 auth f1tv --authenticate          # FastF1 timing data needs an F1 account
.venv/bin/python -I scripts/download_season.py --years 2026 2025 --sources jolpica,fastf1,weather,testing,circuits
.venv/bin/python -I scripts/build_processed.py
.venv/bin/python -I scripts/build_features.py --summaries --features
.venv/bin/python -I scripts/run_backtest.py --tune 40 --walk --sim   # about 30 min
.venv/bin/python -I scripts/predict.py --next
.venv/bin/streamlit run app/streamlit_app.py
```

The full 2018–2026 download takes several days, because of the rate limits of the
sources. The downloader respects those limits, can be resumed, and keeps a checkpoint
per session.

`scripts/update.py` runs the whole chain for the current season, and only the steps
that have new input. It does the following:
1. download;
2. process new sessions;
3. rebuild features after a race;
4. predict the next weekend at the latest checkpoint;
5. score the log.

## Tests

```bash
.venv/bin/python -m pytest
```

On GitHub Actions only the tests that need no local data run (models, app). The
leakage and timeline tests need the processed data and run on the machine that holds it.

## Data and credits

Data comes from:
- [FastF1](https://github.com/theOehrly/Fast-F1) (F1 live timing);
- [Jolpica-F1](https://github.com/jolpica/jolpica-f1) (the Ergast successor, CC BY-NC-SA 4.0);
- [Open-Meteo](https://open-meteo.com/) (forecasts and ERA5 reanalysis, CC BY 4.0);
- FIA decision documents.

Only derived facts are stored; documents are not republished.

This is an unofficial, non-commercial educational project. It is not associated in any
way with the Formula 1 companies. F1, FORMULA ONE and related marks are trademarks of
Formula One Licensing B.V.

## License

- **Code:** [MIT License](LICENSE).
- **Data files** (`data/features/`, `data/models/`, `predictions/`, figures and notebook
  outputs): **not** MIT. They are released under CC BY-NC-SA 4.0, the license of the
  Jolpica-F1 results they are built from, and are for non-commercial use only. See
  [DATA_LICENSE.md](DATA_LICENSE.md) for which files are covered and the terms of each
  source.
