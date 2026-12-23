# Community and open-source F1 race-prediction projects (GitHub, Kaggle, blogs, forums), through Dec 2026

Method note: I took star and fork counts, dates and licences straight from the GitHub REST API (`gh api`) on 2026-12-24. Where I say a claim was "verified in code", I read the repo's source with `gh api .../contents`. Everything else is what the author says about their own project.

## 1. Which community projects are the most starred / cited?

### Takeaway
One viral project dominates: Mariana Antaya's `mar-antaya/2025_f1_predictions` (625 stars, 136 forks). It is roughly 3x the next F1 race-outcome repo. Most other "F1 prediction" repos have under 100 stars. Very few have more than 100: the Antaya repo, `Jared-Chan/f1ml` (193) and the off-topic `machina-sports/sports-skills`. Popularity tracks social-media reach, not method quality. The most rigorous projects found (F1nsight, F1-oracle, Pitwall/Ssavan99, f1-quali) have 0 to 42 stars.

### Cited Findings
**Catalogue** (stars, forks, created, last push, from the GitHub API on 2026-12-24):
- `mar-antaya/2025_f1_predictions`: 625 stars, 136 forks, created 2025-03-26, last push 2025-12-06. One script per race (`prediction1.py` … `prediction8.py`); the README says MIT. — [GitHub](https://github.com/mar-antaya/2025_f1_predictions). An aggregator snapshot showed 560 stars earlier. — [relatedrepos](https://relatedrepos.com/gh/mar-antaya/2025_f1_predictions)
- The same author's follow-ups:
  - `mar-antaya/2026_f1_predictions`: 65 stars, created 2026-03-25, only 2 race scripts. — [GitHub](https://github.com/mar-antaya/2026_f1_predictions)
  - `mar-antaya/2027-f1-predictions`: 17 stars, created 2026-12-11. It is a "community starter" whose baseline is qualifying order only, and it has no licence yet. — [GitHub](https://github.com/mar-antaya/2027-f1-predictions)
- Press coverage of Antaya:
  - Motorsport.com (26 Apr 2025) covered her Instagram/TikTok posts. The article says her model "correctly predicted three out of five race winners" and that F1 team engineers reportedly contacted her. It gives no MAE or follower counts. — [Motorsport.com](https://www.motorsport.com/f1/news/fans-are-using-ai-to-predict-f1-race-results-and-the-software-is-only-getting-smarter/10717037/)
  - Techstrong.ai also covered her and says she is a product manager at Microsoft. — [Techstrong.ai](https://techstrong.ai/ai-at-the-edge/data-scientist-uses-ai-to-predict-f1-winners)
- `TiffinTech/f1_predictions`: 76 stars, created 2025-03-26 (the same day as Antaya's repo). It holds a single `f1_lap_predictor.py`; I did not inspect it in depth. — [GitHub](https://github.com/TiffinTech/f1_predictions)
- `Akshana110/Formula1-Prediction-`: 11 stars, created 2025-03-19. Same recipe as Antaya: GBR on 2024 lap times plus 2025 quali times. Its README admits "2025 Qualifying Data is manually inputted based on assumed lap times". — [GitHub](https://github.com/Akshana110/Formula1-Prediction-)
- `Jared-Chan/f1ml`: 193 stars, created 2021-04, last push 2022-03. It predicts lap times, positions, pits and incidents lap by lap from Ergast data (2001+), with a "randomness factor"; it was a Heroku/Streamlit app. — [GitHub](https://github.com/Jared-Chan/f1ml)
- `veronicanigro/Formula_1`: 90 stars, 31 forks, 2020. This is a classic Ergast + formula1.com project behind a widely shared Medium/TDS article. — [GitHub](https://github.com/veronicanigro/Formula_1)
- `JaideepGuntupalli/f1-predictor`: 82 stars, MIT, 2023. Ergast data with LogReg/DT/RF/SVM/GNB/KNN classifiers for podium, points and DNF; Next.js + Flask front end. — [GitHub](https://github.com/JaideepGuntupalli/f1-predictor)
- `mehmetkahya0/f1-race-prediction`: 50 stars, created 2025-04, still active 2026-10. A lap-by-lap Monte Carlo simulator for 2026 with hand-set team ratings (active aero, energy recovery) plus a Random Forest "trained on 191 real races (2018–2026)" that shifts pace, and win/podium classifiers. — [GitHub](https://github.com/mehmetkahya0/f1-race-prediction)
- `Sixian-Li/f1-quali`: 42 stars, MIT, created 2026-09. Cutoff-aware driver ratings (teammate-relative, circuit affinity, rookie variance) predicting Q2/Q3/top-3/pole. "Every rating and prediction has an explicit information cutoff." Qualifying only, not races. — [GitHub](https://github.com/Sixian-Li/f1-quali)
- `PatrickKalkman/F1-predictor`: 7 stars. Code for the ITNEXT/Medium article "AI in the Fast Lane: Predicting F1 With PyTorch" (Ergast data). — [GitHub](https://github.com/PatrickKalkman/F1-predictor); [ITNEXT](https://itnext.io/ai-in-the-fast-lane-predicting-f1-with-pytorch-6b844df7e79e)
- **Low-star but methodologically serious projects:**
  - `karroge10/F1nsight`: 0 stars, created 2025-08, active 2026-12. Write-up on dev.to, 21 Dec 2026. — [GitHub](https://github.com/karroge10/F1nsight); [dev.to](https://dev.to/egor_kabantsov/trying-to-predict-formula-1-289i)
  - `blwfui/F1-oracle`: 2 stars, 2018–2026 backtest framework, Chinese README. — [GitHub](https://github.com/blwfui/F1-oracle)
  - `Ssavan99/Formula1-RacePredictor` ("Pitwall"): 2 stars. — [GitHub](https://github.com/Ssavan99/Formula1-RacePredictor)
  - LightsToFlag (Streamlit app, Nov 2026). — [Streamlit forum](https://discuss.streamlit.io/t/i-built-lightstoflag-an-f1-race-predictor-in-python-and-streamlit-tonight-s-vegas-pick-verstappen-from-p2/123343)
- **Example of the many polished but leaky portfolio repos:** `ayush-kr-repo/raceiq-f1-intelligence` (2 stars, 2026) reports MAE 0.44 positions and Spearman 0.967 (analysed in section 2). — [GitHub](https://github.com/ayush-kr-repo/raceiq-f1-intelligence)
- **Kaggle:**
  - The common data source is the Ergast-derived dataset `rohanrao/formula-1-world-championship-1950-2020`. Projects use it because Ergast was set to shut down after 2024. — [course project page citing it](https://info-523-f25.github.io/final-project-team-1/)
  - Kaggle also hosted an "F1nalyze" datathon (RMSE on driver standings, about 50 teams). — [nehulbeans/F1nalyze](https://github.com/nehulbeans/F1nalyze)
- **The F1nsight author's survey of public models:** they found no public model with a dated, per-race probability archive. GitHub, Kaggle and mintlify hobby models give "one-off race predictions, accuracy on training data". Antaya's outputs were "not archived (posted on social media)". The only usable outside benchmarks were the Kalshi and Polymarket prediction markets. — [F1nsight benchmark notes](https://github.com/karroge10/F1nsight/blob/main/research/benchmark-public-models.md)
- **Commercial comparator:** the SportsLine (CBS) model self-reports about 34 of 57 winners since 2023, behind a paywall and with no per-driver probabilities. — [F1nsight benchmark notes](https://github.com/karroge10/F1nsight/blob/main/research/benchmark-public-models.md)

### Inferences
- Since 2025 the genre has split in two:
  - "Viral" repos: one script per race, hard-coded data, social-media accuracy claims.
  - A small number of "honest-backtest" repos (2025–26) that use walk-forward evaluation, compare against baselines and markets, and record failed ideas.

  The user's project belongs to the second group, which is still rare, especially with a public CV-quality repo.
- Star count is a poor proxy for quality here: the most-starred repo has the weakest validation.

### Gaps
- I could not get Kaggle notebook vote counts (Kaggle pages and API need login or JS).
- I could not find the specific r/F1Technical threads (search returned none) or YouTube view counts.
- I could not get Antaya's Instagram/TikTok follower counts from a primary source.

## 2. How each project computes predictions (data, features, model, target, validation, metrics, plausibility)

### Takeaway
The dominant community pattern has several problems at once:
- tabular features (grid or quali time, team points, past results) fed to an off-the-shelf regressor or classifier;
- regression on lap time or finish position, then a sort;
- random or tiny splits;
- accuracy quoted over a handful of races.

The most popular repo trains on about 12–20 rows with a random split and reports a lap-time MAE that says nothing about ranking. Several polished repos leak the target outright.

### Cited Findings

**mar-antaya/2025_f1_predictions** (verified in code):
- **Data:** FastF1 2024 race laps from the same GP. 2025 qualifying times are typed into the script as a dict. Later scripts add a hard-coded "clean air race pace" dict, team points, an "average position change at Monaco" dict, and an OpenWeatherMap forecast (needs a key). — [prediction8.py](https://github.com/mar-antaya/2025_f1_predictions/blob/main/prediction8.py)
- **prediction1.py:**
  - The only feature is 2025 quali time. The target is each 2024 lap time.
  - Rows are laps, so the same driver appears many times with an identical X value.
  - The model is `train_test_split(test_size=0.2, random_state=39)` + `GradientBoostingRegressor`.
  - Drivers are ranked by predicted lap time, and the MAE (in seconds) of that random split is reported. — [prediction1.py](https://github.com/mar-antaya/2025_f1_predictions/blob/main/prediction1.py)

  Two consequences:
  - With one monotone feature, the predicted order is essentially qualifying order.
  - The reported MAE measures lap-time noise inside a past race, not prediction quality.
- **prediction8.py (Monaco):**
  - About 13 drivers, one row each. The target is the driver's mean 2024 Monaco lap time.
  - Split is `test_size=0.3` (about 4 test rows). GBR uses `learning_rate=0.7`.
  - The final ranking is predicted on the full matrix, so it includes training rows (in-sample). — [prediction8.py](https://github.com/mar-antaya/2025_f1_predictions/blob/main/prediction8.py)
- **README:** "Model performance is measured using MAE", for example "Model Error (MAE): 3.22 seconds". There is no backtest and no baseline. — [README](https://github.com/mar-antaya/2025_f1_predictions)
- **2026 repo:** switches to XGBoost with monotone constraints on quali, grid, team score, a "regulation change boost" and weather. The China script uses leave-one-out CV and blends the Australia result with China sprint gaps as the target. — [2026 README](https://github.com/mar-antaya/2026_f1_predictions)
- **Public track record:** "3 of 5 winners" (press claim, April 2025). — [Motorsport.com](https://www.motorsport.com/f1/news/fans-are-using-ai-to-predict-f1-race-results-and-the-software-is-only-getting-smarter/10717037/)
- **Change of stance in Dec 2026:** her 2027 starter now recommends exactly the practices the 2025 repo lacked:
  - "Generate the forecast without reading the target race result"
  - "a time-ordered validation result"
  - "Position predictions are rankings, not calibrated probabilities of winning"

  — [2027 README](https://github.com/mar-antaya/2027-f1-predictions)

**veronicanigro/Formula_1:**
- **Data:** Ergast + formula1.com, 1983–2019, covering results, standings, qualifying and scraped weather.
- **Features:** includes driver age and a "cumulative difference in qualifying times".
- **Models:** LogReg/LinReg, RF, SVM and MLP, as both regression and classification. The winner is the argmax of P(win) or the argmin of predicted position per race.
- **Split:** time-based (train 1983–2018, test 2019).
- **Result:** "correctly predicting the winner for 62% of the races in 2019, which corresponds to 13/21". The model was picked after "a few days" of grid search on that same test season. Grid position was the most important feature.
- **Betting claim:** a hypothetical €4,255 profit against SkySport odds. — [GitHub README](https://github.com/veronicanigro/Formula_1)

**JaideepGuntupalli/f1-predictor:**
- Ergast data; six sklearn classifiers for podium, points and DNF probability.
- "We used k-fold cross-validation". The README does not say whether folds were shuffled across time, and no per-race accuracy is shown. — [GitHub](https://github.com/JaideepGuntupalli/f1-predictor)

**Jared-Chan/f1ml:**
- Lap-by-lap generative simulation of times, positions, pits and collisions, with adjustable randomness.
- The author shows a failed prediction ("Haas would have two drivers on the podium" in a 2020 race). There is no aggregate metric. — [GitHub](https://github.com/Jared-Chan/f1ml)

**mehmetkahya0/f1-race-prediction:**
- Physics/Monte Carlo race engine (tyre wear, fuel, pit plans, incident types, 2026-rule modifiers) with hand-set team ratings.
- A Random Forest on 191 races adjusts pace, and there are win/podium classifiers.
- The README warns it is "for entertainment and educational purposes only". — [GitHub](https://github.com/mehmetkahya0/f1-race-prediction)

**tanvi-jain3/f1-winner:**
- A "Race_Winner_Accuracy-75%" badge based on 3 of 4 races in 2025 (Singapore, Baku, Monza, Zandvoort).
- Each race also reports a "Model R²" (0.56–0.93). — [GitHub](https://github.com/tanvi-jain3/f1-winner)

This is the "tiny test set" flaw in its purest form.

**ayush-kr-repo/raceiq-f1-intelligence: target leakage, verified in code.**
- **Claims:**
  - XGBoost MAE 0.4447 positions, top-3 accuracy 98.61%, Spearman 0.967 on the 2024 season.
  - "Leakage Audit ✅ Passed … 0 violations detected".
  - Uses a "temporal train/val/test split". — [README](https://github.com/ayush-kr-repo/raceiq-f1-intelligence)
- **What the code does:**
  - `src/feature_builder.py` computes `strategy_delta = grid_position - finish_position` for the same race. `NUMERIC_FEATURES` in the config includes `strategy_delta` together with `grid_position`, so the finish position is exactly recoverable.
  - Other same-race, post-race quantities are also model inputs: `pit_stop_count` and `stint_count` (from that race's laps), `lap_consistency_std`, `tyre_deg_slope`, and `chaos_index` (that race's DNF share). — [feature_builder.py](https://github.com/ayush-kr-repo/raceiq-f1-intelligence/blob/main/src/feature_builder.py)

  The temporal split and the "leakage audit" (which checks rolling-window past-only features) do not catch same-race leakage. The README even lists "Pre-race prediction mode (before qualifying)" as future work.

**F1nsight (karroge10), the strongest community methodology found:**
- **Data:** Jolpica + F1DB, FastF1 (laps, tyres), OpenF1.
- **Features:** form, teammate comparisons, circuit history, reliability, standings, quali gaps, practice long-run pace, sprint results, and grid with penalties and pit-lane starts. Quali position is kept separate from grid.
- **Models:** XGBoost rankers plus a set transformer. DNF risk is modelled separately.
- **Simulation:** 20,000 simulated weekends per forecast with a position-dependent sampling temperature. Before quali, it samples 100 possible quali orders and runs the race model on each.
- **Validation:** walk-forward with retraining every 3 rounds, over 64 dev races (2024, 2025, and 2026 R1–16). 2026 R17+ is held out.
- **Results:**

  | Checkpoint | Favourite won | Spearman | Winner log-loss |
  |---|---|---|---|
  | Pre-weekend | 29.7% | 0.618 | 1.790 |
  | Post-practice | 35.9% | 0.634 | 1.578 |
  | Post-quali | 54.7% | 0.698 | 1.202 |

- **Against the grid baseline (post-quali):** 38 vs 35 winners and Spearman 0.678 vs 0.698. All six paired 95% CIs include zero. — [dev.to](https://dev.to/egor_kabantsov/trying-to-predict-formula-1-289i)
- **Against markets:** win log-loss vs Kalshi post-quali 0.997 vs 1.043, and vs Polymarket 1.133 vs 1.117. Kalshi is better on podium log-loss at every stage. Verdict: "level with public markets on winner probabilities … cannot claim to beat the markets". — [benchmark notes](https://github.com/karroge10/F1nsight/blob/main/research/benchmark-public-models.md)

**Pitwall (Ssavan99/Formula1-RacePredictor):**
- Walk-forward over 103 races (2022–2026), with 95% bootstrap CIs.
- **Results:**

  | Model | Top-1 | Podium | Spearman | Log-loss |
  |---|---|---|---|---|
  | LambdaRank + grid anchor | 0.583 [0.49, 0.68] | 0.660 | 0.661 | 1.377 |
  | Plackett-Luce + grid anchor | 0.583 | 0.673 | 0.651 | 1.399 |
  | Pole sitter wins | 0.573 | 0.663 | 0.628 | 1.757 |
  | LightGBM LambdaRank alone | 0.544 | — | 0.664 | 1.576 |
  | Original 2023 MLP | 0.476 | — | — | 5.023 |
  | Original 2023 SVM | 0.087 | — | — | — |

- **Author's reading:**
  - "a tie, not a victory"; the real gain is calibration.
  - The ranker was right 80.9% of the time when it agreed with pole, and 32.1% when it backed someone else. Shrinking toward an empirical P(win | grid slot) fixed this "over-deviation".
  - Anchor weight was chosen on 2021 only.
  - Every call is committed to git before the race. — [GitHub](https://github.com/Ssavan99/Formula1-RacePredictor)

**F1-oracle (blwfui):**
- Backtest framework over 173 races (2018–2025), using Spearman ρ with paired t-tests and a recorded list of disproven methods. Elo-based.
- **Results:**

  | Checkpoint | Naive baseline | "Same-complexity" baseline | Model |
  |---|---|---|---|
  | Pre-quali | 0.5501 (standings) | 0.5768 (standings + practice) | 0.6082 |
  | Post-quali | 0.6204 (grid order) | 0.6355 (grid + quali gap) | 0.6543 |

- **Hold-out check:** hold-out gains are about 16–21% smaller than in-sample ones. The walk-forward OOF gain is +0.035 pre-quali and +0.025 post-quali. One pre-registered gate failed at t = 1.998 against a threshold of |t| > 2. — [GitHub](https://github.com/blwfui/F1-oracle)

**LightsToFlag (Streamlit, Nov 2026):**
- Jolpica results and grids, sklearn gradient boosting on 2022–2026. A LightGBM ranker was tried and dropped.
- Walk-forward evaluation; 5,000 simulated races per prediction, with calibrated randomness.
- 10-race holdout: winner 6/10 vs 7/10 for "pole wins"; podium 83% vs 60% for "finish where you start".
- A commenter asked for Brier score / log-loss and noted the 10-race holdout is noisy. — [Streamlit forum](https://discuss.streamlit.io/t/i-built-lightstoflag-an-f1-race-predictor-in-python-and-streamlit-tonight-s-vegas-pick-verstappen-from-p2/123343)

**Kaggle / course projects on Ergast data:**
- One reports 63% winner precision for 2021.
- One claims about 80% "test accuracy", but for top-3 classification, not winner.
- A 1994–2024 project reports a finishing-position MAE of 3.32.
- These are not directly comparable. — [search summary of course pages](https://info-523-f25.github.io/final-project-team-1/); [CMU capstone](https://www.stat.cmu.edu/capstoneresearch/460files_s25/team9.pdf)

### Inferences
**Recurring flaws, ranked by how often I saw them:**
1. **No baseline.** Most repos never compare with "grid order" or "pole wins", yet those score about 57–60% winners and Spearman about 0.62–0.68 for free.
2. **Tiny evaluation sets.** 3–10 races; for example "75%" from 3 of 4, or "3/5" in the press.
3. **Metric mismatch.** Lap-time MAE in seconds, R² or classification "accuracy" (dominated by the 19 non-winners) is quoted instead of ranking or probability metrics.
4. **Random splits** (Antaya, likely k-fold repos) or test-season model selection (Nigro).
5. **Same-race leakage** (raceiq: grid−finish, pit counts, DNF share). It survives a "temporal split" and a naive past-only audit.
6. **Hand-typed or hard-coded current-weekend inputs** with no snapshot or timestamp. These cannot be reproduced and cannot be checked for look-ahead.
7. **Outputs not archived before the race,** so track records cannot be audited.

**Classification-accuracy trap:** a "95% accuracy" winner classifier can be trivial, because predicting "not winner" for everyone already scores 95% with 20 drivers. This is a general fact, not taken from a specific source.

### Gaps
- I did not read the JaideepGuntupalli or Kalshi-era notebooks in depth, so whether their CV folds were shuffled across time is unconfirmed.
- I did not run any code. Only raceiq's leakage and Antaya's split and size were verified by reading the source.
- I did not inspect the TiffinTech, Akshana and PatrickKalkman model details beyond their READMEs.

## 3. Good practices that appear, and how common they are

### Takeaway
Walk-forward backtests, baselines, calibration/log-loss and pre-race archiving appear in only a handful of 2025–26 projects (F1nsight, Pitwall, F1-oracle, LightsToFlag, f1-quali). All of them are small (0–42 stars). Explicit automated leakage tests are rarer still, and one project claiming a "leakage audit" fails it.

### Cited Findings
- **Stage cutoffs:** F1nsight states that a pre-weekend row cannot use that weekend's practice or quali, and no stage can use its target race's result. It keeps quali and grid separate because of penalties. It admits there are no immutable race-morning snapshots ("historical backtest, not a perfect real-time replay"). — [dev.to](https://dev.to/egor_kabantsov/trying-to-predict-formula-1-289i)
- **Pre-race git commits:** Pitwall commits every call to git before the race so "the track record cannot be fitted after the fact". It uses bootstrap CIs and reports a "rejected experiments" file. — [GitHub](https://github.com/Ssavan99/Formula1-RacePredictor)
- **Pre-registered gates and honest hold-out:** F1-oracle uses pre-registered significance gates, leave-one-season-out and walk-forward OOF, and reports both the in-sample optimism (about 16–21%) and the failed gate. — [GitHub](https://github.com/blwfui/F1-oracle)
- **Information cutoffs for ratings:** f1-quali puts an explicit information cutoff on every rating and prediction. Its rules are fitted on earlier seasons only. — [GitHub](https://github.com/Sixian-Li/f1-quali)
- **Market benchmarks:** F1nsight scores against Kalshi and Polymarket closing prices per stage. — [benchmark notes](https://github.com/karroge10/F1nsight/blob/main/research/benchmark-public-models.md)
- **Practices now recommended to beginners:** Antaya's 2027 starter recommends input snapshots with source and retrieval time, a separate evaluation step, and time-ordered validation. — [GitHub](https://github.com/mar-antaya/2027-f1-predictions)
- **Shift-then-roll pattern:** a student project builds every rolling feature with shift-then-roll so each race only sees earlier races. — [search summary citing an NCIRL thesis](https://norma.ncirl.ie/6628/1/emmaohanlon.pdf)

### Inferences
- Out of roughly 60 relevant repos I listed, fewer than 10 report a time-ordered backtest against a baseline.
- About 4 report probability metrics (log-loss/Brier), and about 2 archive forecasts before the race.
- None I found ship automated leakage *tests* (asserting that features are invariant to perturbing the target race or future races) as CI.

### Gaps
- I did not audit every repo's tests folder, so a few may contain leakage tests I missed.

## 4. Typical reported accuracies and the baselines they should be compared with

### Takeaway
These are the honest reference points for 2022–26:

| Measure | Value |
|---|---|
| Pole sitter wins | about 57–60% |
| Winner starts top-3 | about 88% |
| Spearman, grid vs finish (all classified, incl. DNFs) | about 0.62–0.68 |
| Spearman, quali vs finish (finishers only, 2010–23) | about 0.76 |
| Spearman, pre-weekend | about 0.55–0.62 |

The best community models only tie the grid on winner picks after quali. Their gains are about +0.02–0.04 Spearman and clearly better log-loss. Claims of 75–98% winner accuracy or Spearman above 0.9 are almost certainly small-sample or leaked.

### Cited Findings
- **Pole and start-position base rates (2022–2026, 103 races):**
  - winner started on pole 57.3%
  - winner started top-3 88.3%
  - winner started outside top-5 6.8%
  - pole sitter finished outside the top 10 9.7%
  - "naive: pole sitter wins" Spearman 0.628, log-loss 1.757 — [Pitwall](https://github.com/Ssavan99/Formula1-RacePredictor)
- **Grid baseline (2024–2026 R16, 64 races):** 38/64 winners (59%) and Spearman 0.678. — [F1nsight dev.to](https://dev.to/egor_kabantsov/trying-to-predict-formula-1-289i)
- **Grid and standings baselines (2018–2025, 173 races):** grid order 0.6204; pre-quali standings 0.5501. — [F1-oracle](https://github.com/blwfui/F1-oracle)
- **Academic Spearman values (Weissbock & Mills, arXiv July 2025, 2006–2023):**
  - start vs finish ρ = 0.748, and qualifying vs finish ρ = 0.763 (top 20, 2010–2023);
  - FP3 vs finish 0.676, FP2 0.674, FP1 0.629;
  - the turbo-hybrid era (2014–2022) had quali–finish ρ = 0.777. — [arXiv 2507.10966](https://arxiv.org/html/2507.10966v1)

  These are higher than the community numbers, probably because of the population (finishers / cleaned weekends, sprints excluded) and the era.
- **Prediction markets:** post-quali favourite-won rate 0.53 (Kalshi) and 0.62 (Polymarket). Pre-weekend 0.41 (Kalshi) and 0.33 (Polymarket). — [F1nsight benchmark](https://github.com/karroge10/F1nsight/blob/main/research/benchmark-public-models.md)
- **Implausible or unsupported headline claims:**
  - raceiq: Spearman 0.967 and MAE 0.44 (leaked) — [raceiq](https://github.com/ayush-kr-repo/raceiq-f1-intelligence)
  - tanvi-jain3: 75% winners from 4 races — [tanvi-jain3](https://github.com/tanvi-jain3/f1-winner)
  - Nigro: 62% on the 2019 season, which is also the season used for model selection — [Nigro](https://github.com/veronicanigro/Formula_1)

### Inferences
- Spearman values are only comparable when the population matches: all classified finishers vs top-N, how DNFs are treated, and whether sprints are included. Reports should state this, because DNF handling alone moves ρ noticeably.
- F1-oracle reports that its `dnf_policy` choice was the only hyperparameter consistently selected. — [F1-oracle](https://github.com/blwfui/F1-oracle)
- With about 24 races per season, the 95% CI on a winner hit-rate of about 0.58 is roughly ±0.10 even over 100 races, per the Pitwall bootstrap. So differences of 1–3 winners are noise.

### Gaps
- I found no single authoritative long-run pole-to-win percentage from an official source in this pass.
- I found no per-season breakdown of grid-order Spearman for 2025 and 2026 separately.

## 5. How the user's project compares, and ideas worth adopting

### Takeaway
On methodology the user's project is in the top tier of the community:
- LightGBM LambdaRank + XGBoost + logistic DNF + Monte Carlo;
- 3 checkpoints;
- walk-forward 2025–26;
- automated leakage tests.

Its numbers are in line with the best public projects: Spearman 0.61 / 0.64 / 0.70 against Elo 0.58 and grid 0.66. F1nsight reports 0.618 / 0.634 / 0.698 against grid 0.678, almost identical, and Pitwall reports 0.661 against 0.628. The post-quali margin over the grid (+0.04) is the same order as the best community result, so it should be framed as "matches / slightly beats strong baselines", not as a breakthrough.

### Cited Findings (comparator numbers)
- **F1nsight**, same three-stage design, 64 races:
  - Spearman pre 0.618, post-practice 0.634, post-quali 0.698; grid baseline 0.678.
  - Winner picks below the grid (35 vs 38).
  - Paired CIs include zero. — [dev.to](https://dev.to/egor_kabantsov/trying-to-predict-formula-1-289i)
- **Pitwall:** LambdaRank + grid anchor Spearman 0.661 against pole baseline 0.628 (103 races). Anchoring to P(win | grid) improved top-1 and log-loss. — [GitHub](https://github.com/Ssavan99/Formula1-RacePredictor)
- **F1-oracle:** post-quali 0.654 against grid 0.620 and against "grid + quali gap" 0.636 (173 races). — [GitHub](https://github.com/blwfui/F1-oracle)

### Inferences (ideas to adopt, in rough priority)
1. **Report against the strongest zero-fit baseline, with paired tests and CIs** (F1-oracle, F1nsight, Pitwall).
   - Add "grid + quali gap" and "standings + practice" baselines alongside grid and Elo.
   - Report a paired bootstrap CI or t-test per race for ΔSpearman.
   - Report winner and podium log-loss/Brier, not only Spearman.
2. **Commit dated forecasts before each race** (Pitwall). A git-committed `predictions/2027/round-01.json` with timestamp and input snapshot hash would make the Bahrain 2027 debut auditable. This is the single most distinctive CV signal, and almost no project does it.
3. **Benchmark against Kalshi/Polymarket prices per checkpoint** (F1nsight). It is a strong outside benchmark that ignores Elo/grid entirely, and both APIs are public and read-only.
4. **Grid-anchor shrinkage for the win probability** (Pitwall). The user's model may "over-deviate" from pole, so check the hit-rate when the model agrees vs disagrees with pole.
5. **Sample plausible quali orders for the pre-quali checkpoint** (F1nsight's 100 quali samples feed the race model). This could replace a separate pre-quali model and give consistent probabilities across checkpoints.
6. **Keep a "rejected experiments" / disproven-methods log** (F1-oracle, Pitwall). It is cheap and reads well on a CV.
7. **Use raceiq as a test case for the user's leakage tests.** The tests should catch same-race post-race fields (pit count, stint count, DNF share, grid−finish), not only future-race rows. Raceiq passed a past-only audit while being fully leaked.
8. **State the Spearman population explicitly** (all classified incl. DNF vs finishers; sprints in or out). Community and academic numbers (0.66–0.76) differ partly for this reason.

**Differentiators the user already has** that are rare or absent among the projects found:
- weather from archived historical forecasts (not observed weather, so no look-ahead);
- FIA document scraping;
- detailed telemetry features;
- automated leakage tests;
- three checkpoints with a single walk-forward protocol on the 2026 regulation era.

### Gaps
- I did not verify how the user's 0.66 grid baseline population matches F1nsight's 0.678 or Pitwall's 0.628 (DNF handling, sprints). This should be checked before claiming a margin.
