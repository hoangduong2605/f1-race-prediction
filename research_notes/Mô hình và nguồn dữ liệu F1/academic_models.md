# Academic and statistical models for F1 results (earliest work to 2026)

Scope: peer-reviewed papers, preprints, and well-documented open models that rate F1 drivers and constructors or forecast finishing order and win probabilities. For each one: data, model form, estimation, outputs, validation, and limitations. Where I could, I took facts from the primary PDFs (van Kesteren & Bergkamp 2023, Bell et al. 2016, Lindner et al. 2026, Powell 2023, Krzysztoń & Smołka 2026, Heilmeier et al. 2020 ×2). For the other papers I only had abstracts or secondary summaries, and those are marked.

## Q1. Which peer-reviewed or preprint models exist, and how does each compute its results?

### Takeaway
There are two main lines of work. (1) Econometric and Bayesian "rating" models separate driver from constructor: OLS with dummies, then a cross-classified multilevel model, then a Bayesian rank-ordered logit (Plackett–Luce), then a dynamic state-space model in 2026. Every one finds that the car explains about 86–88% of the variance. (2) Engineering-style lap-by-lap Monte Carlo race simulators (TUM) and ML classifiers. Only a few papers are explicitly about forecasting: Henderson & Kirrane 2018, Powell 2023, and the TUM simulator. Most rating papers say outright that they are not built for prediction.

### Cited Findings

**Eichenberger & Stadelmann (2009), Economic Analysis & Policy 39(3):389–406** (German version 2008, Perspektiven der Wirtschaftspolitik 9(4))
- Data: 768 races, 1950–2006. Goal: separate driver talent from car quality econometrically — [IDEAS/RePEc](https://ideas.repec.org/a/eee/ecanpo/v39y2009i3p389-406.html); [CREMA](https://www.crema-research.ch/publication/wer-ist-der-beste-formel-1-fahrer-eine-oekonometrische-talentbewertung)
- Model: linear regression of race finishing position on driver dummies and constructor-year dummies plus covariates. Wet vs dry and street vs permanent circuit were found to matter. The driver dummy coefficients give the talent ranking — [van Kesteren & Bergkamp 2023, §1 (arXiv 2203.08489)](https://arxiv.org/abs/2203.08489)
- Result: Fangio and Clark ranked above M. Schumacher, though Schumacher was "the fastest driver of the last three decades" — [RePEc abstract](https://ideas.repec.org/a/eee/ecanpo/v39y2009i3p389-406.html)
- Limitation: raw finishing position changes meaning as field size changes across eras. It is also a fixed-effects (dummy) model, with no partial pooling — [van Kesteren & Bergkamp 2023](https://arxiv.org/abs/2203.08489); [Bell et al. 2016](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf)

**Phillips (2014), Journal of Quantitative Analysis in Sports 10(2):261–278, DOI 10.1515/jqas-2013-0031**
- Model: estimates driver effects, team effects, and "competition with other drivers" effects. It then computes adjusted scoring rates for 1950–2013 and compares peak performance over 1-, 3- and 5-year windows. Top 5: Clark, Stewart, Fangio, Alonso, Schumacher — [IDEAS/RePEc](https://ideas.repec.org/a/bpj/jqsprt/v10y2014i2p18n1.html)
- Outcome variable: points under the 1991–2002 system (10-6-4-3-2-1) applied to every era. This removes the field-size problem — [van Kesteren & Bergkamp 2023](https://arxiv.org/abs/2203.08489)
- DNFs: excludes results where the driver retired through no fault of their own (non-driver failures) — [Bell et al. 2016, §3.3.3](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf)
- Identification argument, which every later paper reuses: (a) the two cars of a team are nearly equal, so teammate comparisons identify the driver; (b) drivers move between teams, so driver and team effects can be estimated jointly — [van Kesteren & Bergkamp 2023](https://arxiv.org/abs/2203.08489)
- Full text paywalled. Exact equations not verified.

**Bell, Smith, Sabel & Jones (2016), JQAS 12(2):99–112, DOI 10.1515/jqas-2015-0050, "Formula for success…1950–2014"**
- Data: all 905 championship races, 1950–2014 (Indy 500 excluded), from race-database.com and f1-facts.com — [WRRO PDF](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf)
- Response: points per race under the 1991–2002 scheme, with fractional points below 6th of (0.1·0.2)^(p−6). DNFs are still ranked by when they dropped out (first retirement = last place). The points are then rankit-transformed (expected Normal order statistics) so a Normal model fits — [WRRO PDF](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf)
- Model: cross-classified multilevel model. Each race result sits within a driver, a team, and a team-year: y = β0 + β1·(number of drivers) + β2·(race competitiveness) + u_driver + v_team + w_team-year + e. All random effects are Normal. Random coefficients let the variances vary by year, track type (street / temporary / permanent) and wet vs dry. A driver-year level was tried; its modal variance was ~0, it converged poorly (low ESS after 500k iterations), and it left the rankings unchanged — [WRRO PDF](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf)
- Estimation: MCMC in MLwiN v2.35 with default priors (uniform on fixed effects) — [WRRO PDF](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf)
- DNFs: deliberately not split into driver vs car fault. The model "automatically apportions" car failures to the team and team-year levels — [WRRO PDF](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf)
- Variance results (1979–2014): team 0.066, team-year 0.042, driver 0.017. Team effects account for 86% of the variation; about two-thirds of the team effect is constant across years. Wet races reduce all three variances (more randomness). Street tracks reduce the team effect, especially the time-varying part — [WRRO PDF](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf)
- Ranking: Fangio first. Pre-2006 Schumacher, Senna and others are strong wet-weather drivers — [WRRO PDF](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf)
- Predictive check: in-sample, the champion was predicted correctly in over half the seasons. Out-of-sample prediction of 2015 from 2014 team-year residuals was "not particularly accurate" — "too much variation between seasons" — [WRRO PDF](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf)
- The authors considered an exploded logit (Plackett–Luce) model but judged it computationally infeasible at that scale — [WRRO PDF, footnote 6](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf)

**Henderson & Kirrane (2018), Bayesian Analysis 13(2):335–358, DOI 10.1214/17-BA1048** (from Kirrane's 2014 Newcastle MMathStat project)
- Compares variants of the Plackett–Luce model on how accurately they forecast F1 results: standard, truncated (top-k only), and time-weighted (past races down-weighted) — [Project Euclid](https://projecteuclid.org/journals/bayesian-analysis/volume-13/issue-2/A-Comparison-of-Truncated-and-Time-Weighted-PlackettLuce-Models-for/10.1214/17-BA1048.full)
- Bayesian estimation with a Gibbs sampler. The supplement covers predictive simulations, prior sensitivity, and the choice of the time-weighting parameter — [Project Euclid](https://projecteuclid.org/journals/bayesian-analysis/volume-13/issue-2/A-Comparison-of-Truncated-and-Time-Weighted-PlackettLuce-Models-for/10.1214/17-BA1048.full)
- Out-of-sample forecasts of the 2010–2013 seasons. Down-weighting past results improves forecasts, and some variants are "competitive with the forecasts implied by bookmakers odds" — [Project Euclid abstract via search](https://projecteuclid.org/journals/bayesian-analysis/volume-13/issue-2/A-Comparison-of-Truncated-and-Time-Weighted-PlackettLuce-Models-for/10.1214/17-BA1048.full)
- Student precursor: Bayesian PL applied to 2013, asking whether the points system rewards ability — [Newcastle project PDF](https://www.mas.ncl.ac.uk/library/display_pdf.php?id=262)
- UNVERIFIED: the exact weighting function (probably exponential decay in race age), the priors (Gamma priors on worths are standard for a PL Gibbs sampler with latent exponential variables), and the numerical scores. The full text did not load (Project Euclid returned empty, Newcastle repository returned 403).

**Glickman & Hennessy (2015), JQAS 11(3):131–144, "A stochastic rank ordered logit model for rating multi-competitor games and sports"**
- Gives the ROL / Plackett–Luce definition that later F1 papers use: latent performance z_c ~ Gumbel(ϑ_c), and the ranking is the order of the z's — [van Kesteren & Bergkamp 2023, Appendix B](https://arxiv.org/abs/2203.08489). Applied by its authors to women's Alpine downhill skiing (from memory, not verified here).

**Budzinski & Feddersen (2020), "Measuring competitive balance in Formula One racing", in *Outcome Uncertainty in Sporting Events* (Edward Elgar)**
- A competitive-balance and economics study, not a prediction model. Cited as evidence that the car's influence on results is substantial — [van Kesteren & Bergkamp 2023](https://arxiv.org/abs/2203.08489). I did not open the chapter.

**van Kesteren & Bergkamp (2023), JQAS 19(4):273–293, DOI 10.1515/jqas-2022-0021; arXiv 2203.08489; code: Zenodo 10.5281/zenodo.7632045 / GitHub "vankesteren/f1model"**
- Data: Ergast, 2014–2021. 160 races, 51 drivers, 19 constructors, 3,267 rows. Wet/dry and street/permanent flags were scraped from Wikipedia and completed by hand (143 dry, 17 wet) — [arXiv PDF](https://arxiv.org/pdf/2203.08489)
- Model: y_r ~ RankOrderedLogit(ϑ_r), equivalent to z_c ~ Gumbel(ϑ_c) with y_r = rank(z_r). Competitor ability ϑ_c = θ_d + θ_ds + θ_t + θ_ts (driver, driver-season form, team, team-season form), each ~ N(0, σ²). There is no intercept, so θ is a log-odds of beating an average rival. For example, θ_d = 0.3 gives P(beat other) = 1/(1+e^−0.3) ≈ 0.57, an Elo-like scale. Extensions: θ_d = γ0d + γ1d·wet and θ_t = γ0t + γ1t·permanent — [arXiv PDF](https://arxiv.org/pdf/2203.08489)
- Estimation: Stan via brms with default priors. HMC with 8 chains × 1,250 draws after 1,000 warm-up; ESS > 2,500, R-hat < 1.01 — [arXiv PDF](https://arxiv.org/pdf/2203.08489)
- Model selection by PSIS-LOO ELPD: circuit −3992.29, basic −3993.36, circuit+weather −3993.66, weather −3995.55. All differences are within their SE, so they kept the basic model. Time-dynamics comparison (Appendix D): an autoregressive form (−3992.7) ≈ season random effects (−3993.8), both much better than a linear slope (−4042.9) — [arXiv PDF](https://arxiv.org/pdf/2203.08489)
- DNFs: 590 non-finisher rows removed, so the model is a ranking conditional on finishing. Appendix A sensitivity analysis: (1) rank DNFs by distance; (2) drop only car-related DNFs; (3) drop only driver-related DNFs; (4) drop all (the main analysis). Ergast has 51 non-finish status codes, which they mapped to driver-related vs car-related lists. Keeping DNFs shrinks every variance towards 0 (more noise) — [arXiv PDF](https://arxiv.org/pdf/2203.08489)
- Results: σ_constructor 1.63, σ_constructor-form 0.73, σ_driver 0.54, σ_driver-form 0.35. Constructor share of variance ≈ 88% (89% CI 0.775–0.945). Hamilton and Verstappen are the top drivers — [arXiv PDF](https://arxiv.org/pdf/2203.08489)
- Probabilistic outputs: a posterior predictive season simulation (finish positions mapped to 2021 points, with 89% CIs) — e.g. Verstappen 15.30 [12.32, 18.00] expected vs 18.00 observed points per race. The model underestimates the top and overestimates the bottom (shrinkage). Counterfactual: P(Hamilton in Alfa beats Räikkönen in Mercedes) = 0.36 — [arXiv PDF](https://arxiv.org/pdf/2203.08489)
- Limitations the authors state: "probably not suitable for prediction", because the season effects are unknown before a season starts. No team continuity (Toro Rosso → AlphaTauri counted as a new team). It cannot capture bimodal results (e.g. Vettel 2019). Only finished races are used, so the ratings exclude reliability. Grid position is ignored. They point to Henderson & Kirrane for forecasting — [arXiv PDF](https://arxiv.org/pdf/2203.08489)

**Ingram (2021), "A first model to rate Formula 1 drivers" (blog plus Stan code, repo "stan_f1")**
- ROL likelihood on finishers only, with θ = driver skill + car skill. Both follow random walks across seasons — [martiningram.github.io/f1-model](https://martiningram.github.io/f1-model)
- A separate DNF Bernoulli: logit p_DNF = intercept + driver risk (constant) + car risk (random walk across seasons). This is the joint "finish model + rank-given-finish" approach that van Kesteren & Bergkamp cite — [Ingram blog](https://martiningram.github.io/f1-model)
- Data: Ergast 2014 onward. No hold-out evaluation ("I haven't really tried to predict a hold-out set"). Outputs include expected points per race (Verstappen 14.54, Hamilton 14.18) and a season simulation (Hamilton ~24% to overturn a 14-point deficit). Limitations he lists: no track effects, no within-season skill change, no "first year in a car" effect, and the teammate signal dominates — [Ingram blog](https://martiningram.github.io/f1-model)

**Powell (2023), "Generalizing the Elo rating system for multiplayer games and races: why endurance is better than speed", JQAS (De Gruyter)**
- An Elo-style online update for a Plackett–Luce model. The new idea is to orient PL as a sequence of elimination rounds that pick the worst competitor first (exponential failure times, "endure-Elo"), instead of selection rounds that pick the best first (classical PL, "speed-Elo") — [arXiv PDF](https://www-users.york.ac.uk/~bp787/Generalizing_Elo_arxiv.pdf)
- Update rule: R_i ← R_i + k·(observed − expected), with fixed k = 0.36 for both systems. Ratings reset to 0 at the start of each season — [arXiv PDF](https://www-users.york.ac.uk/~bp787/Generalizing_Elo_arxiv.pdf)
- Evaluation: 873 races, 1970–2021, Ergast. Scored by log-likelihood of the winner expressed as a Kelly-betting log-wealth ratio. Quartiles of the probability given to the eventual winner: endure-Elo 0.046 / 0.155 / 0.286 vs speed-Elo 0.029 / 0.048 / 0.091. Total log-likelihood ratio 592; endure beats speed in 76.3% of races. Drivers only, with no separation of team effects — [arXiv PDF](https://www-users.york.ac.uk/~bp787/Generalizing_Elo_arxiv.pdf)

**Lindner, Almeida, Baştürk & Smeekes (Aug 2026), arXiv 2608.04629, "Drivers of Success: A Bayesian State-Space Model…" (Maastricht)**
- Data: hybrid era 2014–2021. Two outcomes are modelled jointly: standardized fastest qualifying lap times (Normal) and race rankings (partial ranking of finishers, Plackett–Luce) — [arXiv PDF](https://arxiv.org/pdf/2608.04629)
- Observation equations: qualifying μ^q_{d,t} = a_{d,t} + c_{k(d,t),t}. Race μ^r_{d,t} = β1·(a_{d,t} + c_{k,t}) + β2·g_{d,t}, where g is grid position demeaned within the race and the race utility carries Gumbel noise (PL likelihood when the scale is 1). States move as random walks at Grand Prix level: a_{d,t} = a_{d,t−1} + ε, ε ~ N(0, σ_a) (likewise for constructors). States are frozen when the driver or team does not take part. Sum-to-zero constraints within each GP identify the model — [arXiv PDF](https://arxiv.org/pdf/2608.04629)
- Estimation: NUTS/Stan with weakly informative, symmetric priors. A Kalman filter is not used because the partial-ranking likelihood is non-Gaussian — [arXiv PDF](https://arxiv.org/pdf/2608.04629)
- DNFs: excluded from the ranking likelihood (ranking conditional on finishing) — [arXiv PDF](https://arxiv.org/pdf/2608.04629)
- Findings: driver abilities are more stable; constructor abilities move more within and across seasons. Posterior predictive checks fit qualifying well. The race part "does not fully reproduce the sustained dominance" of Verstappen–Red Bull 2021 (it understates top-rank frequency). No out-of-sample forecast metrics reported — [arXiv PDF](https://arxiv.org/pdf/2608.04629)

**TUM FTM race simulation — Heilmeier, Graf, Lienkamp (ITSC 2018, DOI 10.1109/itsc.2018.8570012); Heilmeier, Graf, Betz, Lienkamp (2020), Applied Sciences 10(12):4229**
- A lap-by-lap simulator. Lap time = t_base + t_tire(age, compound) + t_fuel(mass) + t_car + t_driver + t_grid + pit in/out losses. Overtakes are decided from cumulative race times — [MDPI 2020](https://www.mdpi.com/2076-3417/10/12/4229/html)
- Probabilistic effects in the 2020 paper:
  - Per-lap Gaussian noise with a driver-specific σ (≈0.46 s for Hamilton/Vettel to 0.84 s for Kubica).
  - Start performance: a square-root reference curve plus a per-driver Gaussian deviation.
  - Pit-stop duration: a log-logistic (Fisk) distribution per team.
  - Accident probability (driver) and failure probability (team): Beta–Bernoulli Bayesian estimates, following Sulsters; e.g. team failure probability 0.041 (Mercedes) to 0.117 (McLaren) in 2019.
  - Safety car count per race: P(0, 1, 2, ≥3) = 0.455, 0.413, 0.099, 0.033 (2014–2019).
  - SC start segment, SC duration (3 laps 0.25, 4 laps 0.227), and VSC duration probabilities; P(VSC | failure) = 0.227.
  — [MDPI 2020](https://www.mdpi.com/2076-3417/10/12/4229/html)
- Monte Carlo: 10,000 races per evaluation, ~90–110 ms per race. Convergence for Hamilton's mean position: 2.115 ± 0.309 at 100 runs, 2.107 ± 0.029 at 10k, 2.107 ± 0.011 at 100k. Validation is mostly qualitative, plus FCY frequency matching (simulated 0-SC share 0.462 vs real 0.455) — [MDPI 2020](https://www.mdpi.com/2076-3417/10/12/4229/html)
- Data: Ergast 2014–2019 extended with accidents, failures, FCY phases and compounds (open: TUMFTM/f1-timing-database). Code open: TUMFTM/race-simulation. Stated limitations: depends heavily on parameterization, single-driver accidents only, no damaged cars — [MDPI 2020](https://www.mdpi.com/2076-3417/10/12/4229/html)
- Probability priors come from Sulsters' VU Amsterdam internship paper (2018). I did not open it — [VU paper link](https://vu-business-analytics.github.io/internship-office/papers/paper-sulsters.pdf)

**TUM "Virtual Strategy Engineer" — Heilmeier, Thomaser, Graf, Betz (2020), Applied Sciences 10(21):7805; Heilmeier PhD thesis TUM 2022**
- Two neural networks:
  - Pit decision: a feed-forward net (3×64) with a frozen body plus a single LSTM neuron over 4-lap sequences. Inputs: race progress, tyre age, position status, relative compound, remaining stops, FCY status, rival behaviour, track stress category.
  - Compound choice: a 1×32 multi-class net.
  — [MDPI 7805](https://www.mdpi.com/2076-3417/10/21/7805/htm)
- Training data: 2014–2019, 131,527 laps from 121 races. Only 3.1% of laps are pit laps, so they used class weights, stratified 10-fold CV and the F1 metric — [MDPI 7805](https://www.mdpi.com/2076-3417/10/21/7805/htm)
- Results: pit-decision F1 ≈ 0.35 for the feed-forward net and ≈ 0.59 for the hybrid. A pure RNN reached ≈ 0.9 but behaved erratically, so it was rejected. Compound accuracy ≈ 0.77. In 10k Monte Carlo runs of Austria 2019, Hamilton's mean position was 3.4 with the real strategy vs 2.9 with the VSE — [MDPI 7805](https://www.mdpi.com/2076-3417/10/21/7805/htm)
- Thesis and reinforcement-learning VSE chapter — [mediaTUM thesis PDF](https://mediatum.ub.tum.de/doc/1647512/1647512.pdf)

**Recent ML papers (2023–2026)**
- Krzysztoń & Smołka (2026), Journal of Computer Sciences Institute (JCSI) 38:81–86. Data: OpenF1 API, 2023–2024, 1,635 records, 15 features (grid, qualifying position, wins before, pit-stop count, average pit-stop duration, …). Model: ensemble of SVM + gradient boosting + RF tuned with Optuna. Target: 4 classes (win / P2–3 / P4–10 / P11–20). Results: macro-F1 77.83% ± 4.18%, accuracy 80.22% ± 4.69% on validation — [JCSI PDF](https://ph.pollub.pl/index.php/jcsi/article/download/8462/5371/41814)
- The same JCSI paper cites an earlier RF / GB / SVR study that reached a correlation of 0.883–0.903 with actual finishing position, and a logit/Poisson study that put the pole advantage at ≈2 places or ≈+10 pp win probability. I did not check those primary sources — [JCSI PDF, §2](https://ph.pollub.pl/index.php/jcsi/article/download/8462/5371/41814)
- Weissbock & Mills (Jul 2025), arXiv 2507.10966. About two decades of data, ~7,800 driver-weekends. Method: contingency coefficients and ordinal logistic regression. Finding: "qualifying performance is the strongest determinant of final race position", ahead of grid and practice. Numeric values not seen on the abstract page — [arXiv](https://arxiv.org/abs/2507.10966)
- LSTM next-lap-time prediction (IEEE, 2025): train 2021–2023, test 2024 — [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11427134/). Hybrid MLR + LSTM on residuals — [ResearchGate](https://www.researchgate.net/publication/379012640_Deep_Neural_Network-based_lap_time_forecasting_of_Formula_1_Racing). Metrics not verified.
- Explainable time-series prediction of tyre energy for race strategy (RNN / LSTM / GRU / TFT) — [arXiv 2501.04067](https://arxiv.org/pdf/2501.04067). Details not verified.
- Fieni et al. (ETH; v1 Dec 2025, v2 Oct 2026), arXiv 2512.21570. A mixed-integer nonlinear program (MINLP) optimizes energy allocation, tyre wear and pit timing, and an RL agent is benchmarked against it. The RL agent is about 5 s suboptimal over 1.5 h of racing — [arXiv](https://arxiv.org/abs/2512.21570)
- A preprints.org paper (April 2025) on ML for F1 outcomes cites placeholder-looking references ("Doe, 2019"). Treat it as low quality — [preprints.org](https://www.preprints.org/manuscript/202504.1471)

**Elo / TrueSkill applied to F1**
- FiveThirtyEight ran Elo for F1 drivers back to 1950. They had to tweak Elo for 20+ car fields, and a later version separated team factors — [FiveThirtyEight](https://fivethirtyeight.com/features/formula-one-racing); [FiveThirtyEight 2021](https://fivethirtyeight.com/features/in-formula-one-does-the-driver-or-car-matter-more)
- Hobby teammate-only Elo projects (qualifying and race head-to-head; DNF/DNS excluded from pairwise comparisons) — [matthewperron f1-elo](https://matthewperron.github.io/f1-elo)
- I found no peer-reviewed TrueSkill application to F1.

### Inferences
- Over time the field has moved from a Gaussian model on points or positions (Eichenberger → Phillips → Bell) to a Plackett–Luce / ROL likelihood on the whole order (Henderson & Kirrane, van Kesteren & Bergkamp, Ingram, Powell, Lindner). The ROL/PL form uses information below P6, and its parameters read as log-odds.
- Every paper treats DNFs one of three ways: drop them and model rank conditional on finishing, add a separate Bernoulli DNF model, or rank DNFs by distance. The project's logistic DNF plus ranking structure matches the "joint" option that Ingram uses and van Kesteren & Bergkamp recommend.

### Gaps
- Henderson & Kirrane: exact equations, weighting function and numerical scores (full text not retrievable).
- Phillips 2014 and Eichenberger & Stadelmann 2009: full equations (paywalled or not opened).
- I could not find a peer-reviewed paper that uses FastF1 telemetry for 2022+ ground-effect or 2026 data and reports Spearman, log-loss or Brier for full finishing-order forecasts.

## Q2. Data and period; what is modelled; how driver and car are separated; how uncertainty is quantified; reported accuracy

### Takeaway
All the rating models use Ergast-type results data. They separate driver from car with additive driver + team (+ season) effects, identified through teammates and driver moves. They quantify uncertainty with Bayesian posteriors. Out-of-sample accuracy is rarely reported. The best-documented forecasting evidence comes from Henderson & Kirrane (competitive with bookmakers), Powell (log-likelihood ratio 592 over 873 races), and the observation that the starting grid is a hard baseline to beat.

### Cited Findings
| Paper | Period | Target | Driver–car separation | Uncertainty | Accuracy reported |
|---|---|---|---|---|---|
| Eichenberger & Stadelmann 2009 | 1950–2006 | finishing position | driver dummies + constructor-year dummies (OLS) | SEs | none predictive — [RePEc](https://ideas.repec.org/a/eee/ecanpo/v39y2009i3p389-406.html) |
| Phillips 2014 | 1950–2013 | adjusted points | driver, team, competition effects | n/v | expert agreement only — [RePEc](https://ideas.repec.org/a/bpj/jqsprt/v10y2014i2p18n1.html) |
| Bell et al. 2016 | 1950–2014 | rankit(points) | cross-classified random effects: driver, team, team-year | MCMC credible intervals | in-sample champion correct >50%; 2015 out-of-sample poor — [WRRO](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf) |
| Henderson & Kirrane 2018 | 2010–2013 forecasts | full or truncated ranking (PL) | driver worths (no team split per abstract; n/v) | Gibbs posterior predictive | competitive with bookmaker odds — [Project Euclid](https://projecteuclid.org/journals/bayesian-analysis/volume-13/issue-2/A-Comparison-of-Truncated-and-Time-Weighted-PlackettLuce-Models-for/10.1214/17-BA1048.full) |
| van Kesteren & Bergkamp 2023 | 2014–2021 | ranking of finishers (ROL) | θ_d + θ_ds + θ_t + θ_ts | HMC posterior, 89% CI | LOO-ELPD ≈ −3993; PPC only — [arXiv](https://arxiv.org/pdf/2203.08489) |
| Ingram 2021 (blog) | 2014–2021 | ranking of finishers + DNF Bernoulli | driver + car random walks; DNF driver + car risk | Stan posterior | no hold-out — [blog](https://martiningram.github.io/f1-model) |
| Powell 2023 | 1970–2021 | winner (PL via Elo updates) | drivers only | point estimates | endure vs speed LLR 592; winner prob. median 0.155 vs 0.048 — [PDF](https://www-users.york.ac.uk/~bp787/Generalizing_Elo_arxiv.pdf) |
| Lindner et al. 2026 | 2014–2021 | quali time + race ranking | GP-level random-walk driver and constructor states | NUTS posterior | PPC only — [arXiv](https://arxiv.org/pdf/2608.04629) |
| Heilmeier et al. 2020 | 2014–2019 params | lap times → positions | t_car + t_driver additive in lap time | Monte Carlo distribution | FCY frequency match; convergence ±0.029 at 10k — [MDPI](https://www.mdpi.com/2076-3417/10/12/4229/html) |
| Krzysztoń & Smołka 2026 | 2023–2024 | 4-class finish band | features only | none | macro-F1 0.778, acc. 0.802 — [JCSI](https://ph.pollub.pl/index.php/jcsi/article/download/8462/5371/41814) |

- Grid baseline: a public GitHub backtest on held-out 2024–2025 found "finish = qualifying position" (MAE 3.08) and "finish = grid" (MAE 3.12) beat every ML model it tried. This is a hobby source, reported via search summary and not verified — [search result: GitHub F1 predictor repos](https://github.com/M1KE03/f1-predictor)

### Inferences
- The JCSI paper's features include pit-stop count and average pit-stop duration, which are only known after the race. That is target leakage, so its 80% accuracy should not be treated as a pre-race benchmark. This is my reading of the feature list in the PDF.
- The Spearman 0.61 / 0.64 / 0.70 numbers in the user's project have no direct published equivalent. The closest comparables are log-likelihood or LOO-ELPD (Bayesian papers), log-wealth vs bookmakers (Henderson & Kirrane, Powell), and grid-baseline MAE (hobby projects). Adding log-loss on winner/podium probabilities and a grid baseline would make the backtest comparable to the literature.

### Gaps
- No source reports Brier score or top-k hit rate for the Bayesian models. Henderson & Kirrane's numerical metrics were not retrieved.

## Q3. Which methods produce probabilistic forecasts of win/podium, and how?

### Takeaway
There are three mechanisms. (a) Analytic Plackett–Luce: P(win) = e^{θ_i} / Σ_j e^{θ_j}. Podium and full-order probabilities come from sequential choice or Gumbel-perturbation sampling. (b) Posterior predictive simulation: sample the parameters, then sample rankings (Bayesian ROL / PL / state-space). (c) Lap-by-lap Monte Carlo race simulation with explicit noise, DNF and safety-car processes (TUM).

### Cited Findings
- PL/ROL generative form: z_c ~ Gumbel(ϑ_c), y = rank(z). P(i beats j) = e^{θ_i} / (e^{θ_i} + e^{θ_j}) — [van Kesteren & Bergkamp 2023, eq. 6 and Appendix B](https://arxiv.org/pdf/2203.08489)
- Posterior predictive season simulation → expected points with 89% CI — [van Kesteren & Bergkamp 2023, Table 2](https://arxiv.org/pdf/2203.08489). Season-title probability by simulation — [Ingram 2021](https://martiningram.github.io/f1-model)
- Bayesian PL forecasting with a Gibbs sampler and predictive simulation, compared with bookmaker-implied probabilities — [Henderson & Kirrane 2018](https://projecteuclid.org/journals/bayesian-analysis/volume-13/issue-2/A-Comparison-of-Truncated-and-Time-Weighted-PlackettLuce-Models-for/10.1214/17-BA1048.full)
- Online Elo-PL winner probabilities. The elimination ("endure") orientation gives sharper and better-calibrated winner probabilities than the standard selection orientation — [Powell 2023](https://www-users.york.ac.uk/~bp787/Generalizing_Elo_arxiv.pdf)
- Monte Carlo race simulation: 10k runs give a distribution of finishing positions, including SC/VSC, accident and failure draws — [Heilmeier et al. 2020](https://www.mdpi.com/2076-3417/10/12/4229/html)
- Race conditional on grid (β2·grid), so post-qualifying forecasts come from the same latent states — [Lindner et al. 2026](https://arxiv.org/pdf/2608.04629)

### Inferences
- The user's Monte Carlo with Gaussian noise added to a score is a Thurstone-type model. Switching to Gumbel noise with unit scale on a calibrated log-worth turns the simulation into exact Plackett–Luce sampling. Win probabilities then have a closed form (softmax), which allows direct log-loss checks and a fast cross-check of the simulation.
- Both Bayesian ROL papers (van Kesteren & Bergkamp; Lindner) report that PL under-represents sustained dominance at the top. A per-driver noise scale (as in TUM's driver-specific σ), a temperature on the softmax, or the endure-oriented PL (Powell) could fix this, and each should be checked by calibration of P(win).

### Gaps
- I found no published calibration study (reliability diagrams) for F1 win probabilities.

## Q4. Known limitations, and ideas that could improve the user's model

### Takeaway
The recurring limitations are: car–driver confounding (identified only through teammates and moves), year/regulation effects that are unknown before a season, DNF handling, team rebrands, few wet races, and shrinkage that under-predicts dominance. All of these matter for a 2026–2027 new-regulation forecast.

### Cited Findings
- Car dominates: 86% of variance (Bell 1979–2014) and 88% (van Kesteren & Bergkamp 2014–2021). Constructor abilities also change more within a season than driver abilities — [WRRO](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf); [arXiv 2203.08489](https://arxiv.org/pdf/2203.08489); [arXiv 2608.04629](https://arxiv.org/pdf/2608.04629)
- Season effects are unknown before the season, so the model is "probably not suitable for prediction". Out-of-sample 2015 prediction from 2014 was poor — [arXiv 2203.08489](https://arxiv.org/pdf/2203.08489); [WRRO](https://eprints.whiterose.ac.uk/id/eprint/96995/14/WRRO_96995.pdf)
- Team continuity across rebrands is not handled, which inflates uncertainty (AlphaTauri) — [arXiv 2203.08489](https://arxiv.org/pdf/2203.08489)
- Teammate-driven identification: a weak teammate can inflate a driver's rating (Verstappen example). Single-teammate drivers propagate errors (Räikkönen → Giovinazzi) — [Ingram](https://martiningram.github.io/f1-model); [arXiv 2203.08489](https://arxiv.org/pdf/2203.08489)
- DNF classification is ambiguous: 51 Ergast status codes, some like "Damage" or "Technical" with unclear blame — [arXiv 2203.08489, Appendix A](https://arxiv.org/pdf/2203.08489)
- Small samples: only 17 wet races in 2014–2021, and the wet/circuit effects were not significant by LOO — [arXiv 2203.08489](https://arxiv.org/pdf/2203.08489)
- Simulator results depend heavily on parameterization. The VSE was trained on mixed regulation eras, so it cannot learn situation-ideal responses — [MDPI 4229](https://www.mdpi.com/2076-3417/10/12/4229/html); [MDPI 7805](https://www.mdpi.com/2076-3417/10/21/7805/htm)
- Time weighting helps forecasting (down-weight old races) — [Henderson & Kirrane](https://projecteuclid.org/journals/bayesian-analysis/volume-13/issue-2/A-Comparison-of-Truncated-and-Time-Weighted-PlackettLuce-Models-for/10.1214/17-BA1048.full)

### Inferences (ideas for the user's project: LambdaRank + XGBoost + logistic DNF + Gaussian Monte Carlo; Spearman 0.61 / 0.64 / 0.70)
1. **PL-consistent simulation:** convert the ranker scores to log-worths through a single fitted temperature (minimize winner/podium log-loss on the backtest), then simulate with Gumbel noise. This gives a closed-form P(win) to compare against simulation. Also try Powell's endure orientation (eliminate the worst first), which he found sharper for winner probabilities.
2. **Explicit driver vs constructor components:** add out-of-fold features or a prior from a hierarchical ROL (θ_d + θ_t + form terms, as in van Kesteren & Bergkamp, Stan code available). Use partial pooling and team-continuity mapping (Toro Rosso → AlphaTauri → RB; Sauber → Audi). This matters most at the pre-weekend checkpoint, where car effects dominate and 2026 new-regulation car effects are uncertain.
3. **Dynamic states at GP level:** random-walk driver and constructor states updated every race (Lindner) instead of fixed season effects. This fits the project's EWMA form; the decay or innovation variance should be tuned by forecast log-loss, as Henderson & Kirrane do.
4. **Joint qualifying + race:** Lindner uses standardized qualifying times as a second observation of the same latent states and models the race conditional on grid with a learned β2. This maps onto the after-practice and after-qualifying checkpoints. Grid enters as a separate coefficient, not just as a feature.
5. **DNF model split:** Ingram uses driver risk (stable) plus car risk (random walk). TUM uses Beta–Bernoulli shrinkage (accident = driver, failure = team). Apply van Kesteren & Bergkamp's driver-vs-car DNF status mapping when building labels.
6. **Race-day stochastic events for the after-qualifying simulation:** TUM's empirical SC count (0/1/2/≥3 = 0.455 / 0.413 / 0.099 / 0.033), per-team pit-stop duration (Fisk distribution), start-performance deviations, and driver-specific lap-time σ. These values should be refreshed for the ground-effect and 2026 eras rather than reused.
7. **Evaluation aligned with the literature:** report winner/podium log-loss and Brier, LOO or rolling-origin log-likelihood, Kelly-style log-wealth vs bookmaker-implied odds (if odds are obtainable), and a grid/qualifying-order baseline (hobby evidence says it is hard to beat after qualifying).
8. **Leakage check:** the JCSI example shows that post-race features (pit-stop counts or durations) are easy to leak in by mistake. Audit features for every checkpoint.

### Gaps
- None of the academic models covers 2022+ ground-effect or 2026 power-unit/active-aero data, so it is unknown how well their variance shares (86–88% car) carry over to the current era.
- Whether bookmaker odds are a usable public benchmark for 2026–2027 was not researched here.
