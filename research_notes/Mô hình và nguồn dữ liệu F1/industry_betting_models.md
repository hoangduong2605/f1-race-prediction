# Industry, broadcaster and betting-market models for F1 results and in-race probabilities (to 2026)

Scope note: notes compiled 2026-12-24 from web searches and page fetches. Some AWS/F1 pages would not render for the fetch tool. For those, the claim is cited to the search-result snippet and marked "(snippet)". Vendor and marketing claims are marked as such.

## 1. AWS "F1 Insights" (2018–2026): what each insight computes and how

### Takeaway
AWS publicly documents the technical details of only a few insights. These are mainly the Pit Strategy Battle (XGBoost trained in SageMaker on historical timing, tyre and weather data, served from Lambda in under 500 ms), the Track Pulse story engine (rule/threshold-based, not ML) and Fastest Driver (Massey-method teammate comparison). I found no AWS or F1 document describing a race "Win Probability" model. The probabilities F1 has shown on screen are pairwise: overtake probability and Pit Strategy Battle. Every other insight is described only at marketing level, with no accuracy figures published.

### Cited Findings
**Overall platform**
- F1 Insights are built by the Amazon ML Solutions Lab and AWS Professional Services. The cited figures are "300 sensors on each race car generating 1.1M data points per second", and ML models are "created in Amazon SageMaker and hosted on AWS Lambda" so that F1 "can predict the outcome of an overtake or pit stop battle" — [AWS ML Blog, Figdor & Syschikov, 8 Jul 2020](https://aws.amazon.com/blogs/machine-learning/accelerating-innovation-how-serverless-machine-learning-on-aws-powers-f1-insights/)
- AWS says the insights combine "70 years of historical race data" with live car and sensor data (marketing) — [AWS F1 page](https://aws.amazon.com/f1/) (snippet); [About Amazon EU](https://www.aboutamazon.eu/news/aws/insights-powered-by-aws-help-to-improve-formula-1-viewing-experience)

**Overtake probability (first ML graphic, announced re:Invent 2018 for the 2019 season)**
- Ross Brawn unveiled three graphics for 2019 at AWS re:Invent 2018. One was an "overtaking probability" for two drivers battling. Live timing and tyre data are compared against historical data and fed to an ML model that outputs a score. Below 50% means the chaser is predicted to stay behind; above 50% means the chaser is predicted to be ahead — [Motorsport.com, "The conflicts at the heart of F1's TV graphics push"](https://au.motorsport.com/f1/news/conflicts-f1-tv-graphics-push-aws/6571891/) (snippet); [RaceFans](https://www.racefans.net/?p=382690) (snippet)

**Pit Strategy Battle (debut 17 Mar 2019, Australian GP)** — the best-documented insight
- Purpose: real-time undercut/overcut prediction between two rival drivers. It shows their current positions, the "predicted gap after their respective pit stops, and the percentage chance of an overtake" — [AWS ML Blog 2020](https://aws.amazon.com/blogs/machine-learning/accelerating-innovation-how-serverless-machine-learning-on-aws-powers-f1-insights/); [DEV Community summary](https://dev.to/aws-builders/how-formula-1-insights-are-powered-by-aws-3ndb)
- Data and EDA: SageMaker notebooks were used on "timing, tire, and weather data uploaded to Amazon S3". The team "endlessly replayed races to see what historical features we could extract … and how to extract those features during a live race" — [AWS ML Blog 2020](https://aws.amazon.com/blogs/machine-learning/accelerating-innovation-how-serverless-machine-learning-on-aws-powers-f1-insights/)
- Model: the SageMaker built-in XGBoost (gradient-boosted trees), trained on historical race data with SageMaker training jobs. The model was converted "into a smaller and higher performing format using an additional open-source package". Inference runs in-process inside the Lambda function rather than on a SageMaker endpoint — same source
- KPIs: a "business KPI" (e.g. the percentage of predictions within a certain boundary) and a "technical KPI" (e.g. RMSE). No actual values were published — same source
- Architecture: track signal → F1 infrastructure → API Gateway → Lambda (race logic). Race state, timing, monitored strategies and ML features are kept in DynamoDB. A single message never triggers a prediction on its own; the race state is evaluated first. Required end-to-end latency was under 500 ms — same source
- Showcase: the 2019 Bahrain GP Hamilton-vs-Vettel undercut, lap 14 — same source

**Battle Forecast / Overtake Difficulty**
- Uses "track history and projected driver pace" to predict how many laps until the chaser is within "striking distance" of the car ahead. It then shows an "overtake difficulty" rating for the likelihood that the chase ends in a successful overtake — [DEV Community](https://dev.to/aws-builders/how-formula-1-insights-are-powered-by-aws-3ndb); [AWS F1 page](https://aws.amazon.com/sports/f1/) (snippet)
- Third-party claim (unverified): lap-time data is fed into a SageMaker algorithm, with on-track history between the two drivers, overall car performance and tyre-condition telemetry also accounted for — [Uriel Bitton Substack](https://urielbitton.substack.com/p/how-formula-1-uses-aws-sagemaker) (snippet; secondary blog)

**Pit Window / Predicted Pit Stop Strategy**
- Pit Window estimates the window from tyre compound, lap times and the spread of cars. It accounts for safety cars, yellow flags and other teams' strategies — [DEV Community](https://dev.to/aws-builders/how-formula-1-insights-are-powered-by-aws-3ndb)
- Predicted Pit Stop Strategy computes a predicted strategy from historical data during the formation lap and shows when a driver should make the next stop — same source

**Tyre Performance (debut 2019 Japanese GP; originally "tyre condition")**
- Uses car speed, longitudinal and lateral acceleration and gyro data to estimate, per corner, how much of a tyre's useful life has been used — [DEV Community](https://dev.to/aws-builders/how-formula-1-insights-are-powered-by-aws-3ndb); [F1.com video explainer](https://formula1.com/en/video/the-new-tyre-performance-tv-graphic-explained.1687513117162892136)
- Pirelli (Mario Isola) called it potentially "misleading" and said Pirelli was not involved. F1 said it used publicly available data, not Pirelli data, and renamed the graphic from "tyre condition" to "tyre performance". Critics noted that a percentage of "tyre performance" is ill-defined — [GrandPrix.com, 26 Oct 2019](https://www.grandprix.com/news/pirelli-criticises-f1-over-new-tyre-wear-graphic.html); [Autosport](https://www.autosport.com/f1/news/146822/misleading-f1-tv-tyre-graphic-will-be-improved); [Autosport feature](https://www.autosport.com/f1/feature/9696/why-f1-misleading-tyre-graphic-is-better-than-you-think)

**Car Performance Scores (debut 2020 Austrian GP, one of six new 2020 graphics)**
- Breaks car performance into low-speed cornering, high-speed cornering, straight-line speed and car balance (oversteer/understeer). Presented by Rob Smedley on F1.com — [F1.com, Rob Smedley on Car Performance Scores](https://www.formula1.com/en/latest/article.rob-smedley-on-car-performance-scores-and-the-data-behind-the-latest-f1.5QoyFi4KL63EULKM4u5mGL.html) (snippet); [AWS F1 page](https://aws.amazon.com/sports/f1/) (snippet)

**Driver Performance / Driver Season Performance**
- Driver Performance compares the tyre forces a driver generates during a lap with the car's maximum capability (acceleration, braking and cornering). It shows who is "pushing their car to the absolute limit" — [DEV Community](https://dev.to/aws-builders/how-formula-1-insights-are-powered-by-aws-3ndb); [AWS F1 page](https://aws.amazon.com/f1/) (snippet)
- Driver Season Performance scores each driver from 0 to 10 on seven metrics: Qualifying Pace, Race Starts, Race Lap 1, Race Pace, Tyre Management, Driver Pit Stop Skill and Overtaking. It adjusts for car, tyre, traffic and fuel effects — [DEV Community](https://dev.to/aws-builders/how-formula-1-insights-are-powered-by-aws-3ndb); [Analytics India Mag](https://analyticsindiamag.com/ai-news-updates/formula-1-and-aws-use-70-years-of-historical-race-data-for-new-driver-performance-stats) (snippet)

**Fastest Driver (2020, F1's 70th anniversary)**
- Ranks drivers on qualifying lap times from F1's Historic Data Repository since 1983, relative to teammates. The core is Massey's method: each rating reflects the average lap-time difference to teammates, with network effects through shared teammates. It filters outliers such as crashes, car failures, changing weather within a session and age effects. The published result put Senna first, Schumacher second and Hamilton third — [AWS ML Blog, "The fastest driver in Formula 1"](https://aws.amazon.com/blogs/machine-learning/the-fastest-driver-in-formula-1); [F1.com](https://www.formula1.com/en/latest/article.hamilton-schumacher-senna-machine-learning-reveals-the-fastest-f1-driver-of.3DwwPLW4glCmlunjciH1Cz.html); [ESPN](https://www.espn.com/f1/story/_/id/29685874/crossDomain)
- No independent validation was found. The sources are F1/AWS promotional — same sources

**Other named graphics** (only marketing-level descriptions found)
- Braking Performance (braking points, entry speeds, max g) and Corner Analysis (braking, turn-in, mid-corner and exit phases from telemetry) — [DEV Community](https://dev.to/aws-builders/how-formula-1-insights-are-powered-by-aws-3ndb)
- Track Dominance (where on track each driver is faster) and Alternative Strategy (how a race "may have panned out" with different strategic decisions) — [AWS F1 page](https://aws.amazon.com/sports/f1/) (snippet)
- "Close to the Wall" was announced as a new insight — [F1.com](https://www.formula1.com/en/latest/article.watch-introducing-close-to-the-wall-a-brand-new-f1-insight-powered-by-aws.1ha0rgsyPtJ8croe2HzsCJ.html) (title only; not fetched)

**Track Pulse (production tool from 2021/22; broadcaster rollout from 2025)**
- A serverless system that monitors pace changes, fastest laps and sectors, long tyre stints and weather shifts, and pushes "stories" to the F1 production team. Pipeline: track → F1 Media & Technology Centre → data hub → websocket → data provider on ECS Fargate → DynamoDB and SQS FIFO queue → Python async "story generator" → DynamoDB Streams → AppSync GraphQL subscriptions → web UI — [AWS M&E Blog, Haschemi, Descreux & Zollikofer, 25 Sep 2025](https://aws.amazon.com/blogs/media/real-time-storytelling-the-aws-architecture-behind-formula-1-track-pulse/)
- Story logic is a rule engine: "threshold-based rules for lap time improvements", contextual analysis for championship implications and priority scoring by race position, standings and strategic significance. Example: "Catch" stories fire when one driver is steadily gaining on another, and "Big Catch" when closing rapidly. The post does not describe ML in the story generator — same source
- Origin: an AWS team shadowed the F1 broadcast team at the 2022 Belgian GP. Broadcast partners got access in 2025, with F1 TV planned — [AWS M&E Blog](https://aws.amazon.com/blogs/media/f1-revs-up-race-day-broadcasts-with-real-time-data-storytelling) (snippet). A Sports Illustrated piece instead dates the idea to 2021 — [SI](https://www.si.com/onsi/f1/every-formula-1-race-has-a-story-heres-how-aws-helps-tell-it) (snippet; conflicting date)

**Strategy Insight (2026, launched at the Hungarian GP)**
- Sits on top of Track Pulse. Track Pulse flags that something is a story; Strategy Insight "builds the sentence and context". Inputs are live timing, telemetry and historical race data. It considers tyre degradation, traffic, weather, gap to leader and current track action. It explains strategic calls in plain language, such as a possible undercut, and indicates what is likely given the data rather than forecasting team decisions. Ruth Buscombe is the AWS technical advisor. The SI article does not mention win probability or generative AI — [SI, 3 Aug 2026](https://www.si.com/onsi/f1/news/aws-chips-away-at-the-black-box-of-f1-data-with-strategy-insight); [F1.com announcement](https://www.formula1.com/en/latest/article/f1-to-launch-new-strategy-insight-graphic-powered-by-aws-at-hungarian-grand-prix.3h211Yy2IaW04biHGRY4EM.3h211Yy2IaW04biHGRY4EM.3h211Yy2IaW04biHGRY4EM) (title only)

**Win probability**
- Motor Sport magazine (2021) observed that indicating who will win from pre-race simulations "would take the air of uncertainty out of a Sunday afternoon". This suggests F1 deliberately avoided a race-win graphic. The article does not confirm a policy — [Motor Sport, "Formula 1's TV graphic balancing act"](https://www.motorsportmagazine.com/articles/single-seaters/f1/formula-1s-tv-graphic-balancing-act) (snippet)

### Inferences
- The only AWS F1 prediction stack with published technical detail is closely analogous to the user's project: gradient-boosted trees on historical timing, tyre and weather data, with features reconstructed live from race state. AWS frames it as a regression (gap after stops, RMSE) plus an overtake probability. A useful design detail for the user is that AWS framed the problem pairwise (chaser vs. leader) rather than as a full-field ranking.
- The absence of a published "win probability" model or any calibration figures means AWS cannot serve as an accuracy benchmark. Betting markets are the only external benchmark with public numbers.
- The Tyre Performance controversy shows that a graphic based on public data with no tyre-supplier input can be publicly disputed. The user's tyre-degradation features carry the same "public data only" limitation.

### Gaps
- No AWS or F1 document found for a race "Win Probability", "Predicted Pace" or "Qualifying Pace" insight. These names could not be verified as official graphics.
- No published accuracy, calibration or Brier/RMSE numbers for any AWS insight.
- The AWS re:Invent session transcripts were not retrieved, so model details such as Battle Forecast features remain secondary-sourced.
- The exact algorithm and data behind Alternative Strategy, Car Performance Scores and Driver Season Performance are not public in the sources found.

## 2. Team-side race strategy simulators (Monte Carlo), as publicly described

### Takeaway
Teams publicly describe probabilistic race simulation at very large scale: Red Bull/Oracle say "over a billion" simulations, and McLaren is quoted at about 300 million per race. These simulations are updated through the weekend after practice and qualifying. The internal models (tyre-degradation curves, safety-car hazard, traffic and overtaking models) are not published. All figures come from vendor or sponsor marketing.

### Cited Findings
- Oracle Red Bull Racing strategist Hannah Schmitz describes Monte Carlo as using randomness to produce "a massive set of possible outcomes … and the probability of each outcome occurring". A pre-race preview report covers all potential strategies. Moving to Oracle Cloud allowed 25% more simulations during a race, and the team claims "over a billion" race strategy simulations (vendor claim) — [Oracle blog, Red Bull simulations](https://blogs.oracle.com/cloud-infrastructure/post/oracle-red-bull-racing-increases-simulations-and-sharpens-decision-making-on-the-track-with-oracle-cloud-infrastructure); [Oracle Connect, "Oracle Red Bull Racing turns data into decisions"](https://blogs.oracle.com/connect/post/oracle-red-bull-racing-turns-data-into-decisions) (snippets)
- Oracle's reference architecture for motorsport strategy names random variables such as crashes, car performance, pit-stop execution risk and safety cars — [Oracle, "Modernize your motor sport race strategy on OCI"](https://blogs.oracle.com/cloud-infrastructure/post/modernize-your-motor-sport-race-strategy-on-oracle-cloud-infrastructure) (snippet)
- FIA rules limit trackside modelling and simulation time (from 2022), which pushes simulation workloads off-site to the cloud — [Oracle blog](https://blogs.oracle.com/cloud-infrastructure/post/oracle-red-bull-racing-increases-simulations-and-sharpens-decision-making-on-the-track-with-oracle-cloud-infrastructure) (snippet)
- McLaren: the interviewer states that "McLaren Racing runs close to 300 million race simulations prior to a race". Neither driver confirms the number. Norris says the team uses track, weather forecast and tyre data "to generate predictions for tire strategies, lap times", and that these "are constantly being updated … after practices, qualifying results, and through into Sunday" — [Google Cloud Transform, 4 Dec 2024](https://cloud.google.com/transform/lando-norris-oscar-piastri-mclaren-ai-data-analytics-interview)
- Deloitte's McLaren case study describes simulation as probabilistic rather than deterministic, augmenting human decisions "at the highest point of knowledge" — [Deloitte case study](https://www.deloitte.com/us/en/what-we-do/case-studies/back-to-back-formula-1-constructors-championships-are-won-with-split-second-decisions.html) (snippet)
- McLaren Applied now trades as Motion Applied. Its ATLAS is the telemetry/data-visualisation software used "from Formula 1 through to endurance racing", shown in a team strategy room. A 2026 alliance with AIPEX Racing adds AI algorithms to ATLAS — [Motion Applied news](https://motionapplied.com/news/aipex_racing_strategic_alliance)
- Historical: McLaren Applied Technologies and SmithBayes adapted race-strategy software for boardrooms, "using Bayesian probability to calculate the best strategy" — [Autosport](https://www.autosport.com/f1/news/54886/mclaren-to-sell-business-software) (snippet)
- Academic analogue: a Politecnico di Torino thesis on 2024 strategy uses a Monte Carlo framework with more than 10,000 replications (student work, not a team system) — [PoliTo thesis](https://webthesis.biblio.polito.it/41015/1/tesi.pdf) (snippet)

### Inferences
- The teams' "updated after practice and qualifying" workflow matches the user's three-checkpoint design (pre-weekend, post-practice, post-qualifying).
- Teams simulate strategy-conditional outcomes for their own car. A public forecaster simulates the full field without team-internal tyre and fuel data, so some predictive gap to the teams is unavoidable.

### Gaps
- No public technical description of Mercedes' strategy tooling was found.
- No published structure for any team's race simulator (lap-time model form, SC hazard rates, overtaking model).
- The simulation counts (300M, >1B) are unaudited marketing figures.

## 3. Betting markets: pricing, implied probability, overround removal, calibration, prediction markets, and how to get historical odds

### Takeaway
I found no peer-reviewed study that tests the efficiency or calibration of F1 betting markets specifically. The general sports-betting literature finds a favourite-longshot bias, stronger in bookmaker markets, and recommends Shin- or power-style de-margining over simple normalisation. F1 winner markets now trade on Polymarket (about $1.1M on the 2025 British GP) and on Kalshi. Practical historical sources are OddsPortal (scraping is restricted by its ToS), Betfair Historic Data (purchase required, motor-racing coverage unconfirmed) and the prediction-market pages.

### Cited Findings
**How odds become probabilities / overround removal**
- The R package `implied` implements methods 'basic' (normalisation), 'shin', 'bb', 'wpo', 'or', 'power' (also called logarithmic) and 'additive', plus 'jsd'. Some of these methods "also adjust for favorite-longshot bias". 'wpo', 'or' and 'power' come from Joseph Buchdahl's "Wisdom of the Crowd" document. The default 'basic' method "tends to be the least accurate" — [CRAN implied vignette](https://search.r-project.org/CRAN/packages/implied/vignettes/introduction.html); [implied reference manual](https://search.r-project.org/CRAN/refmans/implied/html/implied_probabilities.html)
- The Python package `shin` (mberk) implements Shin's method for many-outcome markets. The author says Shin probabilities "have been shown to be more accurate than dividing the inverse odds by the booksum". It requires Python ≥3.9 and returns a dict of probabilities in the current API — [GitHub mberk/shin](https://www.github.com/mberk/shin)
- Shin's model rests on bookmakers' theory of optimal odds-setting under insider trading — [Trinity College Dublin working paper, "Optimal Determination of Bookmakers' Betting Odds"](https://www.maths.tcd.ie/~pwaldron/pdf/tp969.pdf) (snippet)

**Favourite-longshot bias (general, not F1-specific)**
- Bettors overvalue longshots. Losing around 5% betting favourites versus about 40% on longshots is "not uncommon" — [Wikipedia: Favourite-longshot bias](https://en.wikipedia.org/wiki/Favourite-longshot_bias) (snippet)
- The bias is more severe and persistent in bookmaker markets than in pari-mutuel markets — [Literature review, "Are Sports Bettors Biased toward Longshots, Favorites, or Both?"](https://www.researchgate.net/publication/348438612_Are_Sports_Bettors_Biased_toward_Longshots_Favorites_or_Both_A_Literature_Review) (snippet)
- Testing method matters: the inverse-odds efficiency test is biased toward accepting efficiency even when a favourite-longshot bias exists, while the normalised-probability method is sound — [MPRA 121382](https://mpra.ub.uni-muenchen.de/121382/1/MPRA_paper_121382.pdf) (snippet)
- Related: [Whelan, Risk Aversion and FLB in fixed-odds betting (Economica)](https://www.karlwhelan.com/Papers/EconomicaFinal.pdf); [Green, Lee & Rothschild, "The Favorite-Longshot Midas"](https://jacobslevycenter.wharton.upenn.edu/wp-content/uploads/2018/08/The-Favorite-Longshot-Midas.pdf) (not F1)

**F1-specific evidence**
- A driver-speed paper ("time-rank duality") notes that its model can be calibrated "via bookmakers' odds". It uses odds as an input, not as an efficiency test — [ResearchGate, Faster identification of faster F1 drivers](https://www.researchgate.net/publication/379201665_Faster_identification_of_faster_Formula_1_drivers_via_time-rank_duality) (snippet)
- GrandPrix247 (13 Aug 2025) claims bookmakers use ML on historical results, telemetry, weather and sentiment, and that odds are best calibrated for front-runners. These claims are unsourced. Its headline "+34.69% vs −35.17% ROI" from calibration-based model selection is unattributed — [GrandPrix247](https://grandprix247.com/2025/08/13/the-algorithmic-race-how-f1-betting-markets-predict-championship-outcomes)
- Those exact ROI figures come from an NBA study: Walsh & Joshi (2024), "Machine learning for sports betting: Should model selection be based on accuracy or calibration?", Machine Learning with Applications. The GrandPrix247 article therefore appears to recycle non-F1 results — [Univ. of Bath research portal](https://researchportal.bath.ac.uk/en/publications/machine-learning-for-sports-betting-should-model-selection-be-bas/); [arXiv 2303.06021 via dblp](https://dblp.uni-trier.de/rec/journals/corr/abs-2303-06021.html)

**Prediction markets**
- Polymarket ran a "F1 British Grand Prix Winner" market with about $1.1M total volume since its launch on 30 Jun 2025 (page snapshot) — [Polymarket](https://polymarket.com/event/f1-british-grand-prix-winner)
- Kalshi lists per-race F1 winner markets (ticker family KXF1RACE, e.g. Belgian GP 2026) and an F1 motorsport category. Snapshot volumes for some 2026 markets were around $10–11k — [Kalshi KXF1RACE-BELGP26](https://kalshi.com/markets/kxf1race/f1-race/kxf1race-belgp26); [Kalshi F1 category](https://kalshi.com/category/sports/motorsport/f1/games)
- Sports were 80% of Kalshi volume and 39% of Polymarket volume since July 2024 — [Pew Research](https://www.pewresearch.org/?p=306935) (snippet)
- Media compare prediction-market prices with LLM outputs. Example: Oddsshopper set Kalshi against ChatGPT (GPT-5.5) and Gemini 3.1 Pro for the 2026 title — [Oddsshopper](https://www.oddsshopper.com/articles/prediction-markets/f1-2026-champion-model-verdict) (snippet)

**Historical odds sources and terms**
- Betfair Historic Data sells time-stamped Exchange data to registered Betfair customers. Even the free tier must be "purchased" at £0. Tiers are Basic, Advanced and Pro, delivered as TAR/JSON stream files. A free CSV-style summary dataset offers matched prices, volume, BSP and winner. Listed coverage is racing, soccer, tennis, cricket, golf and "other sport", and motor racing is not explicitly named — [Betfair Data Scientists: Historical Data Sources](https://betfair-datascientists.github.io/modelling/dataSources); [Using the Historic Data site](https://betfair-datascientists.github.io/data/usingHistoricDataSite)
- OddsPortal has open-source scrapers (OddsHarvester CLI, scrapeOP), but these examples are football-focused and none confirmed for F1. One source states OddsPortal's Terms of Service restrict commercial reuse — [OddsHarvester GitHub](https://github.com/jordantete/OddsHarvester); [PyPI oddsharvester](https://pypi.org/project/oddsharvester/); [ScrapeHero OddsPortal guide](https://www.scrapehero.com/scraping-odds-portal/) (snippets)

### Inferences
- For the user's project, the cleanest benchmark is closing pre-race winner and podium odds, de-margined with Shin or power and compared on log-loss/Brier per checkpoint. The post-qualifying checkpoint is closest to closing odds. Simple normalisation would bias the benchmark because it ignores the favourite-longshot bias.
- Using odds as a feature risks leakage unless the odds timestamp is earlier than each checkpoint's cutoff. Odds before FP1, after FP2 and after qualifying would be needed separately, which requires time-stamped data (Betfair stream files or prediction-market price histories).
- Prediction-market prices are an attractive, transparent benchmark for 2025–2026, but liquidity per race is thin (about $10k on many Kalshi races), so prices may be noisy.
- Do not cite the GrandPrix247 ROI claim as F1 evidence.

### Gaps
- No peer-reviewed F1-specific calibration or efficiency study was found.
- No figure was found for how often the F1 bookmaker favourite wins.
- Pinnacle and bet365 F1 margins and pricing methodology were not found.
- Polymarket and Kalshi API price-history access and ToS for F1 were not verified in this session.
- Whether Betfair Historic Data includes Motor Sport/F1 markets was not confirmed.
- OddsPortal ToS text was not read directly.

## 4. Other public forecasters (rating blogs, data journalism, apps, LLM predictions)

### Takeaway
The most rigorous public non-commercial model found is f1metrics. It is a sigmoid-linked additive driver + team-season + age + experience model of points-scoring rate, with non-driver DNFs excluded. It reports no formal predictive accuracy. Media "AI predictions" in 2025–26 are mostly one-off prompts to ChatGPT, Gemini and others, with no methodology.

### Cited Findings
- f1metrics (anonymous author; "Mathematical and statistical insights into Formula 1") revised its model in Sept 2019 and has not been updated since about Sept 2020. Its posts include an all-time top 100, preseason analysis from testing data and "historical hypotheticals" simulations — [f1metrics home](https://f1metrics.wordpress.com/)
- f1metrics model: Performance = Driver + Team + Season + Age + Experience + Customer + variation, and Scoring rate = S(Performance), where S is a sigmoid. The dependent variable is a normalised 0–10 points-per-race scale over "counting races", which exclude non-driver DNFs. Points extend below 10th place with exponential decay (a factor of 10 every 7 places). Each driver's best and worst result per season is weighted at 50%. The age curve plateaus around ages 26–35. Validation is qualitative only, with no formal accuracy metric — [f1metrics, "A new f1metrics model", 10 Sep 2019](https://f1metrics.wordpress.com/2019/09/10/a-new-f1metrics-model/)
- Martin Ingram fits a rank-ordered logit where each driver's rating is a driver-skill term plus a car-skill term, with DNFs modelled separately (Bernoulli) — [martiningram.github.io/f1-model](https://martiningram.github.io/f1-model)
- An arXiv paper (2025) decomposes driver and constructor effects with linear modelling and gives ratings with uncertainty — [arXiv 2508.00200](https://arxiv.org/pdf/2508.00200)
- The open-source jperod/f1-forecast outputs win, podium and points probabilities and evaluates them against results — [GitHub jperod/f1-forecast](https://github.com/jperod/f1-forecast) (snippet)
- LLM predictions in media:
  - TechRadar's 2026 preview polled bookmakers, experts and ChatGPT, which picked Verstappen as driver's champion and Mercedes for constructors — [TechRadar](https://www.techradar.com/how-to-watch/formula-1-2026-predictions) (snippet)
  - An Opper "AI roundtable" of six models voted 4–2 for Mercedes as 2026 constructors' champion — [Opper](https://opper.ai/ai-roundtable/questions/best-guess-f1-constructors-champion-2026-a6e2a264) (snippet)
  - SportsbookReview published Gemini "AI simulation" picks for the 2026 Australian GP — [SBR](https://www.sportsbookreview.com/picks/more-sports/f1-ai-predictions-australian-grand-prix-albert-park-2026/) (snippet)
  - Carwow ES asked ChatGPT, Gemini, Copilot and Claude for the 2025 champion — [Carwow ES](https://www.carwow.es/noticias/6368/predicciones-ia-campeon-f1-2025) (snippet)
  - A developer blog ran a race-by-race LLM prediction series in 2026 — [Daniel Finch](https://danielfinch.pages.dev/words/2026/03/08/race-1-results/) (snippet)
- Unverified snippets claim Kimi Antonelli became the 2026 world champion. This needs checking against formula1.com before any use — [Lance!](https://www.lance.com.br/formula-1/lando-ou-piastri-ia-aponta-o-campeao-da-f1-2025.html) (snippet; unverified)

### Inferences
- The f1metrics design choices (excluding non-driver DNFs, down-weighting each season's extreme results, a separate team-season term and an age curve) are directly reusable ideas for the user's driver-form/rating component.
- LLM "predictions" in the media have no reproducible method or tracked accuracy. At most they are a storytelling comparison, not a benchmark.

### Gaps
- Not covered due to tool budget: F1 Fantasy official projections; The Athletic, Autosport or Motorsport.com analytics models; TracingInsights; Formula Data Analysis; RacingStatistics predictions; "Pitwall"-type apps. No sourced methodology was gathered for these.
- No public forecaster with a tracked, published calibration record for F1 race winners was found.

## 5. Reported accuracy of industry and market systems

### Takeaway
None of the systems surveyed publishes quantitative accuracy for F1: not AWS, the teams, bookmakers or the LLM pieces. The only "accuracy" mentions are AWS's undisclosed internal KPIs and unsourced blog claims.

### Cited Findings
- AWS defined internal KPIs for the Pit Strategy Battle (the percentage of predictions within a boundary, and RMSE) but did not publish values — [AWS ML Blog 2020](https://aws.amazon.com/blogs/machine-learning/accelerating-innovation-how-serverless-machine-learning-on-aws-powers-f1-insights/)
- The f1metrics model reports no formal predictive accuracy metric — [f1metrics 2019](https://f1metrics.wordpress.com/2019/09/10/a-new-f1metrics-model/)
- The "70% model precision" figure for sportsbook models in GrandPrix247 is unsourced and generic, not F1-specific — [GrandPrix247](https://grandprix247.com/2025/08/13/the-algorithmic-race-how-f1-betting-markets-predict-championship-outcomes)

### Inferences
- The user can make a credible contribution by publishing calibration and log-loss results for each checkpoint against de-margined market odds over the 2026 holdout races. No public F1 system found here does this.

### Gaps
- AWS overtake-probability calibration, bookmaker favourite win rate in F1, and market calibration curves for F1 were not found in any source.
