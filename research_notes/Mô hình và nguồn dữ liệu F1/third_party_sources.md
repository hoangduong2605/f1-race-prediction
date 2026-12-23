# Third-party (non-official) F1 data sources for race prediction (as of Dec 2026)

Context: the project already uses FastF1 (with an F1TV token), Jolpica (4 req/s, 500 req/h), Open-Meteo historical forecasts and FIA Car Presentation Submissions. These notes prioritise sources that add **new** information with **clear timestamps** (so features can be built without leakage). Items marked **[unverified]** are from background knowledge or third-party mirrors and were not confirmed on a primary page during this research.

## 1. Jolpica-F1 (Ergast successor): endpoints, coverage, limits, licence, Ergast shutdown

### Takeaway
Jolpica is a drop-in Ergast-compatible API. It is free for non-commercial use only, its data is CC BY-NC-SA 4.0, and the 4 req/s and 500 req/h limits are documented as "subject to change" and expected to *decrease* once tokens and a non-Ergast-compatible replacement API arrive. The project should keep a local mirror, either from database dumps or by caching.

### Cited Findings
- Base URL `http://api.jolpi.ca/ergast/f1/`. Database dumps can be downloaded via the API (docs/database_dumps.md). Hosting costs about USD 45/month, run by volunteers, funded by Ko-fi donations. — [jolpica README](https://raw.githubusercontent.com/jolpica/jolpica-f1/main/README.md)
- Endpoints: circuits, constructors, `{season}/constructorstandings`, drivers, `{season}/driverstandings`, `{season}/{round}/laps`, `{season}/{round}/pitstops`, qualifying, races, results, seasons, sprint, status. Pagination uses `limit` (default 30, max 100) and `offset`. A **custom User-Agent is required** (e.g. `AppName/1.2.3`). — [jolpica docs/README](https://github.com/jolpica/jolpica-f1/blob/main/docs/README.md)
- Rate limits (unauthenticated, the only tier today): burst 4 req/s, sustained 500 req/h. API tokens are "still being implemented" and should give higher limits. Unauthenticated limits "will decrease" as tokens and a new replacement API (not Ergast-compatible) roll out. On HTTP 429, honour `Retry-After`. — [jolpica rate_limits.md](https://github.com/jolpica/jolpica-f1/blob/main/docs/rate_limits.md)
- Terms: free for **non-commercial** use only. Commercial use needs a licence (admin@jolpi.ca). The data is **CC BY-NC-SA 4.0**. Reselling, or wrapping, proxying or mirroring the data to charge for access (including paid AI agents or Apify actors), is prohibited. Exceeding rate limits can get you blocked without notice. There is no warranty of correctness. — [jolpica TERMS.md](https://github.com/jolpica/jolpica-f1/blob/main/TERMS.md)
- Ergast shut down at the start of 2025. FastF1 3.5.0 moved its Ergast backend to Jolpica-F1 to keep supporting 2025 and later. — [FastF1 Jolpica interface docs](https://docs.fastf1.dev/api_reference/jolpica.html); [FastF1 changelog index](https://docs.fastf1.dev/changelog/index.html)
- The Ergast API returned no rate-limit headers, so clients must track limits themselves. — [FastF1 ergast guide (mintlify mirror)](https://www.mintlify.com/theOehrly/Fast-F1/guides/ergast-api)

### Inferences
- The project's MIT repo can use Jolpica data, but the **derived data shipped in the repo** (for example processed parquet files) would inherit CC BY-NC-SA. Keep raw and derived Jolpica data out of git (already the rule) and state the licence in the README.
- Because limits may tighten, the database-dump route is the most robust way to backfill 1950–2026 history.

### Gaps
- Exact year coverage of `laps` and `pitstops` was not stated on the pages read. Ergast-era knowledge says laps run from 1996 and pit stops from 2011 **[unverified for Jolpica]**.
- `ergast_differences.md` was not read, so new fields beyond Ergast are unknown.

## 2. FastF1: what it derives, caching, limits, 2025–26 changes, alternatives

### Takeaway
FastF1 wraps the F1 live-timing archive plus Jolpica. Since v3.7 the new live-timing endpoints need F1TV authentication; v3.9 supports F1TV Access; v3.10 raises an error instead of silently falling back to an unauthenticated connection. OpenF1 is the main independent alternative: free historical data from 2023, about 3.7 Hz car data, and an `overtakes` endpoint.

### Cited Findings
- 3.5.0: the Ergast backend switched to Jolpica-F1. — [FastF1 changelog](https://docs.fastf1.dev/changelog/v3.5.x.html)
- 3.6.1: preliminary Race/Sprint results are computed from timing data when Jolpica has no official results yet. — [FastF1 v3.6.x](https://docs.fastf1.dev/changelog/v3.6.x.html)
- 3.7.0: new live-timing endpoint and protocol, because F1 phased out the old endpoints. F1TV login was added. Authentication is required for the new endpoints. — [FastF1 v3.7.x](https://docs.fastf1.dev/changelog/v3.7.x.html); [newreleases v3.7.0](https://newreleases.io/project/github/theOehrly/Fast-F1/release/v3.7.0)
- 3.9.0: login with an F1TV Access account (or higher plan). 3.10.0: an authentication failure raises an error, and `no_auth=True` must be passed explicitly. — [newreleases v3.9.0](https://newreleases.io/project/github/theOehrly/Fast-F1/release/v3.9.0); [newreleases v3.10.0](https://newreleases.io/project/github/theOehrly/Fast-F1/release/v3.10.0) (third-party aggregator, wording unverified)
- **OpenF1**: endpoints are car_data, championship_drivers and championship_teams (beta), drivers, intervals, laps, location, meetings, **overtakes**, pit, position, race_control, sessions, session_result, **starting_grid**, stints, team_radio, weather. Historical data from 2023 is free without authentication; real-time data needs a paid subscription. car_data is sampled at about 3.7 Hz. Team-radio coverage "decreased significantly starting in 2026". It describes itself as open source and unofficial. — [OpenF1 docs](https://openf1.org/docs)
- OpenF1 free-tier limits are reported as 3 req/s and 30 req/min. — [freeapihub listing](https://freeapihub.com/apis/openf1-api) (**unverified**: a Jentic guide says there is no documented hard limit, see [Jentic](https://jentic.com/apis/openf1.org/openf1))
- **LiveF1** (Python, MIT) offers live and historical data. It uses BaseF1 as its Jolpica HTTP client. The latest listed version is 1.5.1 (27 Nov 2026). — [PyPI livef1](https://pypi.org/project/livef1/)
- **f1dataR** (R) is listed on CRAN with 2.0.x news. Its backends are Jolpica plus FastF1 via reticulate **[unverified: news page timed out]**. — [CRAN news mirror](https://ftp.fau.de/cran/web/packages/f1dataR/news/news.html)

### Inferences
- OpenF1 `overtakes` (2023+) is the cheapest way to get per-race and per-circuit **overtake counts** without deriving them from position data. It is a useful cross-check for the project's own position-change features.
- OpenF1 sources the same F1 feed as FastF1, so it adds little *new* information. Its value is redundancy if the F1TV-gated feed breaks, plus ready-made derived tables (overtakes, starting_grid, intervals).

### Gaps
- OpenF1 licence and commercial terms were not found on its docs page.
- Whether FastF1's historical (non-live) archive access also needs F1TV in 2026 was not confirmed here. Project memory says it does in practice.

## 3. Weather: archived forecasts "as issued" vs reanalysis/observations; track temperature

### Takeaway
For leakage-free features, use Open-Meteo's **Previous Runs API**, which gives fixed lead times of 1–7 days (from Jan 2024, GFS from Mar 2021, JMA from 2018), or the **Single Runs API**, which gives full runs (ECMWF IFS HRES from Mar 2024, other models from 2 Apr 2026). The **Historical Forecast API** the project uses now is *not* strictly "as issued": it stitches together the first hours of successive runs, so it behaves like a near-analysis.

### Cited Findings
- Historical Forecast API: "each update from the weather models' initial hours" is compiled into one seamless series. It "precisely aligns" with the Forecast API. The docs send users to the Single Runs API to reproduce a forecast issued on a given date, and call the dataset "not suitable for long time series" because models change version. Start years by model: JMA 2016, ECMWF IFS HRES 9 km 2017, HRRR 2018, GFS 2021, ICON / IFS 0.4° / ARPEGE / UKMO 2022, IFS 0.25° 2024, AIFS 2025. — [Open-Meteo Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api)
- Previous Runs API: the same models at fixed lead offsets of 1, 2, … 7 days. Data starts Jan 2024 (GFS Mar 2021, JMA 2018). — [Open-Meteo Historical Forecast API page](https://open-meteo.com/en/docs/historical-forecast-api); [Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api); [Substack post](https://openmeteo.substack.com/p/weather-forecasts-from-previous-model-runs). DeepWiki claims 2021-present, which conflicts: [DeepWiki](https://deepwiki.com/open-meteo/open-meteo-website/6-historical-weather-apis).
- Single Runs API: ECMWF IFS HRES 9 km archived from March 2024, all other models from 2 April 2026. — [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api)
- Open-Meteo offers Non-Commercial, Commercial and Self-Hosted usage licence options. — [Open-Meteo docs](https://open-meteo.com/en/docs/historical-forecast-api) (exact free-tier call caps and CC BY 4.0 data licence not confirmed on this page)
- Meteostat (station observations): the current licence is **CC BY 4.0**. Older package pages said CC BY-NC 4.0. Data pulled directly from a provider through the library is under that provider's terms. The Python library is MIT. — [Meteostat license](https://dev.meteostat.net/license); [meteostat-python](https://github.com/meteostat/meteostat-python); [old PyPI 1.4.1](https://pypi.org/project/meteostat/1.4.1)

### Inferences
- **Leakage fix**: for 2024–2026 training rows, take the forecast at the lead time matching each prediction checkpoint from the Previous Runs API (for example, day-2 for "before the weekend" and day-0/1 for "after qualifying"). For 2018–2023, only GFS (2021+) and JMA (2018+) have previous-run lead times. Otherwise fall back to the Historical Forecast API and flag the rows as "near-analysis" with a reduced weight. This matches the approved weather addendum in spirit, but Previous Runs is the more faithful "as-issued" source.
- **Track temperature**: no public weather API gives asphalt temperature. The only track-temperature source is the F1 timing weather feed (FastF1 `weather_data` has TrackTemp; OpenF1 `weather` likewise **[unverified field names]**). It is observed during sessions, so it is only usable for the post-practice and post-qualifying checkpoints, or as a target-time proxy forecast from air temperature plus radiation.
- Meteostat or ERA5 observations are useful for *labels* (did it rain?) and for evaluating forecast error, not as pre-race features.

### Gaps
- Visual Crossing, NOAA GFS archive (NCEI), ECMWF open data and ERA5 (Copernicus CDS) were not researched within the call budget. Background knowledge: ERA5 is reanalysis (leaks future observations), ECMWF open data has a limited rolling archive, and Visual Crossing is a commercial API with a free tier **[all unverified]**.
- The Open-Meteo Ensemble API's archive depth (for rain *probability* features) was not checked.

## 4. Circuit data: geometry, overtakes, safety-car frequency, pit-lane loss

### Takeaway
There is no single clean per-circuit dataset. The best combination is F1DB (CC BY 4.0, 1950–present, circuit layouts) plus bacinger/f1-circuits GeoJSON (MIT) for geometry, OpenF1 `overtakes` (2023+) for overtakes, and the project's own derivations from FastF1 timing for pit loss and SC/VSC frequency. Published per-circuit stats are scattered articles.

### Cited Findings
- **F1DB**: all seasons 1950–present. Covers drivers, constructors (with chassis), engines, tyres, circuits (with layouts and SVGs), practice / qualifying / sprint / grid / race results, fastest laps, pit stops, driver of the day, standings. Formats: CSV, JSON, SQL dumps, SQLite. Released "as soon as possible after every race" with CalVer versions (YYYY.RR.MICRO). Licence **CC BY 4.0**. — [f1db GitHub](https://github.com/f1db/f1db)
- **bacinger/f1-circuits**: F1 circuits in GeoJSON, MIT licence. The data is "not official", and the MIT licence gives no trademark rights. — [bacinger/f1-circuits](https://www.github.com/bacinger/f1-circuits)
- **TracingInsights RaceData**: 1950–current tables (races, qualifying, standings, pit stops). About 22,145 pit-stop records since 2011. It says it is sourced from Kaggle datasets. Licence conflict: the docs say CC0, the Hugging Face mirror says Apache-2.0. A separate **TracingInsights/2026** repo (Apache-2.0) is sourced from Jolpica and FastF1. — [RaceData licence (mintlify)](https://www.mintlify.com/TracingInsights/RaceData/about/license); [HF RaceData](https://huggingface.co/datasets/tracinginsights/RaceData); [TracingInsights/2026](https://github.com/TracingInsights/2026); [pit stops ref](https://mintlify.com/TracingInsights/RaceData/reference/pit-stops)
- Pit-lane loss in 2023 averaged 24.62 s, with large variation: Singapore about 33 s, Melbourne about 19.15 s. — [Pit stops in 2023 in numbers](https://www.casinoenligne.uk.com/en/?p=28040) (low-authority site, **treat as indicative**)
- The R package **f1pits** provides pit-stop data from 2019. — [CRAN f1pits](https://cran.r-project.org/web/packages/f1pits/index.html)
- Overtakes 2025: an F1MATHS article puts Abu Dhabi highest (60) and Monaco lowest (4), with Japan at 15. Rain and tyre-stint limits (Qatar 25-lap cap) reduced overtakes. Another report cites 101 overtakes in China (F1 Race Review data) and says the Madring produced fewer passes than Monaco. — [f1technical F1MATHS](https://www.f1technical.net/news/28118); [GPblog Madring](https://www.gpblog.com/en/general/damning-madring-stat-exposes-madrid-gps-major-racing-failure); [FanAmp 3-year analysis](https://www.fanamp.com/f1-news/best-circuits-for-overtakes-in-f1-fantasy-3-year-analysis)
- Pirelli publishes end-of-season overtake counts (historical record: 2012 Brazil, 147 passes). — [Autosport overtaking records](https://www.autosport.com/f1/news/overtaking-records-in-f1/6438038/)
- FIA "race on-track analysis" timing PDFs exist per race (e.g. 2025 China). — [FIA PDF](https://fia.com/sites/default/files/2025_02_chn_f1_r0_timing_raceontrackanalysis_v01.pdf)
- SC/VSC per-circuit probabilities: an arXiv paper (2611.26909, Appendix F, Table F.1) estimates P(≥1 SC) and P(≥1 VSC) per circuit (values not read). The TUMFTM F1 timing database includes SC/VSC phases, accidents and tyre compounds (cited by MDPI 2020). Teams (McLaren) build SC probability from each GP's history and note the VSC changed it. — [arXiv 2611.26909](https://arxiv.org/pdf/2611.26909); [MDPI Appl. Sci. 10(12):4229](https://www.mdpi.com/2076-3417/10/12/4229/html); [McLaren](https://www.mclaren.com/racing/2019/canadian-grand-prix/how-make-right-call-safety-car)

### Inferences
- **Worth adding**: F1DB as a clean, versioned, CC BY 4.0 backbone. It is more permissive than Jolpica's NC-SA and has a per-race release tag, which makes "as of round R" snapshots easy. Pit-lane loss and SC/VSC rate per circuit are best computed in-house from FastF1 (pit in/out times, race-control and track-status messages, 2018–2026), using only races *before* the target race, with a Bayesian shrinkage toward the global mean for new circuits (Madring, any 2027 newcomers).
- Overtake difficulty per circuit becomes a feature (grid → finish correlation by circuit). It can be derived from Jolpica grid and finish data from 1950 (or 2014+ for relevance) with no new source needed. OpenF1 overtakes is a validation set.
- bacinger GeoJSON gives corner count, length, and a curvature or straight-length proxy for circuit typology (power vs downforce clustering). Elevation could be joined from an open DEM **[not researched]**.

### Gaps
- No primary Pirelli or F1 per-race overtakes table for 2023–2026 was found.
- The TUMFTM database's coverage years and licence were not confirmed.
- No dataset publishing official pit-loss values per circuit was found. Teams' estimates are not public.

## 5. Historical betting odds

### Takeaway
No clean, legal, free archive of per-race F1 winner odds was found. Betfair's historic data portal is the most principled source (time-stamped exchange prices with BSP or volume), but F1 coverage on its free tier is unconfirmed. The Odds API historical data is paid-only, and an F1 sport key was not confirmed. OddsPortal is scrape-only, and third parties report that its ToS restricts commercial reuse. Odds are best used as an **external benchmark**, not as a training feature.

### Cited Findings
- Betfair historic data: datasets are "purchased" even on the free tier and filtered by sport, date, event, market type and country. Tiers are Basic, Advanced and Pro (BSP analysis needs more than Basic). A free CSV "racing market-level" dataset includes BSP, winner and matched price or volume (horse/greyhound oriented). Downloading month by month is recommended. Parsers: `betfair_data`, `betfairdatabase`, betfairutil. — [Betfair data scientists: data sources](https://betfair-datascientists.github.io/modelling/dataSources); [Using historic data site](https://betfair-datascientists.github.io/data/usingHistoricDataSite); [BSP tutorial](https://betfair-datascientists.github.io/tutorials/analysingAndPredictingBSP)
- The Odds API: historical odds are **paid plans only**. Discovery endpoints work on all plans for 1 credit. The sports list carries a `has_outrights` flag, and outrights are available only for select sports. — [The Odds API historical](https://the-odds-api.com/historical-odds-data/); [Outrights release note](https://the-odds-api.com/releases/outrights.html); [V4 docs](https://the-odds-api.com/liveapi/guides/v4/)
- OddsPortal: scrapers exist (OddsHarvester CLI with a historic mode, Apify actors). ScrapeHero says OddsPortal's ToS restricts commercial reuse, and the displayed odds also carry the bookmakers' own licensing terms. — [ScrapeHero](https://www.scrapehero.com/scraping-odds-portal/); [OddsHarvester](https://github.com/jordantete/OddsHarvester)
- No Kaggle F1 race-winner odds dataset surfaced in search. Sports Betting Dime tracks championship *futures* through the season, which are not per-race odds. — [SBD 2025 tracker](https://www.sportsbettingdime.com/racing/futures/formula-1-drivers-championship-odds/2025-season/)

### Inferences
- Implied probabilities (with the overround removed) at the same checkpoint as the model, for example closing odds after qualifying, are the toughest public benchmark for log-loss or Brier score. Report "model vs market" on the 2026 holdout rather than feeding odds in as features, which would make the model mostly copy the market.
- Pay-per-use risk: the user is a student, so hand-collect odds snapshots going forward (e.g. one manual or API pull per checkpoint for 2027 races) rather than buying an archive.

### Gaps
- Whether Betfair's historic portal includes "Motor Sport / Formula 1" markets on the free (Basic) tier was not verified.
- Pinnacle archives were not researched. Pinnacle closed its public API to most users around 2025 **[unverified]**.
- The Odds API F1 sport key and has_outrights status are unknown without calling `/v4/sports`.

## 6. Analytics sites, news/upgrades, 2026 telemetry-derived metrics

### Takeaway
Analytics sites (TracingInsights, F1 Metrics, StatsF1, Racing Statistics, GP Tempo / F1 Tempo, Formula1Points) mostly re-derive data from the same F1 timing and Ergast/Jolpica feeds. They add presentation, not new raw information. TracingInsights is the only one with explicit open licences. News and upgrade information (the FIA car presentation documents the project already scrapes) is the main genuinely *new* signal, but text and sentiment features carry strong leakage and look-ahead risks unless they are timestamped.

### Cited Findings
- TracingInsights publishes open data (RaceData: CC0 per docs / Apache-2.0 per HF; 2026 repo: Apache-2.0, sourced from Jolpica and FastF1) and blog analyses such as driver pit-stop skill ratings. It disclaims any association with Formula 1. — [TracingInsights 2026 docs](https://www.mintlify.com/TracingInsights/2026/introduction); [Substack: pit-stop skill](https://tracinginsights.substack.com/p/driver-ratingspart-1-pit-stop-skill?r=1hpbkq)
- RacingNews365 publishes 2026 pit-stop rankings (an example of a derived news stat). — [RacingNews365](https://racingnews365.com/top-10-slowest-pit-stops-of-the-2026-f1-season)
- Racing-Reference posts per-race F1 pit-stop tables (e.g. 2025 round 15). — [racing-reference](https://www.racing-reference.info/pitstops/2025-15/F)

### Inferences
- **Worth adding (low effort, new info)**: (a) FIA documents already in scope; (b) a manually curated, timestamped table of driver changes, rookies, contract and seat news, and team upgrade packages per round, with the **publication date** stored so it can be joined as-of. Wikipedia season pages are a convenient seed for rookie and team-change facts, but edits are post hoc. Use the revision history if the facts are needed as-of.
- **Speed traps / top speed / corner speeds / 2026 energy deployment**: these come from FastF1 (SpeedI1, SpeedI2, SpeedFL, SpeedST in laps; car_data speed, throttle, brake). Derive in-house from FP and qualifying sessions (e.g. straight-line speed rank, minimum corner speed per circuit cluster, and an energy-clipping proxy: speed decay near the end of long straights in 2026). Third-party sites add nothing beyond this.
- Sentiment from Autosport, The Race or Motorsport.com: only with archived timestamps (RSS or Wayback). Expected value is low relative to the cost and copyright constraints (headlines and metadata only, no article bodies).

### Gaps
- Licences and reusability of F1 Metrics, StatsF1, Racing Statistics, Motorsport Stats, GP Tempo, F1 Tempo, Formula1Points and f1-fansite were not verified within the call budget. Assume all rights are reserved unless stated.
- No public upgrade-tracker dataset with timestamps was found. The FIA Car Presentation Submissions remain the canonical source.

---
### Summary: worth adding, ranked
1. **Open-Meteo Previous Runs API** (fixed 1–7 day lead times, 2024+; GFS 2021+, JMA 2018+). Replaces or augments the Historical Forecast API to remove forecast leakage. High value.
2. **F1DB** (CC BY 4.0, per-round release tags). A clean backbone and licence-friendlier than Jolpica's NC-SA.
3. **In-house per-circuit priors** derived from data already held: SC/VSC rate, pit-lane loss, grid→finish correlation (overtake difficulty), with shrinkage. No new source needed.
4. **OpenF1** (2023+): `overtakes` and `starting_grid` as validation data and a fallback if the F1TV feed fails.
5. **bacinger/f1-circuits** (MIT): geometry features and circuit clustering.
6. **Betting odds**: benchmark only. Collect going forward, and check Betfair's free tier for F1.
7. Skip: news sentiment and analytics-site scraping (re-derived data, unclear licences, leakage risk).
