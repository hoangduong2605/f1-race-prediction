# Official and authoritative F1 data sources as prediction inputs (as of 24 Dec 2026)

Method note: these notes combine web sources (cited by URL) with **primary evidence from the project's own FIA document index** (`data/raw/fia/index/2019.json` … `2026.json`, built by `src/f1pred/sources/fia.py` from fia.com on 2026-12-20; 10,738 documents in 2019–2026 with "Published on" timestamps) and its FastF1 cache. Where a finding comes from the local index it is cited as [local FIA index](../../data/raw/fia/index/). Timing figures are medians across 2024–2026 events, measured in hours relative to the "Final Qualifying Classification" (FQ) document of the same event. Negative means before FQ.

## 1. FIA decision documents (fia.com/documents): what, when, format, access, value

### Takeaway
The FIA event document feed is the most valuable official source not yet fully used. Each document has a "Published on" timestamp, so it can be joined without leakage. Besides Car Presentation Submissions, the PDFs with real predictive value are: PU elements used per driver, New PU elements for this Competition, PU infringements (grid penalties), Final Starting Grid (with penalties and pit-lane starts applied), parc fermé changes, the Pirelli Preview (compound choice), Heat Hazard declarations, deleted lap times and stewards' decisions. Gearbox documents stopped after 2023. The site permits crawling of the document paths, with a 10 s crawl delay.

### Cited Findings
- **Access rules.** fia.com robots.txt sets `Crawl-delay: 10` for `User-agent: *`. It disallows `/includes/`, `/misc/`, `/modules/`, `/profiles/`, `/scripts/`, `/themes/`, `/admin/`, `/search/` and `*/node`, and lists a sitemap at `https://www.fia.com/sitemap.xml`. It has **no rule for `/documents` or `/sites/default/files` / `/system/files`**, so those paths are allowed — [fia.com/robots.txt](https://www.fia.com/robots.txt)
- **Site layout** (checked 2026-12-20). The championship page has a `<select>` of season pages. A season page has one block per event, and each event's documents sit behind the Drupal AJAX endpoint `/decision-document-list/ajax/<event_id>`. Each row is an `<li class="document-row">` with href, title and "Published on dd.mm.yy HH:MM CET" — [project fia.py docstring](../../src/f1pred/sources/fia.py). Event page pattern: `https://www.fia.com/documents/championships/fia-formula-one-world-championship-14/season/season-2026-2072/event/Miami%20Grand%20Prix` — [fia.com](https://www.fia.com/documents/championships/fia-formula-one-world-championship-14/season/season-2026-2072/event/Miami%20Grand%20Prix)
- **PDF URL pattern changed in 2026.**
  - 2024–2025: `https://www.fia.com/sites/default/files/decision-document/<YYYY Event Name> - <Title>.pdf`, with spaces and original case.
  - 2026: `https://www.fia.com/system/files/decision-document/<yyyy_event_name_-_title>.pdf`, lower-case with underscores. Example: `.../2026_qatar_grand_prix_-_final_race_classification.pdf`.
  - Some 2024 files already used the underscore style, e.g. `2024_qatar_grand_prix_-_entry_list.pdf`. Always take the href from the list and never construct URLs — [local FIA index](../../data/raw/fia/index/)
- **Volume.** Documents per season in the index: 2019 952, 2020 836, 2021 1,046, 2022 1,207, 2023 1,283, 2024 1,380, 2025 1,366, 2026 1,668 — [local FIA index](../../data/raw/fia/index/)
- **Document types and timing** (median hours vs Final Qualifying Classification; 2024–2026 unless stated) — [local FIA index](../../data/raw/fia/index/):
  - *Competition Visa* (2026 only): about −76 h (Wednesday/Thursday).
  - *Event/Competition Notes – Pirelli Preview*: −77 h (about Thursday). Present from 2022: 23 in 2022, 28 in 2023, 30 in 2024, 34 in 2025, 30 in 2026. It is the earliest official document on the compound choice for the weekend.
  - *Power Unit Information* (new in 2026, 28 docs, often V2): −54 h.
  - *Race Director's Event Notes* (2024–25) / *Race Director's Competition Notes* (2026, versions V1–V3): −47 h / −41 h. Contents: track limits, procedures.
  - *PU elements used per driver up to now*: −34 h, published before FP1. This is a cumulative per-driver count of ICE/TC/MGU-K/ES/CE/exhaust. Present every season since 2019 (19, 16, 19, 45, 45, 46, 23, 22 docs).
  - *Car Presentation Submissions* (upgrades): −34 h. In the index from 2024 only (0 docs in 2019–2023 under that title).
  - *Entry List*: −33 h.
  - *Self Scrutineering*: −34 h.
  - *New PU elements for this Competition*: −27 h, but ranges from −47 h to +40 h because it is re-issued as elements are fitted during the weekend. 113 docs in 2024–26, 50 in 2026 alone.
  - *RNCs used per driver* / *New RNCs*: 2024 only.
  - *Curfew*: −11 h. Curfew-breach exemptions.
  - *Covers-On Time / Restricted Period* (2026): −2 h.
  - *Provisional Starting Grid*: +0.1 h.
  - *Infringement – Car N – PU elements*: +10 h, median. This is the grid-penalty decision, usually issued on Saturday/Sunday when a driver exceeds the allocation.
  - *Parts and Parameters replaced/changed during Parc Fermé*: +17 h (Sunday morning). Changes here can force a pit-lane start.
  - *Final Starting Grid*: +18 h (Sunday morning, a few hours before the race). The authoritative grid after all penalties.
  - *Provisional/Final Race Classification* and *Championship Points*: after the race.
- **Example timeline** (2026 Singapore-week event, Doc 1 to Doc 61):
  - Pirelli Preview: Wed 09:30 UTC.
  - Heat Hazard Declaration: Wed 12:42.
  - Power Unit Information: Thu 05:16.
  - PU Elements used per Driver: Fri 01:49.
  - Entry List: Fri 02:01.
  - Car Presentation Submissions: Fri 03:06.
  - New PU Elements: Fri 05:53, then three "Changes to PU elements" infringements at about Fri 07:10.
  - Final Qualifying Classification and Provisional Grid: Sat 13:05.
  - Parc Fermé changes and Final Starting Grid: Sun 07:03.
  - Final Race Classification: Sun 14:55.

  [local FIA index](../../data/raw/fia/index/2026.json)
- **Stewards' documents.** Each infringement has a "Summons – Car N – …" and a matching "Decision"/"Infringement" document: impeding, pit-lane speeding, unsafe release, causing a collision, track limits, SC2–SC1 times, deleted lap times. 2024–26 counts: 962 infringement docs, 505 summonses, 273 deleted-lap-time docs — [local FIA index](../../data/raw/fia/index/)
- **Gearbox.** Documents mention "gearbox" 41/23/34 times in 2019/2020/2021, 5 in 2022, 3 in 2023 and 0 in 2024–2026. Gearbox penalties are no longer a usable signal — [local FIA index](../../data/raw/fia/index/)
- **Heat Hazard Declaration** documents appear in 2025 (2) and 2026 (4) — [local FIA index](../../data/raw/fia/index/)
- **Appeals can change results months later.** An International Court of Appeal hearing on 25 Aug 2026 set aside two 5-second penalties given to Gasly at the 2026 Monaco GP (Decisions 1 & 2 dated 12 June 2026) — [FIA ICA decision](https://api.fia.com/news/ica-decision-2026-06-07-08-09-hearing-25-08-26-mclaren-and-red-bull-2026-fia-formula-one-world). The index holds "Revised following ICA Judgement – Championship Points" documents for the 2026 Dutch and Monaco GPs — [local FIA index](../../data/raw/fia/index/2026.json)
- **2026 regulations PDFs on fia.com:**
  - Section A General Provisions, Iss 02, 2026-02-27 — [FIA PDF](https://www.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_a_general_provisions_-_iss_02_-_2026-02-27.pdf)
  - Section B Sporting, Iss 05, 2026-02-27 — [FIA PDF](https://www.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_b_sporting_-_iss_05_-_2026-02-27.pdf)

### Inferences
- **Features available at each prediction milestone:**
  - **Pre-weekend (before FP1):**
    - Compound step: C-numbers from the Pirelli Preview, relative to the previous year and relative to other circuits.
    - PU elements used vs the 2026 allocation (ICE 4, TC 4, MGU-K 3, ES 3, CE 3; see section 6), giving a "penalty-risk" feature (elements left ÷ races left).
    - Upgrade count from Car Presentation.
    - Heat hazard flag.
  - **After practice:**
    - New PU elements fitted this weekend, plus any PU infringement already issued.
    - Practice deleted-lap counts, a proxy for track-limits strictness.
  - **After qualifying:** use the Provisional Starting Grid first. Final grid position equals qualifying position plus penalties, and is only available on Sunday morning (+18 h).
    - To stay leak-safe at the "after qualifying" milestone, simulate the gap from qualifying position to grid from the PU documents published by then.
    - Or add a 4th milestone, "Sunday morning, final grid".
- The project's existing rule — read "CET" as fixed UTC+1 so a document is never treated as available too early — should be applied to all these document types.
- Parse with pdfplumber, using the same pipeline as Car Presentation. The PU "used per driver" PDFs are tables with a stable layout, so they should parse easily. This needs to be verified for each season.
- Revised classifications after ICA judgements mean training labels should be frozen at a stated "label as-of" date, and the model should be evaluated against the final-race-classification document available at that time.

### Gaps
- The contents/columns of "Power Unit Information" (new in 2026) were not inspected. It may describe ADUO/PU homologation status or energy parameters; this is unverified.
- Exact PDF table formats for PU usage across seasons were not checked. RNC documents (2024) are unexplained; possibly "restricted number components".
- No FIA timing PDFs (lap charts, speed traps, sector times, tyre usage) appear in the decision-document index. The FIA used to publish them in a separate "Timing information" area. Whether that still exists in 2026 was not verified.
- Tyre allocation documents per driver (sets per compound) were not found as decision documents. Tyre-related items are mostly pressure-check infringements: 11 in 2024, 8 in 2025, 8 in 2026.

## 2. formula1.com: results archive, schedule, standings, articles; terms of use

### Takeaway
formula1.com republishes results and schedules that the project already gets from Jolpica and FastF1. Its main extra value is editorial "explainers" with structured official facts, such as PU component usage per driver. Its legal and scraping terms could not be retrieved, so treat it as read-and-cite, not a bulk-scrape source.

### Cited Findings
- formula1.com publishes a 2026 running article, "How many power unit components has each driver used in 2026 so far?" — [formula1.com](https://www.formula1.com/en/latest/article/how-many-power-unit-components-has-each-driver-used-in-2026-so-far.6DLZYWn0uEpsB0409mFRTF)
- formula1.com's PU penalty explainer gives the 2026 ICE allowance as "3 (+1)" — [formula1.com](https://www.formula1.com/en/latest/article/the-beginners-guide-to-f1-power-unit-penalties.2TSy7BFgEvdNLojGLWS3F1)
- 2026 sporting changes listed by formula1.com:
  - 22-car grid (Cadillac joins).
  - Q1 18 min eliminating 6 cars, Q2 15 min eliminating 6, Q3 13 min with the top 10.
  - New start procedure: 5 s after a pre-start warning.

  [formula1.com 12 rule changes](https://www.formula1.com/en/latest/article/from-smaller-cars-to-a-bigger-budget-cap-12-rule-changes-you-need-to-know-about-in.56uUTFhB0z5j3iZfhC0rGP)
- F1 TV (the subscription that gates the data feed) announced its 2026 presenter line-up and regional features — [formula1.com](https://www.formula1.com/en/latest/article/f1-tv-announces-2026-presenter-line-up-and-expanded-regional-features.4NSIEaN3T7NgKvLyq4T1QV)

### Inferences
- The FIA "PU elements used per driver" PDFs are the primary source behind the formula1.com PU article. Use the FIA PDFs, which have timestamps, and use formula1.com only to cross-check.
- Eliminating 6 cars in Q1 with a 22-car grid changes the qualifying knockout structure. Features such as "Q3 appearance rate" are not comparable across 2025 and 2026 without normalising.

### Gaps
- The formula1.com legal notices and terms page returned HTTP 404 at the URL tried, so the exact scraping/automated-access clauses were **not verified**. The project should not bulk-scrape formula1.com without checking the current terms and robots.txt.
- "F1 Insights" (AWS-powered graphics) has no known public data endpoint; none was found.

## 3. F1 Live Timing SignalR feed / static archive and the F1TV authentication change

### Takeaway
The official live-timing feed and its archive at `livetiming.formula1.com/static` are the root source for FastF1. **Since October 2026 Formula 1 requires F1TV authentication for its data APIs.**
- From this machine on 2026-12-24, `https://livetiming.formula1.com/static/2026/Index.json` returned **HTTP 401** and robots.txt returned the body "Denied".
- FastF1 ≥ 3.9.0 handles login with an F1TV Access (or higher) account. Tokens last about 4 days and cannot be refreshed before they expire.
- 2026 sessions still expose the same topics as before, but with no new energy/aero channel.

### Cited Findings
- FastF1 v3.9.0 release notes: FastF1 "now supports login with an F1TV Access account (or higher plan)". This "became necessary after Formula 1 added a requirement for authentication to their data APIs in October 2026" — [FastF1 v3.9.0 notes](https://newreleases.io/project/github/theOehrly/Fast-F1/release/v3.9.0)
- Earlier, FastF1 v3.7.0 moved the livetiming client to a new endpoint/protocol because F1 was retiring the old endpoints. Those new endpoints did not allow unauthenticated access. At that point post-session loading was still unaffected — [FastF1 v3.7.0 notes](https://newreleases.io/project/github/theOehrly/Fast-F1/release/v3.7.0)
- The FastF1 docs say it "requires an F1TV Access/Pro/Premium subscription to access most of the available data", that "Tokens are usually valid for four days" and that "Tokens cannot be automatically refreshed before they expire". Authentication is not supported in hosted environments such as Google Colab or JupyterLite — [FastF1 auth docs](https://docs.fastf1.dev/api_reference/accounts_auth.html)
- FastF1 data sources: the official F1 live timing client (`fastf1.livetiming`, SignalR), a deprecated legacy `fastf1.api`, and Jolpica/Ergast for results/schedule — [FastF1 API reference](https://docs.fastf1.dev/api_reference/index.html)
- Not every third-party tool implemented F1TV login. The Home Assistant F1 sensor (v4.2.0) chose not to, and stopped offering live data instead — [f1_sensor v4.2.0](https://newreleases.io/project/github/Nicxe/f1_sensor/release/v4.2.0)
- **Topics in the project's FastF1 cache:**
  - 659 sessions cached in 2018–2026 under `data/cache/fastf1`.
  - Each session has `car_data`, `position_data`, `_extended_timing_data` (TimingData), `timing_app_data` (TimingAppData: stints/compounds), `track_status_data`, `session_status_data`, `race_control_messages`, `weather_data`, `driver_info`, `session_info` and, for races, `lap_count`.

  [local FastF1 cache](../../data/cache/fastf1/)
- **2026 data specifics** (2026 Spanish GP race, local cache):
  - `car_data` channels: Time, Date, RPM, Speed, nGear, Throttle, Brake, DRS, Source.
  - The **DRS channel was 0 in all 35,553 samples**, and no energy/SOC/active-aero channel exists.
  - Race control messages include "OVERTAKE ENABLED" / "OVERTAKE DISABLED".
  - Message categories: Flag 108, Other 73, SafetyCar 2.

  [local FastF1 cache](../../data/cache/fastf1/2026/2026-09-13_Spanish_Grand_Prix/2026-09-13_Race/)
- Live feed TeamRadio: OpenF1 reports that radio "Coverage has decreased significantly starting in 2026, with most events providing no radio data at all" — [OpenF1 docs](https://openf1.org/docs/)

### Inferences
- **Battery/energy state is not exposed** in the public feed. For Overtake Mode, the only official data are the race-control ENABLED/DISABLED messages plus timing gaps. A "within 1 s at detection point" feature can be derived from `_extended_timing_data` intervals. Energy-deployment skill has to be inferred from speed-trap/straight-line speed and lap-time patterns.
- **Token handling.** Bulk historical re-downloads now depend on a valid F1TV token, which lasts about 4 days and needs a manual sign-in. The project's cache-first approach (never delete the raw cache) is essential. Re-fetching 2018–2026 would no longer be possible without a paid account.
- The `timing_app_data` stints give compound per stint after the fact. For pre-race features, the compound *choice* must come from Pirelli/FIA, not from this feed.

### Gaps
- Whether the static archive for *older* seasons (2018–2025) is also behind authentication was not tested separately. Only `/static/2026/Index.json` was probed.
- No official documentation from Formula 1 on the feed or its terms was found. All knowledge comes from FastF1/community sources.
- Whether the F1TV "data channel" (live driver tracker / telemetry overlay in the F1TV app) carries more channels, such as energy, than the SignalR feed was not established.

## 4. OpenF1 API (openf1.org)

### Takeaway
OpenF1 is an unofficial, free historical REST API covering 2023 onwards, licensed CC BY-NC-SA 4.0. Its live data costs €9.90 a month. It overlaps heavily with FastF1, but its convenient extra endpoints are `starting_grid`, `overtakes`, `championship_*` and `pit.stop_duration`. Its free rate limit (3 req/s, 30 req/min) is tight.

### Cited Findings
- **Tiers:**
  - Community (free): historical data from 2023, all 18 endpoints, no API key or signup, personal use, 3 req/s and 30 req/min.
  - Sponsor (€9.90/month): adds live data via REST, MQTT and WebSocket, at 6 req/s and 60 req/min, with up to 10 concurrent MQTT/WebSocket connections.

  [openf1.org](https://openf1.org/)
- **Latency and terms:**
  - Live data typically arrives about 3 s after real events.
  - License: CC BY-NC-SA 4.0. Intended for educational/personal/research/non-commercial use.
  - Unofficial, and not affiliated with F1, FIA or FOM.

  [openf1.org](https://openf1.org/)
- **Endpoints:**
  - `car_data` (about 3.7 Hz: speed, rpm, throttle, brake, gear, DRS)
  - `drivers`
  - `intervals` (race only)
  - `laps` (sector times, speed traps, pit-out flag, mini-sectors)
  - `location` (about 3.7 Hz x/y/z)
  - `meetings`
  - `overtakes` (race only, may be incomplete)
  - `pit` (`lane_duration`, `stop_duration`)
  - `position`
  - `race_control`
  - `sessions`
  - `session_result` (position, gap, dnf/dns/dsq)
  - `starting_grid` (grid position plus qualifying lap)
  - `stints` (compound, lap range, `tyre_age_at_start`)
  - `team_radio`
  - `weather` (per minute)
  - `championship_drivers` / `championship_teams` (beta, race only)

  [OpenF1 docs](https://openf1.org/docs/)
- **Caveats from the docs:**
  - `starting_grid`/`session_result` appear a few minutes after official publication.
  - `stop_duration` may be unavailable during live 2026 sessions, usually filled within hours.
  - `country_code` and `pit_duration` are deprecated and will be removed at the end of 2026.

  [OpenF1 docs](https://openf1.org/docs/)

### Inferences
- **Useful as a fallback** or cross-check when F1TV auth fails. The OpenF1 docs do not say whether OpenF1's own upstream ingestion was affected by the October 2026 F1 authentication change.
- **Most useful unique items:** `overtakes`, a direct label for "overtaking difficulty per track" features, and `stints.tyre_age_at_start`, which shows used-set starts.
- **Rate limits.** At 30 req/min, the project's rate-limit wrapper needs another bucket.
- **License.** CC BY-NC-SA fits a non-commercial student project, but derived datasets published on GitHub may need ShareAlike attribution.

### Gaps
- Whether OpenF1 historical data for 2026 is complete after October 2026 (given the F1 auth change) was not verified.
- The "Streaming live data" auth flow (`auth.html`) was not read.

## 5. Pirelli: compound selection, previews, timing

### Takeaway
- **What Pirelli publishes.** It announces race-by-race compound nominations (three of C1–C5 in 2026, with C6 dropped) on press.pirelli.com, usually for blocks of 2–3 races, weeks ahead.
- **FIA copy.** The FIA then posts a "Pirelli Preview" document about 3 days before qualifying.
- **Value.** Both are clean pre-weekend features: the softness of the allocation and the change against the previous year.
- **2027.** C6 returns.

### Cited Findings
- **2026 dry range:** C1 (hardest) to C5 (softest). The C6 was dropped because it gave no meaningful step over C5. Teams get C2–C5 sets plus intermediates — [press.pirelli.com](https://press.pirelli.com/the-range-of-compounds-for-the-2026-season-has-been-set/); [formula1.com](https://www.formula1.com/en/latest/article/pirelli-confirm-2026-tyre-compounds-as-f1-gets-set-for-a-new-era-of.6la0zKVsCYwWk9AAISz4Yw)
- **Example release.** Published 28 July 2026 (Milan), covering Zandvoort, Monza and Madrid:
  - Zandvoort: C2–C3–C4, "the same selection as last year".
  - Monza: C3–C4–C5, "the softest trio".
  - Madrid (debut): C2–C3–C4, chosen to favour two stops and avoid overheating.
  - Teams were informed for "the next three rounds".

  [press.pirelli.com](https://press.pirelli.com/tyre-compounds-selected-for-zandvoort-monza-and-madrid/)
- Another 2026 release covered Monte Carlo and Barcelona: C3 hard, C4 medium, C5 soft — [press.pirelli.com](https://press.pirelli.com/the-tyre-compound-selections-for-monte-carlo-and-barcelona/)
- The selections for the final three 2026 rounds were announced in November 2026, keeping the previous season's choices — [Tyrepress](https://www.tyrepress.com/2026/11/pirelli-confirms-tyre-compound-selections-for-final-rounds-of-2026-f1-season/)
- **2027:** the range expands with C6 again, as a single-lap compound alternative to C5. Homologation was scheduled for 15 Dec — [crash.net](https://www.crash.net/f1/news/1111959/1/pirelli-reveals-new-f1-tyres-2027); [planetf1](https://www.planetf1.com/news/pirelli-f1-2027-tyre-compounds-new-c6-intermediate)
- The FIA-hosted "Event/Competition Notes – Pirelli Preview" PDF is published about 77 h before Final Qualifying Classification (median, 2024–26), and exists from 2022 onward — [local FIA index](../../data/raw/fia/index/)

### Inferences
- **Features from the nomination:**
  - Mean C-number of the nominated trio.
  - Whether the step between compounds is non-contiguous.
  - Change vs the previous year at the same track.
  - Interaction with track temperature from Open-Meteo.
- **Use for tyre degradation.** Combined with the FastF1 stint data from the long runs in practice, these features feed tyre-degradation estimates.
- **Leak-safe source.** For backtests, the FIA Pirelli Preview timestamp is the more convenient availability time: there is one document per event, timestamped and archived since 2022. Press releases are earlier, but are scattered across multi-race posts.
- **C6 in 2027 breaks range comparability:** C5 in 2027 is not the softest option. Encode compounds as relative positions (H/M/S) plus absolute C-numbers.

### Gaps
- Pirelli's pre-race "predicted strategy" (one-stop vs two-stop) and minimum starting pressures are normally in the race preview and post-qualifying notes. Their 2026 publication pattern and timing were not verified.
- Lead time (days) of each 2026 nomination release before its race could not be computed, because race dates are not in the releases fetched.
- Pirelli post-race tyre data (stint charts) has no known machine-readable endpoint.

## 6. 2026 regulations (Overtake Mode, Active Aero, PU limits) and team/FIA communications relevant to prediction

### Takeaway
- **2026 cars:** a roughly 50/50 ICE/electric split (MGU-K at 350 kW, MGU-H removed), Overtake Mode instead of DRS, and automatic Straight Mode active aero.
- **PU allocations rise by one element each:** ICE 4, TC 4, MGU-K 3, ES 3, CE 3, exhaust 4. The same allocations are kept for 2027–2028.
- **Penalties:** 10 places for the first extra element of a type, 5 for each later one.
- **Prediction implication:** PU reliability and penalties for new manufacturers are a bigger factor than in 2022–2025.

### Cited Findings
- **Power unit and energy:**
  - MGU-H removed; ICE output about 400 kW; MGU-K up from 120 kW to 350 kW.
  - Recovery more than 8 MJ per lap (vs 4 MJ previously).
  - Advanced Sustainable Fuel.

  [formula1.com](https://www.formula1.com/en/latest/article/from-smaller-cars-to-a-bigger-budget-cap-12-rule-changes-you-need-to-know-about-in.56uUTFhB0z5j3iZfhC0rGP)
- **Overtake Mode:**
  - Extra +0.5 MJ recharge and an additional power profile.
  - One detection point per lap.
  - Available on the next lap if within 1 s of the car ahead at detection.
  - "Boost" deployment is at the driver's discretion.

  [formula1.com](https://www.formula1.com/en/latest/article/from-smaller-cars-to-a-bigger-budget-cap-12-rule-changes-you-need-to-know-about-in.56uUTFhB0z5j3iZfhC0rGP)
- **Active aero:**
  - Straight Mode (rear wing plus upper front-wing elements) applies automatically on every dry lap in "SM" zones.
  - Zones are shorter, with only the front wing moving, in low grip.

  [formula1.com](https://www.formula1.com/en/latest/article/from-smaller-cars-to-a-bigger-budget-cap-12-rule-changes-you-need-to-know-about-in.56uUTFhB0z5j3iZfhC0rGP)
- **Chassis and cost cap:**
  - Wheelbase 3,400 mm; floor 100 mm narrower; minimum weight 768 kg.
  - Tyres 25 mm (front) and 30 mm (rear) narrower.
  - Cost cap $215m; PU cost cap $130m.

  [formula1.com](https://www.formula1.com/en/latest/article/from-smaller-cars-to-a-bigger-budget-cap-12-rule-changes-you-need-to-know-about-in.56uUTFhB0z5j3iZfhC0rGP)
- **PU allocations and penalties:**
  - Penalty-free 2026 limits: ICE 4, TC 4, MGU-K 3, ES 3, PU-CE 3, PU-ANC 6, exhaust 4.
  - 10-place drop for the first extra element of each type, then 5.
  - Kept for 2027 and 2028.

  [RacingNews365](https://racingnews365.com/fia-confirm-future-f1-engine-penalty-rules-after-2026-change); [RacingNews365](https://racingnews365.com/fia-scraps-removal-of-f1-power-unit-rule-change-after-tweaks-to-regulations); formula1.com states the ICE allowance as "3 (+1)" — [formula1.com](https://www.formula1.com/en/latest/article/the-beginners-guide-to-f1-power-unit-penalties.2TSy7BFgEvdNLojGLWS3F1)
- **Official regulation texts:**
  - Section B Sporting Iss 05 (2026-02-27) — [FIA PDF](https://www.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_b_sporting_-_iss_05_-_2026-02-27.pdf)
  - PU Sporting Regulations (Issue 3, 2023-10-25) — [FIA PDF](https://FIA.com/sites/default/files/fia_2026_formula_1_sporting_regulations_pu_-_issue_3_-_2023-10-25.pdf)
  - In-season amendments come through F1 Commission / WMSC media statements, e.g. 18 Feb 2026 and 2 Jun 2026 — [FIA](https://www.fia.com/news/formula-1-commission-meeting-18022026-media-statement); [FIA](https://www.fia.com/news/formula-1-commission-meeting-020626-media-statement); [FIA amendments statement](https://www.fia.com/news/fia-statement-amendments-2026-f1-regulations)
- **2027–2028 changes.** The WMSC ratified F1 regulatory changes for 2027 and 2028 — [formula1.com](https://www.formula1.com/en/latest/article/fias-wmsc-ratifies-f1-regulatory-changes-for-2027-and-2028.ACyRcPvBKo8LRiOleCSJU). A December 2025 WMSC meeting changed practice sessions and wet-weather controls — [PlanetF1](https://www.planetf1.com/news/fia-world-motor-sport-council-meeting-decemeber-2025-rule-changes)
- **Volume of PU changes.** "New PU elements for this Competition" documents rose to 50 in 2026, from 30 in 2024 and 34 in 2025. "Infringement – PU elements" (penalty) documents were 12 in 2026 vs 9 in each of 2024/2025 — [local FIA index](../../data/raw/fia/index/)

### Inferences
- **Overtake Mode** replaces DRS, so DRS-zone features (count, length) from 2018–2025 do not transfer. Use "SM zone" layout plus `overtakes` (OpenF1) or position-change counts to rebuild an "overtaking difficulty per circuit" prior for 2026, with pre-2026 values as a weak prior.
- **PU usage** is published before FP1 and counted against known limits, so penalty risk can be predicted before the weekend. This matters at the late-season rounds of 2026 and at 2027 Bahrain (the target), where allocations reset.
- **Team press previews and FIA press conferences** are unstructured text. They have low marginal value relative to the cost of NLP, except for explicit upgrade statements, which Car Presentation Submissions already cover formally. No structured official feed for them was found.

### Gaps
- The official FIA wording of Overtake Mode and Straight Mode (Technical Regulations Section C) was not read directly. The figures above come from formula1.com.
- No official energy-deployment or battery-state data was found publicly. The public car_data has no such channel (DRS is always 0 in 2026).
- ADUO (Additional Development and Upgrade Opportunities for PU manufacturers) status documents were not located on fia.com. The project memory notes the ADUO list as empty.
- Team press releases: no structured or official aggregated feed was researched in depth.
