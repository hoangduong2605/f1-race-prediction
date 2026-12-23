# Data license

The code in this repository is MIT-licensed (see [LICENSE](LICENSE)). The data files are
**not** covered by the MIT License. They are derived from third-party sources and keep
those sources' terms.

## Which files are data

- `data/features/` (features and per-session summaries, including race results)
- `data/models/` (backtest predictions, simulation outputs, tuned settings)
- `predictions/` (published predictions, scores, form history, backtest metrics)
- `docs/img/`, `notebooks/figures/` and the outputs saved inside `notebooks/*.ipynb`
- the figures and tables in `reports/`
- `src/f1pred/static/*.csv` (calendar and entry-list corrections)

Raw downloads (`data/raw/`, `data/cache/`) are not in the repository.

## License of the data files

To the extent I hold any rights in them, the data files are released under
**[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/)**.
That is the license of the Jolpica-F1 data that the results, standings and schedules
come from. Anything you build from these files must also be non-commercial, credit the
sources below and use the same license.

This grants nothing over material that belongs to someone else. In particular, Formula 1
timing data and FIA documents remain the property of their owners (see below).

## Sources and their terms

| Source | Used for | Terms |
|---|---|---|
| [Jolpica-F1](https://github.com/jolpica/jolpica-f1) (Ergast successor) | results, qualifying, sprint, pit stops, schedule | Data is CC BY-NC-SA 4.0; non-commercial use only; reselling or repackaging it for paid access is prohibited ([terms](https://github.com/jolpica/jolpica-f1/blob/main/TERMS.md)) |
| Formula 1 live timing, through [FastF1](https://github.com/theOehrly/Fast-F1) | lap times, telemetry, session weather, race control messages | The timing data belongs to the Formula 1 companies. Only derived summaries are stored, for non-commercial educational use. FastF1 itself is MIT-licensed software |
| [Open-Meteo](https://open-meteo.com/) | archived forecasts, ERA5 reanalysis, live forecasts | CC BY 4.0. Weather data by [Open-Meteo.com](https://open-meteo.com/) |
| [FIA decision documents](https://www.fia.com/documents) | car upgrade declarations | Documents belong to the FIA and are not republished; only derived facts (which team declared which upgrade, when) are stored |

## Non-commercial project

This is an unofficial, non-commercial educational project. It is not associated in any
way with the Formula 1 companies or the FIA. F1, FORMULA ONE and related marks are
trademarks of Formula One Licensing B.V.

If you want to use the data commercially, get it from the original sources under their
commercial terms. Do not use these files.
