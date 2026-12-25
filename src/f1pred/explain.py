"""Plain-language explanations of a prediction, for the app's "Why?" tab.

The ranking score is a blend of two models (LightGBM and XGBoost), each z-scored within
the race. SHAP splits each model's score into one contribution per input; the same
blend of those contributions splits the final score exactly:

    contribution_k = w * (shap_lgb_k - mean_lgb_k) / sd_lgb + (1 - w) * (shap_xgb_k - mean_xgb_k) / sd_xgb

(means and standard deviations over the drivers of the race), and they add up to the
driver's score. To make them readable they are converted to finishing places with the
race's own link between score and simulated expected position (a straight-line fit):
"+2.1 places" means the factor moves the driver about two places up the order compared
with an average driver of this race.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

# --------------------------------------------------------------------------- vocabulary
GROUPS = {
    "car": "Car speed",
    "driver": "Driver skill and form",
    "practice": "This weekend: practice",
    "quali": "This weekend: qualifying and grid",
    "sprint": "This weekend: sprint",
    "reliability": "Reliability",
    "upgrades": "Car upgrades",
    "track": "Track and conditions",
    "data": "How much data there is",
}


@dataclass(frozen=True)
class F:
    label: str
    group: str
    fmt: str = "num"        # how to write the value, see value_text()
    level: str = "driver"   # driver / team / race (same value for every driver)


def _corner(speed: str, where: str, group: str, level: str) -> F:
    return F(f"Speed in {speed} corners ({where})", group, "z", level)


FEATURES: dict[str, F] = {
    # car
    "team_q_best_pct_ewm": F("Car's one-lap speed in recent qualifying sessions", "car", "gap_fastest", "team"),
    "team_q_best_pct_ewm_rank": F("Car's one-lap speed, rank in this race", "car", "rank", "team"),
    "team_r_median_corr_pct_ewm": F("Car's race pace in recent races", "car", "gap_fastest", "team"),
    "team_r_median_corr_pct_ewm_rank": F("Car's race pace, rank in this race", "car", "rank", "team"),
    "elo_car": F("Car strength rating from past results", "car", "rating", "team"),
    "test_best_pct": F("Car's best lap in pre-season testing", "car", "gap_fastest", "team"),
    "team_corner_z_slow_ewm": _corner("slow", "recent races", "car", "team"),
    "team_corner_z_medium_ewm": _corner("medium", "recent races", "car", "team"),
    "team_corner_z_fast_ewm": _corner("fast", "recent races", "car", "team"),
    "team_v_max_z_ewm": F("Car's top speed in recent races", "car", "z", "team"),
    "team_t_200_280_z_ewm": F("Car's time to accelerate from 200 to 280 km/h", "car", "z_time", "team"),
    "team_brake_rel_m_ewm": F("How late the car can brake", "car", "num", "team"),
    "pu_v_max_z_ewm": F("Engine: top speed of all cars using it", "car", "z", "team"),
    "pu_t_200_280_z_ewm": F("Engine: acceleration of all cars using it", "car", "z_time", "team"),
    "team_sim_resid_ewm": F("Car's speed at tracks like this one, compared with its usual level", "car", "num", "team"),
    "team_beta_rel_ewm": F("Car's tyre wear in races (time lost per lap)", "car", "num", "team"),
    "track_fit_corners": F("How well the car's cornering suits this track", "car", "num", "team"),
    "track_fit_straight": F("How well the car's top speed suits this track", "car", "num", "team"),
    # driver
    "elo": F("Overall rating (driver and car) from past results", "driver", "rating"),
    "elo_driver": F("Driver rating from past results", "driver", "rating"),
    "elo_rank": F("Overall rating, rank in this race", "driver", "rank"),
    "S_ewm": F("Driver form in recent races (compared with teammate and car)", "driver", "z"),
    "S_ewm_rank": F("Driver form, rank in this race", "driver", "rank"),
    "c_quali_ewm": F("Qualifying against the teammate, recent races", "driver", "z"),
    "c_race_ewm": F("Race pace against the teammate, recent races", "driver", "z"),
    "tm_best_pct_ewm": F("Qualifying gap to the teammate, recent races", "driver", "gap_teammate"),
    "tm_median_corr_pct_ewm": F("Race pace gap to the teammate, recent races", "driver", "gap_teammate"),
    "driver_sim_S_ewm": F("Driver form at tracks like this one", "driver", "z"),
    "gain_rel_ewm": F("Places usually gained on the first lap", "driver", "places"),
    "starts": F("Career race starts", "driver", "count_races"),
    "team_change": F("Changed team since the last race", "driver", "yesno"),
    # reliability
    "team_dnf_f_ewm": F("Team's retirement rate in recent seasons", "reliability", "share", "team"),
    "sprint_dnf": F("Retired in this weekend's sprint", "reliability", "yesno"),
    # practice
    "fp_best_pct": F("Best lap in practice", "practice", "gap_fastest"),
    "fp_tm_best_pct": F("Best practice lap against the teammate", "practice", "gap_teammate"),
    "fp_top_speed_z": F("Top speed in practice", "practice", "z"),
    "fp_n_laps": F("Laps driven in practice", "practice", "count_laps"),
    "fp_lr_pct": F("Race-simulation pace in practice (long runs)", "practice", "gap_fastest"),
    "fp_tm_lr_pct": F("Race-simulation pace against the teammate", "practice", "gap_teammate"),
    "fp_lr_laps": F("Laps on race-simulation runs in practice", "practice", "count_laps"),
    "fp_team_lr_pct": F("Team's best race-simulation pace in practice", "practice", "gap_fastest", "team"),
    "fp_corner_z_slow": _corner("slow", "practice", "practice", "driver"),
    "fp_corner_z_medium": _corner("medium", "practice", "practice", "driver"),
    "fp_corner_z_fast": _corner("fast", "practice", "practice", "driver"),
    # qualifying and grid
    "q_position": F("Qualifying position", "quali", "position"),
    "grid": F("Starting position", "quali", "position"),
    "grid_penalty": F("Grid places lost to penalties", "quali", "penalty"),
    "pit_lane_start": F("Starts from the pit lane", "quali", "yesno"),
    "q_best_pct": F("Qualifying lap", "quali", "gap_pole"),
    "q_ideal_pct": F("Best possible qualifying lap (best sectors put together)", "quali", "gap_pole"),
    "q_tm_best_pct": F("Qualifying lap against the teammate", "quali", "gap_teammate"),
    "q_wet": F("Qualifying was wet", "quali", "yesno", "race"),
    "wet_mismatch": F("Qualifying weather differs from the race forecast", "quali", "yesno", "race"),
    "sq_best_pct": F("Sprint qualifying lap", "sprint", "gap_pole"),
    # sprint
    "sprint_position": F("Sprint race result", "sprint", "position"),
    "sprint_pace_pct": F("Race pace in the sprint", "sprint", "gap_fastest"),
    # upgrades
    "upg_perf_n": F("Performance upgrades brought to this race", "upgrades", "count_parts", "team"),
    "upg_floor": F("New floor at this race", "upgrades", "count_parts", "team"),
    "upg_front_wing": F("New front wing at this race", "upgrades", "count_parts", "team"),
    "upg_rear_wing": F("New rear wing at this race", "upgrades", "count_parts", "team"),
    "upg_sidepod_bodywork": F("New bodywork at this race", "upgrades", "count_parts", "team"),
    "upg_major": F("Major upgrade package at this race", "upgrades", "yesno", "team"),
    "upg_season_n": F("Performance upgrades so far this season", "upgrades", "count_parts", "team"),
    "fia_doc_known": F("Upgrade list already published by the FIA", "upgrades", "yesno", "race"),
    # track and conditions (the same for every driver; they matter through other factors)
    "circuit_k_pct": F("Lap time gained per lap as fuel burns off, at this track", "track", "num", "race"),
    "circuit_brake_share": F("Share of the lap spent braking here", "track", "share", "race"),
    "circuit_full_throttle_share": F("Share of the lap at full throttle here", "track", "share", "race"),
    "circuit_lap_m": F("Lap length", "track", "metres", "race"),
    "circuit_share_slow": F("Share of slow corners here", "track", "share", "race"),
    "circuit_share_medium": F("Share of medium-speed corners here", "track", "share", "race"),
    "circuit_share_fast": F("Share of fast corners here", "track", "share", "race"),
    "circuit_v_max": F("Top speed reached here", "track", "kmh", "race"),
    "circuit_v_mean": F("Average speed here", "track", "kmh", "race"),
    "sc_rate": F("Chance of a safety car", "track", "share", "race"),
    "pit_loss_s": F("Time lost by a pit stop here", "track", "seconds", "race"),
    "season_round": F("Round of the season", "track", "round", "race"),
    "wx_temperature_2m": F("Forecast air temperature", "track", "celsius", "race"),
    "wx_track_temp_est": F("Expected track temperature", "track", "celsius", "race"),
    "wx_precipitation": F("Forecast rain", "track", "mm", "race"),
    "wx_rain": F("Rain expected during the race", "track", "yesno", "race"),
    "wx_wind_speed_10m": F("Forecast wind", "track", "kmh", "race"),
    "wx_relative_humidity_2m": F("Forecast humidity", "track", "percent", "race"),
    "wx_cloud_cover": F("Forecast cloud cover", "track", "percent", "race"),
    "wx_air_density": F("Air density (thinner air means less engine power)", "track", "density", "race"),
    "wx_lead_days": F("Days between the weather forecast and the race", "track", "days", "race"),
    "wx_synthetic": F("Weather forecast reconstructed (older seasons)", "track", "yesno", "race"),
}
for _n, _what in (("S_n", "driver form"), ("c_quali_n", "qualifying against the teammate"),
                  ("c_race_n", "race pace against the teammate"), ("tm_best_pct_n", "qualifying gaps"),
                  ("tm_median_corr_pct_n", "race pace gaps"), ("team_q_best_pct_n", "the car's one-lap speed"),
                  ("team_r_median_corr_pct_n", "the car's race pace")):
    FEATURES[_n] = F(f"Amount of recent data on {_what}", "data", "num",
                     "team" if _n.startswith("team") else "driver")


def describe(feature: str) -> F:
    return FEATURES.get(feature, F(feature.replace("_", " "), "data", "num"))


def _rank_words(r: int, n: int, what: str) -> str:
    if r == 1:
        return f"best of {n} {what}"
    if r == n:
        return f"worst of {n} {what}"
    return f"{_ordinal(r)} best of {n} {what}"


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def value_text(feature: str, v) -> str:
    """The value in words and units."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "not known yet"
    f, v = describe(feature).fmt, float(v)
    if f == "gap_fastest":
        return "the fastest" if abs(v) < 0.005 else f"{v:.2f}% slower than the fastest"
    if f == "gap_pole":
        return "pole position pace" if abs(v) < 0.005 else f"{v:.2f}% slower than pole"
    if f == "gap_teammate":
        if abs(v) < 0.005:
            return "level with the teammate"
        return f"{abs(v):.2f}% {'faster' if v < 0 else 'slower'} than the teammate"
    if f == "z":
        word = ("far above" if v > 1 else "above" if v > 0.25 else "about" if v >= -0.25
                else "below" if v >= -1 else "far below")
        return f"{word} average"
    if f == "z_time":  # a time: lower is better
        return "quicker than average" if v < -0.25 else "slower than average" if v > 0.25 else "about average"
    if f == "rating":
        return f"{v:+.0f} points against an average entry"
    if f == "rank":
        return f"{_ordinal(int(round(v)))} in the field"
    if f == "position":
        return f"P{int(round(v))}"
    if f == "penalty":
        return "none" if v == 0 else f"{v:+.0f} places"
    if f == "places":
        return f"{v:+.1f} places compared with others starting there"
    if f == "yesno":
        return "yes" if v >= 0.5 else "no"
    if f == "share":
        return f"{v:.0%}"
    if f == "percent":
        return f"{v:.0f}%"
    if f == "count_races":
        return f"{v:.0f} races"
    if f == "count_laps":
        return f"{v:.0f} laps"
    if f == "count_parts":
        return f"{v:.0f}"
    if f == "metres":
        return f"{v / 1000:.2f} km"
    if f == "kmh":
        return f"{v:.0f} km/h"
    if f == "seconds":
        return f"{v:.0f} s"
    if f == "celsius":
        return f"{v:.0f} °C"
    if f == "mm":
        return f"{v:.1f} mm"
    if f == "density":
        return f"{v:.3f} kg/m³"
    if f == "days":
        return f"{v:.0f} day{'s' if v != 1 else ''}"
    if f == "round":
        return f"round {v:.0f}"
    return ""  # no natural unit: the comparison with the field says it


# --------------------------------------------------------------------------- numbers
def contributions(ens, X: pd.DataFrame) -> pd.DataFrame:
    """drivers x features: each input's share of the blended ranking score (exact)."""
    import shap

    M = X.reindex(columns=ens.cols).astype(float)
    a = shap.TreeExplainer(ens.lgb_model).shap_values(M.to_numpy())
    b = ens.xgb_model.predict(xgb.DMatrix(M.to_numpy(), feature_names=ens.cols, missing=np.nan),
                              pred_contribs=True)[:, :-1]  # last column: bias
    sa, sb = ens.lgb_model.predict(M.to_numpy()), b.sum(axis=1)
    sd_a = sa.std(ddof=1) or 1.0
    sd_b = sb.std(ddof=1) or 1.0
    w = ens.cfg.w_lgb
    C = w * (a - a.mean(axis=0)) / sd_a + (1 - w) * (b - b.mean(axis=0)) / sd_b
    return pd.DataFrame(C, index=X.Driver.to_numpy(), columns=ens.cols)


def places_per_point(score: np.ndarray, exp_position: np.ndarray) -> float:
    """Finishing places gained per unit of score in this race (straight-line fit)."""
    slope = np.polyfit(score, exp_position, 1)[0]
    return float(-slope) if slope < 0 else 0.0


def explain(ens, X: pd.DataFrame, score: np.ndarray, exp_position: np.ndarray) -> pd.DataFrame:
    """Long table, one row per driver and input: label, group, value in words, how it
    compares with the field, and its effect in finishing places (+ = up the order)."""
    C = contributions(ens, X)
    k = places_per_point(score, exp_position)
    rows = []
    teams = X.Team.to_numpy()
    for feat in C.columns:
        d = describe(feat)
        vals = X[feat].astype(float).to_numpy() if feat in X else np.full(len(X), np.nan)
        effect = C[feat].to_numpy() * k
        # which direction counts as better, read from the model itself for this race
        ok = np.isfinite(vals)
        better_high = None
        if ok.sum() >= 3 and np.nanstd(vals[ok]) > 0 and np.std(effect[ok]) > 0:
            better_high = np.corrcoef(vals[ok], effect[ok])[0, 1] > 0
        for i, drv in enumerate(C.index):
            cmp = ""
            if d.level != "race" and better_high is not None and ok[i]:
                if d.level == "team":
                    tv = pd.Series(vals[ok], index=teams[ok]).groupby(level=0).first()
                    r = int((tv > vals[i]).sum() + 1) if better_high else int((tv < vals[i]).sum() + 1)
                    cmp = _rank_words(r, len(tv), "teams")
                else:
                    r = int((vals[ok] > vals[i]).sum() + 1) if better_high else int((vals[ok] < vals[i]).sum() + 1)
                    cmp = _rank_words(r, int(ok.sum()), "drivers")
            elif d.level == "race":
                cmp = "same for every driver at this race"
            rows.append(dict(Driver=drv, feature=feat, label=d.label, group=GROUPS[d.group],
                             value=None if not ok[i] else round(float(vals[i]), 4),
                             value_text=value_text(feat, vals[i] if ok[i] else None), compare=cmp,
                             shap=round(float(C[feat].iat[i]), 4), places=round(float(effect[i]), 3)))
    return pd.DataFrame(rows)


def baseline_position(exp_position: np.ndarray) -> float:
    """The starting point of the explanation: the expected position of an average
    driver of this race."""
    return float(np.mean(exp_position))
