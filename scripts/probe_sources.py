"""Phase-0 probes: Open-Meteo archived forecasts and one FIA Car Presentation PDF.

Writes raw responses under data/raw/openmeteo and data/raw/fia, and a short
summary to stdout. FIA requests respect robots.txt Crawl-delay (10 s).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pdfplumber
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = "f1-race-prediction-research/0.1 (student project; python-requests)"

# Yas Marina, Abu Dhabi GP 2026 (round 23), race 2026-12-06 13:00 UTC
CIRCUIT = dict(name="yas_marina", lat=24.4672, lon=54.6031)
RACE_DAY = "2026-12-06"
HOURLY = ["temperature_2m", "relative_humidity_2m", "surface_pressure", "precipitation",
          "precipitation_probability", "wind_speed_10m", "wind_direction_10m", "cloud_cover"]


def openmeteo():
    out = RAW / "openmeteo"
    out.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers["User-Agent"] = UA

    # 1) Historical Forecast API: stitched from the first hours of each model run
    t = time.time()
    r = s.get("https://historical-forecast-api.open-meteo.com/v1/forecast", timeout=30, params=dict(
        latitude=CIRCUIT["lat"], longitude=CIRCUIT["lon"], start_date=RACE_DAY, end_date=RACE_DAY,
        hourly=",".join(HOURLY), timezone="UTC"))
    r.raise_for_status()
    (out / f"histforecast_{CIRCUIT['name']}_{RACE_DAY}.json").write_text(r.text)
    h = r.json()["hourly"]
    i = h["time"].index(f"{RACE_DAY}T13:00")
    print(f"[historical-forecast] {time.time()-t:.2f}s, {len(r.content)} B; race hour 13:00 UTC:",
          {k: h[k][i] for k in HOURLY})

    # 2) Previous Runs API: what the forecast said N days before (leak-free inputs)
    vars_prev = [f"{v}_previous_day{d}" for v in ("temperature_2m", "precipitation", "wind_speed_10m")
                 for d in (1, 3)]
    t = time.time()
    r = s.get("https://previous-runs-api.open-meteo.com/v1/forecast", timeout=30, params=dict(
        latitude=CIRCUIT["lat"], longitude=CIRCUIT["lon"], start_date=RACE_DAY, end_date=RACE_DAY,
        hourly=",".join(["temperature_2m"] + vars_prev), timezone="UTC"))
    if r.ok:
        (out / f"previousruns_{CIRCUIT['name']}_{RACE_DAY}.json").write_text(r.text)
        h = r.json()["hourly"]
        i = h["time"].index(f"{RACE_DAY}T13:00")
        print(f"[previous-runs] {time.time()-t:.2f}s; race hour:",
              {k: h.get(k, [None] * 24)[i] for k in ["temperature_2m"] + vars_prev})
    else:
        print("[previous-runs] HTTP", r.status_code, r.text[:200])


def fia():
    out = RAW / "fia" / "2026"
    out.mkdir(parents=True, exist_ok=True)
    url = ("https://www.fia.com/system/files/decision-document/"
           "2026_abu_dhabi_grand_prix_-_car_presentation_submissions.pdf")
    pdf_path = out / "2026_abu_dhabi_grand_prix_-_car_presentation_submissions.pdf"
    if not pdf_path.exists():
        time.sleep(10)  # robots.txt Crawl-delay: 10
        t = time.time()
        r = requests.get(url, headers={"User-Agent": UA}, timeout=60)
        r.raise_for_status()
        if not r.content.startswith(b"%PDF"):
            raise RuntimeError("FIA response is not a PDF")
        pdf_path.write_bytes(r.content)
        print(f"[fia] downloaded {len(r.content)/1e6:.2f} MB in {time.time()-t:.1f}s")
    with pdfplumber.open(pdf_path) as pdf:
        n_tables, sample, text_len = 0, None, 0
        for page in pdf.pages:
            text_len += len(page.extract_text() or "")
            for tb in page.extract_tables():
                n_tables += 1
                if sample is None and tb and len(tb) > 1:
                    sample = tb[:4]
        first = (pdf.pages[0].extract_text() or "")[:600]
        print(f"[fia] pages={len(pdf.pages)} tables={n_tables} text_chars={text_len}")
        print("[fia] page-1 text excerpt:\n" + first)
        print("[fia] first table rows:", json.dumps(sample, ensure_ascii=False)[:800])


if __name__ == "__main__":
    openmeteo()
    fia()
