"""Project paths. Raw data and caches stay out of git (see .gitignore)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
CACHE = DATA / "cache" / "fastf1"
PROCESSED = DATA / "processed"
FEATURES = DATA / "features"
LOGS = ROOT / "logs"
