"""FIA Formula 1 decision documents: index, Car Presentation Submissions PDFs, parser.

Site layout (checked 2026-12-20):
    championship page  -> <select> of season pages
    season page        -> one block per event, documents behind
                          /decision-document-list/ajax/<event_id> (Drupal AJAX JSON)
    document row       -> <li class="document-row"> with href, title and
                          "Published on dd.mm.yy HH:MM CET"

robots.txt asks for Crawl-delay: 10, which `Fetcher` enforces for every request.
The publication time is the leak-safe availability time of a document. The site
labels it "CET"; we read it as fixed UTC+1, which is the later of the two possible
readings in summer, so a document is never treated as available too early.

Raw files (never deleted, never committed):
    data/raw/fia/index/<year>.json                event list + document rows
    data/raw/fia/<year>/<file>.pdf                downloaded PDFs
    data/raw/fia/checkpoint.json                  done / failed per unit of work
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote, urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

from f1pred.paths import RAW

BASE = "https://www.fia.com"
CHAMPIONSHIP = BASE + "/documents/championships/fia-formula-one-world-championship-14"
USER_AGENT = "f1-race-prediction-research/0.1 (student project; python-requests)"
CRAWL_DELAY = 10.0
FIA_DIR = RAW / "fia"
CET = timezone(timedelta(hours=1))

log = logging.getLogger("fia")


# --------------------------------------------------------------------------- fetching
class Fetcher:
    """GET with a global Crawl-delay, retries and backoff on 429/5xx."""

    def __init__(self, delay: float = CRAWL_DELAY):
        self.delay = delay
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._last = 0.0
        self._lock = threading.Lock()
        self.requests = 0

    def get(self, url: str, *, attempts: int = 4) -> requests.Response:
        for k in range(attempts):
            with self._lock:
                wait = self._last + self.delay - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            self.requests += 1
            try:
                r = self.session.get(url, timeout=(20, 120))
            except requests.RequestException as e:
                log.warning("GET %s failed (%s), retry %d", url, e, k + 1)
                time.sleep(60 * (k + 1))
                continue
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                pause = int(r.headers.get("Retry-After", 0) or 0) or 300 * (k + 1)
                log.warning("HTTP %s on %s, waiting %ds", r.status_code, url, pause)
                time.sleep(pause)
                continue
            r.raise_for_status()
        raise RuntimeError(f"giving up on {url}")


# --------------------------------------------------------------------------- index
def parse_published(text: str) -> datetime | None:
    m = re.search(r"(\d{2})\.(\d{2})\.(\d{2})\s+(\d{2}):(\d{2})", text or "")
    if not m:
        return None
    d, mo, y, h, mi = map(int, m.groups())
    return datetime(2000 + y, mo, d, h, mi, tzinfo=CET).astimezone(timezone.utc)


def parse_document_rows(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for li in soup.select("li.document-row"):
        a = li.find("a", href=True)
        if a is None:
            continue
        title = a.select_one(".title")
        pub = a.select_one(".published")
        pub_text = pub.get_text(" ", strip=True) if pub else ""
        ts = parse_published(pub_text)
        rows.append(dict(
            title=re.sub(r"\s+", " ", title.get_text(" ", strip=True)) if title else "",
            url=urljoin(BASE, a["href"]),
            published_raw=pub_text,
            published_utc=ts.isoformat() if ts else None,
        ))
    return rows


def season_urls(fetcher: Fetcher) -> dict[int, str]:
    soup = BeautifulSoup(fetcher.get(CHAMPIONSHIP).text, "html.parser")
    out = {}
    for opt in soup.select("select option"):
        m = re.search(r"/season/season-(\d{4})-\d+$", opt.get("value") or "")
        if m:
            out[int(m.group(1))] = urljoin(BASE, opt["value"])
    return out


def season_events(fetcher: Fetcher, url: str) -> list[dict]:
    """Events of a season page in page order (latest first), with their list ids."""
    html = fetcher.get(url).text
    soup = BeautifulSoup(html, "html.parser")
    events = []
    for wrap in soup.select(".event-wrapper"):
        t = wrap.select_one(".event-title")
        link = wrap.find(href=re.compile(r"decision-document-list/nojs/\d+"))
        if t is None:
            continue
        if link is not None:
            eid = re.search(r"/(\d+)$", link["href"]).group(1)
        else:  # the open (latest) event lists its documents inline: <ul class="... data-id-N">
            inline = wrap.find(class_=re.compile(r"data-id-\d+"))
            if inline is None:
                continue
            eid = re.search(r"data-id-(\d+)", " ".join(inline["class"])).group(1)
        events.append(dict(event=re.sub(r"\s+", " ", t.get_text(" ", strip=True)), event_id=eid))
    return events


def event_documents(fetcher: Fetcher, event_id: str) -> list[dict]:
    r = fetcher.get(f"{BASE}/decision-document-list/ajax/{event_id}")
    rows = []
    for cmd in r.json():
        data = cmd.get("data")
        if isinstance(data, str) and "document-row" in data:
            rows.extend(parse_document_rows(data))
    return rows


# --------------------------------------------------------------------------- checkpoint
class Checkpoint:
    def __init__(self, path: Path = FIA_DIR / "checkpoint.json"):
        self.path = path
        self.state = json.loads(path.read_text()) if path.exists() else {}

    def done(self, key: str) -> bool:
        return self.state.get(key, {}).get("status") == "done"

    def mark(self, key: str, status: str, **info) -> None:
        prev = self.state.get(key, {})
        self.state[key] = dict(status=status, attempts=prev.get("attempts", 0) + 1,
                               updated=datetime.now(timezone.utc).isoformat(timespec="seconds"), **info)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, sort_keys=True))
        tmp.replace(self.path)


def is_car_presentation(title: str) -> bool:
    """"Car Presentation Submissions" (not the "Car Presentation and Display Procedure")."""
    t = title.lower()
    return "car presentation" in t and "submission" in t


def index_season(fetcher: Fetcher, ckpt: Checkpoint, year: int, url: str) -> dict:
    """Build or extend data/raw/fia/index/<year>.json. Finished seasons are reused."""
    path = FIA_DIR / "index" / f"{year}.json"
    idx = json.loads(path.read_text()) if path.exists() else {"year": year, "events": {}}
    if True:  # one request: picks up events added since the last run
        events = season_events(fetcher, url)
        idx["event_order"] = [e["event_id"] for e in events]
        for e in events:
            idx["events"].setdefault(e["event_id"], {"event": e["event"], "documents": None})
    for eid in idx["event_order"]:
        key = f"index/{year}/{eid}"
        if ckpt.done(key) and idx["events"][eid]["documents"] is not None:
            continue
        try:
            docs = event_documents(fetcher, eid)
            idx["events"][eid]["documents"] = docs
            ckpt.mark(key, "done", n_docs=len(docs))
            log.info("index %d %-28s %3d docs", year, idx["events"][eid]["event"], len(docs))
        except Exception as e:  # keep going, retried next run
            ckpt.mark(key, "failed", error=str(e)[:300])
            log.warning("index %d %s failed: %s", year, eid, e)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(idx, indent=1, ensure_ascii=False))
    if all(ckpt.done(f"index/{year}/{eid}") for eid in idx["event_order"]):
        ckpt.mark(f"index/{year}", "done", n_events=len(idx["event_order"]))
    return idx


def download_pdfs(fetcher: Fetcher, ckpt: Checkpoint, idx: dict, select=is_car_presentation) -> None:
    year = idx["year"]
    for eid in idx["event_order"]:
        for doc in idx["events"][eid]["documents"] or []:
            if not select(doc["title"]):
                continue
            name = unquote(doc["url"].rsplit("/", 1)[-1])
            dest = FIA_DIR / str(year) / name
            key = f"pdf/{year}/{name}"
            if ckpt.done(key) and dest.exists():
                continue
            try:
                r = fetcher.get(doc["url"])
                if not r.content.startswith(b"%PDF"):
                    raise ValueError("response is not a PDF")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(r.content)
                ckpt.mark(key, "done", bytes=len(r.content))
                log.info("pdf   %d %s (%.1f MB)", year, name, len(r.content) / 1e6)
            except Exception as e:
                ckpt.mark(key, "failed", error=str(e)[:300])
                log.warning("pdf %s failed: %s", name, e)


# --------------------------------------------------------------------------- parsing
REGIONS = [  # first match wins; order matters (e.g. "beam wing" before "rear wing")
    ("floor", r"floor|diffuser|plank|skid|fence|edge wing|floor edge|tea tray|venturi"),
    ("front_wing", r"front wing|nose|fw "),
    ("rear_wing", r"beam wing|rear wing|rw |drs|endplate"),
    ("sidepod_bodywork", r"sidepod|side pod|engine cover|bodywork|coke|shark|inlet|louvre|louver"),
    ("cooling", r"cooling|radiator|exit|outlet|gill"),
    ("suspension", r"suspension|wishbone|push ?rod|pull ?rod|upright|track rod|steering"),
    ("brakes", r"brake|drum|duct|wheel|corner"),
    ("halo_mirror", r"halo|mirror|cockpit|chassis"),
]


def classify_region(component: str) -> str:
    c = " " + (component or "").lower() + " "
    for name, pat in REGIONS:
        if re.search(pat, c):
            return name
    return "other"


def classify_reason(reason: str) -> str:
    r = (reason or "").lower()
    if "circuit" in r:
        return "circuit_specific"
    if "reliab" in r:
        return "reliability"
    if "performance" in r or "flow conditioning" in r or "local load" in r:
        return "performance"  # "Performance – Flow Conditioning" is often split over cells
    return "other"


@dataclass
class Update:
    team: str
    number: int
    component: str
    reason: str
    geometry: str
    description: str


def _team_name(text: str) -> str | None:
    """Team of a page: the line after "Car Presentation – <event>", or (early 2024
    documents print that header on the first team page only) a short first line that
    names a known team."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        if ln.lower().startswith("car presentation") and i + 1 < len(lines):
            return lines[i + 1]
    if lines and len(lines[0]) < 60 and not lines[0][0].isdigit() and team_lineage(lines[0]):
        return lines[0]
    return None


FIELDS = ("number", "component", "reason", "geometry", "description")


def parse_car_presentation(path: Path) -> tuple[list[Update], dict[str, bool]]:
    """Return (updates, teams) where teams maps team name -> submitted any update.

    Each team has its own page(s): the header line "Car Presentation – <event>",
    the team name, then either "No updates submitted" or a table. Table cells are
    spread over sparse columns; the first row of an item fixes which column holds
    which field, continuation rows (empty first cell) extend those fields.
    """
    import pdfplumber

    updates: list[Update] = []
    teams: dict[str, bool] = {}
    team = None
    cur: dict | None = None
    colmap: dict[int, str] = {}

    def flush():
        nonlocal cur
        if cur and team:
            clean = {k: re.sub(r"\s+", " ", cur.get(k) or "").strip() for k in FIELDS if k != "number"}
            updates.append(Update(team=team, number=cur["number"], **clean))
        cur = None

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages[1:]:  # page 0 is the cover note
            text = page.extract_text() or ""
            name = _team_name(text)
            if name and name != team:
                flush()
                team = name
                teams.setdefault(team, False)
            if team is None:
                continue
            for table in page.extract_tables():
                if not table or max(len(r) for r in table) < 5:
                    continue
                for row in table:
                    cells = [(i, (c or "").strip()) for i, c in enumerate(row)]
                    joined = " ".join(c for _, c in cells).lower()
                    if "primary reason" in joined or joined.startswith("updated") or "20, max 100" in joined \
                            or re.fullmatch(r"(component|update|version|\s)*", joined):
                        continue  # (repeated) header rows
                    first = cells[0][1] if cells else ""
                    if re.fullmatch(r"\d{1,2}", first):
                        flush()
                        filled = [(i, c) for i, c in cells if c]
                        cur = {"number": int(first)}
                        colmap = {}
                        for (i, c), field in zip(filled, FIELDS):
                            colmap[i] = field
                            if field != "number":
                                cur[field] = c
                        teams[team] = True
                    elif cur is not None and colmap:
                        for i, c in cells:
                            if not c or i == 0:
                                continue
                            near = min(colmap, key=lambda j: abs(j - i))
                            field = colmap[near]
                            if field != "number":
                                cur[field] = (cur.get(field, "") + " " + c).strip()
        flush()
    return updates, teams


# --------------------------------------------------------------------------- table
TEAM_KEYS = [  # order matters: "Racing Bulls" contains "Racing Bull"
    ("racing_bulls", r"racing bulls|\brb\b|alphatauri|toro rosso"),
    ("red_bull", r"red bull"),
    ("mclaren", r"mclaren"), ("mercedes", r"mercedes"), ("ferrari", r"ferrari"),
    ("williams", r"williams"), ("aston_martin", r"aston martin|racing point|force india"),
    ("haas", r"haas"), ("sauber_audi", r"audi|sauber|alfa romeo"), ("alpine", r"alpine|renault"),
    ("cadillac", r"cadillac"),
]


def team_lineage(name: str) -> str | None:
    n = (name or "").lower()
    for lin, pat in TEAM_KEYS:
        if re.search(pat, n):
            return lin
    return None


def _norm(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s.replace("grand prix", ""))


def updates_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(updates, submissions) from every downloaded Car Presentation PDF.

    updates:     one row per updated component: year, round, lineage, component,
                 region, reason, reason_class, available_utc
    submissions: one row per team and event, n_updates (0 = "No updates submitted"),
                 so a missing team means "document not available", not "no update"
    """
    import pandas as pd

    from f1pred import timeline

    ev = timeline.events()[["year", "round", "race_name"]]
    ups, subs = [], []
    for f in sorted((FIA_DIR / "index").glob("*.json")):
        idx = json.loads(f.read_text())
        year = idx["year"]
        names = {_norm(n): r for n, r in zip(ev[ev.year == year].race_name, ev[ev.year == year]["round"])}
        evy = timeline.events()[timeline.events().year == year]

        def by_date(ts):  # FIA and Jolpica names differ (São Paulo / Brazilian, Barcelona...)
            m = evy[(evy.race_start - pd.Timedelta("8D") <= ts) & (ts <= evy.race_start)]
            return int(m["round"].iat[0]) if len(m) == 1 else None

        for eid in idx["event_order"]:
            e = idx["events"][eid]
            rnd_name = names.get(_norm(e["event"]))
            for doc in e["documents"] or []:
                if not is_car_presentation(doc["title"]):
                    continue
                path = FIA_DIR / str(year) / unquote(doc["url"].rsplit("/", 1)[-1])
                rnd = rnd_name if rnd_name is not None else by_date(pd.Timestamp(doc["published_utc"]))
                if rnd is None or not path.exists():
                    log.warning("car presentation not matched to a round: %s %s", year, e["event"])
                    continue
                try:
                    updates, teams = parse_car_presentation(path)
                except Exception as ex:  # a broken PDF must not stop the table
                    log.warning("parse %s failed: %s", path.name, ex)
                    continue
                t = pd.Timestamp(doc["published_utc"])
                for team, any_up in teams.items():
                    lin = team_lineage(team)
                    n = sum(1 for u in updates if u.team == team)
                    subs.append(dict(year=year, round=rnd, team_fia=team, lineage=lin, n_updates=n,
                                     available_utc=t, document=path.name))
                for u in updates:
                    ups.append(dict(year=year, round=rnd, team_fia=u.team, lineage=team_lineage(u.team),
                                    number=u.number, component=u.component, region=classify_region(u.component),
                                    reason=u.reason, reason_class=classify_reason(u.reason),
                                    geometry=u.geometry, description=u.description, available_utc=t))
    U, S = pd.DataFrame(ups), pd.DataFrame(subs)
    if len(S):  # a team listed twice (two documents for one event): keep the first published
        S = S.sort_values("available_utc").drop_duplicates(["year", "round", "lineage"])
    return U, S
