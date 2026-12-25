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


def is_pu_document(title: str) -> bool:
    """Power unit usage documents: "PU elements used per driver up to now",
    "New PU elements for this Event/Competition", "Power Unit Information" (2026+)."""
    t = title.lower()
    return ("pu elements" in t or "power unit information" in t) and "infringement" not in t \
        and "offence" not in t and "decision" not in t


SELECTORS = {"car_presentation": is_car_presentation, "pu": is_pu_document}


def index_season(fetcher: Fetcher, ckpt: Checkpoint, year: int, url: str, refresh_latest: int = 0) -> dict:
    """Build or extend data/raw/fia/index/<year>.json. Finished seasons are reused.

    refresh_latest=N fetches the document lists of the N latest events again: during a
    race weekend the FIA keeps adding documents to an event already indexed."""
    path = FIA_DIR / "index" / f"{year}.json"
    idx = json.loads(path.read_text()) if path.exists() else {"year": year, "events": {}}
    if True:  # one request: picks up events added since the last run
        events = season_events(fetcher, url)
        idx["event_order"] = [e["event_id"] for e in events]
        for e in events:
            idx["events"].setdefault(e["event_id"], {"event": e["event"], "documents": None})
    latest = set(idx["event_order"][:refresh_latest])
    for eid in idx["event_order"]:
        key = f"index/{year}/{eid}"
        if ckpt.done(key) and idx["events"][eid]["documents"] is not None and eid not in latest:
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


# --------------------------------------------------------------------------- power unit usage
PU_ELEMENTS = ("ICE", "TC", "MGU-H", "MGU-K", "ES", "CE", "EXH", "ANC")
_PU_HEADER_TOKENS = {"ICE", "TC", "MGU", "-H", "-K", "MGU-H", "MGU-K", "ES", "CE", "EXH", "PU-", "PU-CE",
                     "PU-ANC", "ANC", "EX", "H"}


def _pu_element(name: str) -> str | None:
    n = name.upper().replace(" ", "")
    for pat, el in ((r"MGU-?H", "MGU-H"), (r"MGU-?K", "MGU-K"), (r"(PU-)?ANC", "ANC"), (r"EXH?", "EXH"),
                    (r"ICE", "ICE"), (r"TC", "TC"), (r"(PU-)?CE", "CE"), (r"ES", "ES")):
        if re.fullmatch(pat, n):
            return el
    return None


def parse_pu_usage(path: Path) -> pd.DataFrame:
    """"PU elements used per driver up to now": car, element, count (elements used so far).

    Columns are located by the x position of the header words, which wrap over two
    lines in some years ("MGU" above "-K"); each number goes to the nearest column."""
    import pdfplumber

    rows = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words = page.extract_words()
            lines: dict[int, list] = {}
            for w in words:
                lines.setdefault(round(w["top"] / 3), []).append(w)
            data = [sorted(ws, key=lambda w: w["x0"]) for _, ws in sorted(lines.items())
                    if re.fullmatch(r"\d{1,2}", sorted(ws, key=lambda w: w["x0"])[0]["text"])
                    and sum(re.fullmatch(r"\d{1,2}", w["text"]) is not None for w in ws) >= 6]
            if not data:
                continue
            top0 = data[0][0]["top"]
            head = [w for w in words if top0 - 40 < w["top"] < top0 - 2 and w["text"].upper() in _PU_HEADER_TOKENS]
            if head:  # only the header band itself, not the legend printed just above it
                band = max(w["top"] for w in head)
                head = [w for w in head if w["top"] >= band - 14]
            cols: list[list] = []
            for w in sorted(head, key=lambda w: (w["x0"] + w["x1"]) / 2):
                xc = (w["x0"] + w["x1"]) / 2
                if cols and abs(xc - cols[-1][0]) < 14:
                    cols[-1][1].append(w)
                else:
                    cols.append([xc, [w]])
            centers = []
            for xc, ws in cols:
                el = _pu_element("".join(w["text"] for w in sorted(ws, key=lambda w: w["top"])))
                if el:
                    centers.append((xc, el))
            if len(centers) < 5:
                continue
            first_col = min(c for c, _ in centers) - 12
            for ws in data:
                car = int(ws[0]["text"])
                for w in ws[1:]:
                    xc = (w["x0"] + w["x1"]) / 2
                    if xc < first_col or not re.fullmatch(r"\d{1,2}", w["text"]):
                        continue
                    d, el = min((abs(xc - c), el) for c, el in centers)
                    if d < 14:
                        rows.append(dict(car=car, element=el, count=int(w["text"])))
    return pd.DataFrame(rows, columns=["car", "element", "count"]).drop_duplicates(["car", "element"], keep="last")


_NEW_HEADER = re.compile(r"(?:with|using|use|fitted|fit)\s+an?\s+new\s+([a-z \-\n]+?)\s*\(([A-Za-z\-]+)\)[^:()]{0,80}:", re.I)
_NUM_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_LIMIT = re.compile(r"of\s+the\s+(?:[a-z]+\s+\((\d+)\)|(two|three|four|five|six|seven|eight|nine|ten))\s+(?:new\s+)?[a-z\-\s]*?(?:allowed|permitted)", re.I)


def parse_pu_new(path: Path) -> pd.DataFrame:
    """"New PU elements for this Event/Competition": car, element, prev (used before), limit.

    One block per element ("... with a new turbocharger (TC):"), one line per driver
    ending with the number previously used. The season allowance is read from the
    compliance sentence ("... the fifth (5th) of the four (4) new ... allowed"); NaN
    when the document does not state it."""
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        text = "\n".join(pg.extract_text() or "" for pg in pdf.pages)
    heads = list(_NEW_HEADER.finditer(text))
    rows = []
    for i, h in enumerate(heads):
        el = _pu_element(h.group(2))
        if el is None:
            continue
        seg = text[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        lim = _LIMIT.search(seg)
        for line in seg.splitlines():
            m = re.fullmatch(r"\s*(\d{1,2})\s+\D.*?\s(\d{1,2})\s*", line)
            if m:
                limit = (int(lim.group(1)) if lim.group(1) else _NUM_WORDS[lim.group(2).lower()]) if lim else None
                rows.append(dict(car=int(m.group(1)), element=el, prev=int(m.group(2)), limit=limit))
    return pd.DataFrame(rows, columns=["car", "element", "prev", "limit"])


def _is_pu_new(title: str) -> bool:
    return "new pu elements" in title.lower()


def _is_pu_usage(title: str) -> bool:
    return "pu elements used per driver" in title.lower()


_PU_INFRINGEMENT = re.compile(r"(?:Infringement|Offence|Decision)\s*-\s*Cars?\s*([\d ,&and]+?)\s*-\s*(.*)", re.I)
_PU_WORDS = re.compile(r"\bPU\b|power unit|elements?\b|\bICE\b|MGU|turbo|energy store|control electronics", re.I)


def _event_rounds(year: int):
    """Map an FIA event (name, document time) to the Jolpica round of `year`."""
    import pandas as pd

    from f1pred import timeline

    evy = timeline.events()[timeline.events().year == year]
    names = {_norm(n): int(r) for n, r in zip(evy.race_name, evy["round"])}

    def rnd(event: str, ts) -> int | None:
        if _norm(event) in names:
            return names[_norm(event)]
        m = evy[(evy.race_start - pd.Timedelta("8D") <= ts) & (ts <= evy.race_start + pd.Timedelta("1D"))]
        return int(m["round"].iat[0]) if len(m) == 1 else None
    return rnd


def pu_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Power unit usage, new elements and PU penalty decisions, each row stamped with its
    FIA publication time.

    usage:        year, round, car, element, count, available_utc, document
                  (elements used so far this season, as published at that event)
    new:          year, round, car, element, prev, limit, available_utc, document
                  (a new element fitted at that event; prev = number used before it;
                  limit = season allowance as this document states it, else NaN;
                  static.pu_limits() holds the checked values)
    infringement: year, round, car, available_utc, title
                  (stewards' documents about PU elements; from titles in the index, no PDF needed)
    """
    import pandas as pd

    use, new, inf = [], [], []
    for f in sorted((FIA_DIR / "index").glob("*.json")):
        idx = json.loads(f.read_text())
        year = idx["year"]
        rnd_of = _event_rounds(year)
        for eid in idx["event_order"]:
            e = idx["events"][eid]
            for doc in e["documents"] or []:
                t = pd.Timestamp(doc["published_utc"])
                title = re.sub(r"^Doc \d+ - ", "", doc["title"])
                m = _PU_INFRINGEMENT.search(title)
                if m and _PU_WORDS.search(m.group(2)) and "practice start" not in m.group(2).lower():
                    r = rnd_of(e["event"], t)
                    for car in re.findall(r"\d+", m.group(1)):
                        inf.append(dict(year=year, round=r, car=int(car), available_utc=t, title=title))
                kind = "usage" if _is_pu_usage(title) else "new" if _is_pu_new(title) else None
                if kind is None:
                    continue
                path = FIA_DIR / str(year) / unquote(doc["url"].rsplit("/", 1)[-1])
                r = rnd_of(e["event"], t)
                if r is None or not path.exists():
                    log.warning("PU %s not matched / missing: %s %s", kind, year, e["event"])
                    continue
                try:
                    P = parse_pu_usage(path) if kind == "usage" else parse_pu_new(path)
                except Exception as ex:  # a broken PDF must not stop the table
                    log.warning("parse %s failed: %s", path.name, ex)
                    continue
                if P.empty and kind == "usage":
                    log.warning("no PU table in %s", path.name)
                (use if kind == "usage" else new).append(
                    P.assign(year=year, round=r, available_utc=t, document=path.name))
    U = pd.concat(use, ignore_index=True) if use else pd.DataFrame()
    N = pd.concat(new, ignore_index=True) if new else pd.DataFrame()
    I = pd.DataFrame(inf, columns=["year", "round", "car", "available_utc", "title"])
    return U, N, I
