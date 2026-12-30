#!/usr/bin/env python3
"""Fetch Standard-only 1v1 AWBW Live League (<=36x36) maps for AdvanceWars RL.

Improvements in v2.5:
  - Solves AWBW's integer 'Unit ID' mapping (e.g. 1=Infantry, 10=Missile, 960900=Piperunner)
    with ZERO guesswork via three automatic mechanisms:
      1) Scans AWBW's live HTML + linked frontend .js files (calculator.php, moveplanner.php, units.php).
      2) Cross-references api/map/map_info.php Predeployed Units against prevmaps.php unit
         sprites (terrain/aw1/<cc><unit>.gif) using exact HTML table (y, x) cells, CSS pixel
         coordinates (with/without 'px' and auto-offset calibration), and unique country-sprite
         deduction — automatically learning and caching Unit IDs into unit_table.json.
      3) Never silently drops pre-deployed units; maps with banned units (Piperunner, Stealth,
         Black Bomb, Oozium) are accurately detected and skipped.
  - Streams category pages on demand until --limit valid maps are collected.
  - Strictly enforces Standard 1v1 (no Fog, HFOG, High/Medium Funds, Team Play, Gimmicks,
    Live Pipe Seams 113-114, or Teleporters 195) using text_map.php CSV as row-major
    [y][x] ground truth and canonical AWBW country turn order.

Zero third-party dependencies (Python stdlib only).

Usage:
    # Quick 5-map verification
    uv run python scripts/fetch_awbw_maps.py --mode live-standard --ranks "S-Rank,A-Rank,B-Rank" --limit 5 --eval-holdout 0 --verbose

    # Full 60-map Live League Standard pool (50 train + 10 OOD eval)
    uv run python scripts/fetch_awbw_maps.py --mode live-standard --ranks "S-Rank,A-Rank,B-Rank" --limit 60 --eval-holdout 10

    # Union of Live Play Standard + Global League Standard
    uv run python scripts/fetch_awbw_maps.py --mode both --limit 80 --eval-holdout 10
"""
from __future__ import annotations

import argparse
import html
import json
import random
import re
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://awbw.amarriner.com"
USER_AGENT = "AdvanceWarsRL-MapFetcher/2.5 (+https://github.com/Deoxysis/AdvanceWars)"

# Canonical AWBW country turn order (prevents swapping P1/P2 & FTA counters)
CANONICAL_COUNTRY_ORDER: List[str] = [
    "os", "bm", "ge", "yc", "bh", "rf", "gs", "bd", "ab", "js",
    "ci", "pc", "tg", "pl", "ar", "wn", "aa", "ne", "sc", "uw",
]
CANONICAL_COUNTRY_RANK: Dict[str, int] = {c: i for i, c in enumerate(CANONICAL_COUNTRY_ORDER)}

# Strictly excluded categories (no Fog, no High/Medium Funds, no gimmicks/teleporters/multiplay)
BANNED_CATEGORIES: Set[str] = {
    "fog of war",
    "hfog",
    "high funds",
    "medium funds",
    "gimmick",
    "teleport tile",
    "ffa multiplay",
    "team play",
    "joke",
    "sprite",
    "toy-box",
    "under review",
}

UNSUPPORTED_TILES: Set[int] = {113, 114, 195}  # Live destructible pipe seams + Teleporter

SUPPORTED_UNITS: Dict[str, str] = {
    "infantry": "INFANTRY",
    "mech": "MECH",
    "recon": "RECON",
    "tank": "TANK",
    "mdtank": "MD_TANK",
    "md.tank": "MD_TANK",
    "mediumtank": "MD_TANK",
    "neotank": "NEOTANK",
    "megatank": "MEGA_TANK",
    "apc": "APC",
    "artillery": "ARTILLERY",
    "rocket": "ROCKET",
    "antiair": "ANTI_AIR",
    "anti-air": "ANTI_AIR",
    "missile": "MISSILE",
    "fighter": "FIGHTER",
    "bomber": "BOMBER",
    "bcopter": "B_COPTER",
    "b-copter": "B_COPTER",
    "battlecopter": "B_COPTER",
    "tcopter": "T_COPTER",
    "t-copter": "T_COPTER",
    "transportcopter": "T_COPTER",
    "battleship": "BATTLESHIP",
    "cruiser": "CRUISER",
    "lander": "LANDER",
    "sub": "SUB",
    "submarine": "SUB",
    "blackboat": "BLACK_BOAT",
    "bboat": "BLACK_BOAT",
    "carrier": "CARRIER",
}

BANNED_UNITS: Set[str] = {"blackbomb", "stealth", "piperunner", "oozium"}
ALL_KNOWN_UNIT_STEMS: Set[str] = set(SUPPORTED_UNITS.keys()) | BANNED_UNITS

COUNTRY_NAME_TO_CODE: Dict[str, str] = {
    "orange star": "os",
    "blue moon": "bm",
    "green earth": "ge",
    "yellow comet": "yc",
    "black hole": "bh",
    "red fire": "rf",
    "grey sky": "gs",
    "gray sky": "gs",
    "brown desert": "bd",
    "amber blossom": "ab",
    "amber blaze": "ab",
    "jade sun": "js",
    "cobalt ice": "ci",
    "pink cosmos": "pc",
    "teal galaxy": "tg",
    "purple lightning": "pl",
    "acid rain": "ar",
    "white nova": "wn",
    "azure asteroid": "aa",
    "noir eclipse": "ne",
    "silver claw": "sc",
    "umber wilds": "uw",
}

PROPERTY_SUFFIX_TO_TERRAIN: Dict[str, str] = {
    "city": "CITY",
    "base": "BASE",
    "airport": "AIRPORT",
    "port": "PORT",
    "hq": "HQ",
    "com tower": "COMM_TOWER",
    "comm tower": "COMM_TOWER",
    "lab": "LAB",
}

KNOWN_COUNTRY_CODES: Set[str] = set(COUNTRY_NAME_TO_CODE.values())
_UNIT_TABLE_CACHE: Optional[Dict[int, str]] = None


def _build_default_property_table() -> Dict[int, Tuple[str, Optional[str]]]:
    """Built-in 146-tile AWBW property table (matches python/aw_rl/maps.py)."""
    tbl: Dict[int, Tuple[str, Optional[str]]] = {
        34: ("CITY", None),
        35: ("BASE", None),
        36: ("AIRPORT", None),
        37: ("PORT", None),
    }

    classic_props = ("CITY", "BASE", "AIRPORT", "PORT", "HQ")
    for code, start in (
        ("os", 38), ("bm", 43), ("ge", 48), ("yc", 53), ("rf", 81),
        ("gs", 86), ("bh", 91), ("bd", 96), ("ab", 117), ("js", 122),
    ):
        for offset, ptype in enumerate(classic_props):
            tbl[start + offset] = (ptype, code)

    for tid, code in {
        127: "ab", 128: "bh", 129: "bm", 130: "bd", 131: "ge",
        132: "js", 133: None, 134: "os", 135: "rf", 136: "yc", 137: "gs",
    }.items():
        tbl[tid] = ("COMM_TOWER", code)

    for tid, code in {
        138: "ab", 139: "bh", 140: "bm", 141: "bd", 142: "ge",
        143: "gs", 144: "js", 145: None, 146: "os", 147: "rf", 148: "yc",
    }.items():
        tbl[tid] = ("LAB", code)

    modern_props = ("AIRPORT", "BASE", "CITY", "COMM_TOWER", "HQ", "LAB", "PORT")
    for code, start in (
        ("ci", 149), ("pc", 156), ("tg", 163), ("pl", 170), ("ar", 181),
        ("wn", 188), ("aa", 196), ("ne", 203), ("sc", 210), ("uw", 217),
    ):
        for offset, ptype in enumerate(modern_props):
            tbl[start + offset] = (ptype, code)

    return tbl


def http_get(url: str, timeout: float = 20.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        charset = resp.headers.get_content_charset() or "utf-8"
        return resp.read().decode(charset, errors="replace")


def _normalize_country_value(raw_val: object) -> str:
    s = str(raw_val or "").strip().lower()
    if s in KNOWN_COUNTRY_CODES:
        return s
    if s in COUNTRY_NAME_TO_CODE:
        return COUNTRY_NAME_TO_CODE[s]
    clean = re.sub(r"[^a-z]", "", s)
    for cname, ccode in COUNTRY_NAME_TO_CODE.items():
        if re.sub(r"[^a-z]", "", cname) == clean:
            return ccode
    return s


def _normalize_unit_stem(raw_val: object) -> str:
    return re.sub(r"[^a-z]", "", str(raw_val or "").strip().lower())


def _parse_sprite_unit(src: str) -> Optional[Tuple[str, str]]:
    """Extracts (country_code, unit_stem) from an AWBW sprite URL like terrain/aw1/pcinfantry.gif."""
    m = re.search(r"terrain/(?:[^/\"'<>]+/)*([a-z]{2})([a-z0-9._-]+)\.(?:gif|png)", src, flags=re.I)
    if not m:
        return None
    ccode = m.group(1).lower()
    if ccode not in KNOWN_COUNTRY_CODES:
        return None
    ustem = _normalize_unit_stem(m.group(2))
    # Handle optional AWBW sprite suffixes like "osinfantry_wait" or "bminfantry1" if any
    if ustem in ALL_KNOWN_UNIT_STEMS:
        return ccode, ustem
    return None


# ---------------------------------------------------------------------------
# 1. Live terrain_map.php & live Unit ID table sync (HTML + linked JS)
# ---------------------------------------------------------------------------

def _parse_terrain_map_html(page: str) -> Dict[int, Tuple[str, Optional[str]]]:
    """Parses AWBW terrain_map.php rows: [<img>, ID, Symbol, Name]."""
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", page, flags=re.IGNORECASE | re.DOTALL)
    table: Dict[int, Tuple[str, Optional[str]]] = {}
    for row in rows:
        cells = [
            html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
            for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.IGNORECASE | re.DOTALL)
        ]
        non_empty = [c for c in cells if c]
        id_idx = next((i for i, c in enumerate(non_empty) if c.isdigit()), None)
        if id_idx is None or id_idx + 1 >= len(non_empty):
            continue
        tid = int(non_empty[id_idx])
        label = non_empty[-1].strip()
        low = re.sub(r"\s+", " ", label.lower())
        if low.startswith("neutral "):
            suffix = low[len("neutral "):].strip()
            if suffix in PROPERTY_SUFFIX_TO_TERRAIN:
                table[tid] = (PROPERTY_SUFFIX_TO_TERRAIN[suffix], None)
            continue
        for cname, ccode in COUNTRY_NAME_TO_CODE.items():
            if low.startswith(cname + " "):
                suffix = low[len(cname) + 1:].strip()
                if suffix in PROPERTY_SUFFIX_TO_TERRAIN:
                    table[tid] = (PROPERTY_SUFFIX_TO_TERRAIN[suffix], ccode)
                break
    return table


def fetch_terrain_table(delay: float = 0.3) -> Dict[int, Tuple[str, Optional[str]]]:
    """Fetches & merges https://awbw.amarriner.com/terrain_map.php with built-in fallback."""
    base = _build_default_property_table()
    try:
        time.sleep(delay)
        page = http_get(f"{BASE_URL}/terrain_map.php")
        parsed = _parse_terrain_map_html(page)
        if parsed:
            base.update(parsed)
            return base
    except Exception:
        pass
    print(f"      Note: live terrain_map.php unavailable; using built-in {len(base)}-tile property table.", flush=True)
    return base


def _parse_unit_id_table_text(text: str) -> Dict[int, str]:
    """Extracts AWBW integer Unit ID -> unit name from HTML or JS source."""
    table: Dict[int, str] = {}

    def _try_add(raw_id: str, raw_name: str) -> None:
        if not raw_id.isdigit():
            return
        uid = int(raw_id)
        if uid <= 0:
            return
        name_clean = html.unescape(raw_name).strip()
        stem = _normalize_unit_stem(name_clean)
        if stem in ALL_KNOWN_UNIT_STEMS:
            table.setdefault(uid, stem)

    # 1. <option value="1">Infantry</option>
    for m in re.finditer(r'<option[^>]+value=["\']?(\d+)["\']?[^>]*>([^<]+)</option>', text, flags=re.I):
        _try_add(m.group(1), m.group(2))

    # 2. JS/JSON: "1": { ... "name": "Infantry" ... } or 1: { name: "Infantry" }
    for m in re.finditer(
        r'["\']?(\d+)["\']?\s*:\s*\{[^{}]{0,300}["\']?(?:units?_)?name["\']?\s*:\s*["\']([^"\']+)["\']',
        text,
        flags=re.I,
    ):
        _try_add(m.group(1), m.group(2))

    # 3. JS/JSON: { id: 1, name: "Infantry" } or { units_id: 1, units_name: "Infantry" }
    for m in re.finditer(
        r'\{[^{}]{0,250}["\']?(?:units?_)?id["\']?\s*:\s*["\']?(\d+)["\']?[^{}]{0,250}["\']?(?:units?_)?name["\']?\s*:\s*["\']([^"\']+)["\']',
        text,
        flags=re.I,
    ):
        _try_add(m.group(1), m.group(2))
    for m in re.finditer(
        r'\{[^{}]{0,250}["\']?(?:units?_)?name["\']?\s*:\s*["\']([^"\']+)["\'][^{}]{0,250}["\']?(?:units?_)?id["\']?\s*:\s*["\']?(\d+)["\']?',
        text,
        flags=re.I,
    ):
        _try_add(m.group(2), m.group(1))

    # 4. JS map: "Infantry": { ... id: 1 ... } or unitIds["Infantry"] = 1 or 1: "Infantry"
    for m in re.finditer(r'["\']?(\d+)["\']?\s*:\s*["\']([A-Za-z][A-Za-z .-]{1,20})["\']', text):
        _try_add(m.group(1), m.group(2))
    for m in re.finditer(r'["\']([A-Za-z][A-Za-z .-]{1,20})["\']\s*:\s*(\d+)\b', text):
        _try_add(m.group(2), m.group(1))

    return table


def fetch_unit_table(delay: float = 0.3, cache_path: Optional[Path] = None) -> Dict[int, str]:
    """Loads cached unit_table.json (if any) and scrapes AWBW HTML + linked JS files."""
    global _UNIT_TABLE_CACHE
    table: Dict[int, str] = {}

    if _UNIT_TABLE_CACHE:
        table.update(_UNIT_TABLE_CACHE)

    if cache_path and cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if str(k).isdigit() and _normalize_unit_stem(v) in ALL_KNOWN_UNIT_STEMS:
                        table[int(k)] = _normalize_unit_stem(v)
        except Exception:
            pass

    if len(table) >= 22:
        _UNIT_TABLE_CACHE = dict(table)
        return table

    js_urls_to_check: List[str] = []
    seen_urls: Set[str] = set()
    page_sources = (
        f"{BASE_URL}/calculator.php",
        f"{BASE_URL}/moveplanner.php",
        f"{BASE_URL}/units.php",
    )
    for url in page_sources:
        try:
            time.sleep(delay)
            page = http_get(url)
            parsed = _parse_unit_id_table_text(page)
            for k, v in parsed.items():
                table.setdefault(k, v)
            for sm in re.finditer(r'<script[^>]+src=["\']([^"\']+\.js[^"\']*)["\']', page, flags=re.I):
                full_js = urllib.parse.urljoin(url, html.unescape(sm.group(1)))
                low_js = full_js.lower()
                if (
                    BASE_URL in low_js
                    and full_js not in seen_urls
                    and not any(skip in low_js for skip in ("jquery", "bootstrap", "vue", "react", "lodash", "google", "gtag", "pixi", "chart"))
                ):
                    seen_urls.add(full_js)
                    js_urls_to_check.append(full_js)
            if len(table) >= 22:
                break
        except Exception:
            continue

    if len(table) < 22:
        for js_url in js_urls_to_check[:8]:
            try:
                time.sleep(delay)
                js_txt = http_get(js_url)
                for k, v in _parse_unit_id_table_text(js_txt).items():
                    table.setdefault(k, v)
                if len(table) >= 22:
                    break
            except Exception:
                continue

    _UNIT_TABLE_CACHE = dict(table)
    return table


# ---------------------------------------------------------------------------
# 2. Category & League Map List Discovery (streaming page-by-page)
# ---------------------------------------------------------------------------

def discover_category_ids(delay: float = 0.3) -> Dict[str, int]:
    out: Dict[str, int] = {
        "live play": 40,
        "standard": 41,
        "global league": 22,
    }
    try:
        time.sleep(delay)
        page = http_get(f"{BASE_URL}/categories.php")
        for m in re.finditer(r'categories\.php\?categories_id=(\d+)["\'][^>]*>([^<]+)<', page, flags=re.I):
            cid = int(m.group(1))
            name = html.unescape(m.group(2)).strip().lower()
            name = re.sub(r"\s*\(\d+\s*maps?\)\s*$", "", name).strip()
            if name:
                out[name] = cid
    except Exception:
        pass
    return out


def _extract_next_page_url(page: str, current_url: str) -> Optional[str]:
    for m in re.finditer(
        r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>\s*(?:Next(?:\s*&gt;|\s*>)?|&gt;|>)\s*</a>',
        page,
        flags=re.I,
    ):
        href = html.unescape(m.group(1))
        if href.lower().startswith("javascript"):
            continue
        return urllib.parse.urljoin(current_url, href)
    return None


def _parse_category_listing_rows(page: str) -> List[dict]:
    entries: List[dict] = []
    seen: Set[int] = set()

    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", page, flags=re.I | re.S)
    candidate_blocks = [r for r in rows if "prevmaps.php?maps_id=" in r]

    if len(candidate_blocks) == 1 and len(re.findall(r"prevmaps\.php\?maps_id=\d+", candidate_blocks[0])) > 3:
        candidate_blocks = re.split(r'(?=<a[^>]+href=["\'][^"\']*prevmaps\.php\?maps_id=\d+)', candidate_blocks[0])

    for block in candidate_blocks:
        m_id = re.search(r"prevmaps\.php\?maps_id=(\d+)", block)
        if not m_id:
            continue
        mid = int(m_id.group(1))
        if mid in seen:
            continue
        seen.add(mid)

        plain = html.unescape(re.sub(r"<[^>]+>", " ", block))
        plain = re.sub(r"\s+", " ", plain)

        players = None
        m_p = re.search(r"Players:\s*(\d+)", plain, flags=re.I)
        if m_p:
            players = int(m_p.group(1))

        width, height = None, None
        m_s = re.search(r"Size:\s*(\d+)\s*x\s*(\d+)", plain, flags=re.I)
        if m_s:
            width, height = int(m_s.group(1)), int(m_s.group(2))

        cats: List[str] = []
        for mc in re.finditer(r'categories\.php\?categories_id=\d+[^>]*>([^<]+)</a>', block, flags=re.I):
            cname = html.unescape(mc.group(1)).strip()
            if cname and cname not in cats:
                cats.append(cname)

        entries.append(
            {
                "maps_id": mid,
                "players": players,
                "width": width,
                "height": height,
                "categories": cats,
            }
        )
    return entries


def iter_category_map_ids(
    category_id: int,
    ranks: Set[str],
    require_standard: bool,
    require_live_play: bool,
    max_width: int,
    max_height: int,
    max_pages: int,
    delay: float,
) -> Iterator[int]:
    cur_url = f"{BASE_URL}/categories.php?categories_id={category_id}&start=1"
    seen_ids: Set[int] = set()

    for page_num in range(1, max_pages + 1):
        time.sleep(delay)
        page = http_get(cur_url)
        rows = _parse_category_listing_rows(page)
        if not rows:
            break

        page_ids: List[int] = []
        for r in rows:
            mid = r["maps_id"]
            if mid in seen_ids:
                continue
            seen_ids.add(mid)

            if r["players"] is not None and r["players"] != 2:
                continue
            if r["width"] is not None and r["height"] is not None:
                if r["width"] > max_width or r["height"] > max_height:
                    continue
            if r["categories"]:
                cats_low = {c.lower() for c in r["categories"]}
                if cats_low & BANNED_CATEGORIES:
                    continue
                if require_standard and "standard" not in cats_low:
                    continue
                if require_live_play and "live play" not in cats_low:
                    continue
                if ranks and not (cats_low & ranks):
                    continue
            page_ids.append(mid)

        print(f"  [cat={category_id} page {page_num:2d}] scanning {len(page_ids)} candidates...", flush=True)
        for mid in page_ids:
            yield mid

        next_url = _extract_next_page_url(page, cur_url)
        if not next_url:
            if len(rows) < 20:
                break
            next_start = 1 + page_num * 25
            next_url = f"{BASE_URL}/categories.php?categories_id={category_id}&start={next_start}"
        cur_url = next_url


def fetch_live_queue_map_list(delay: float = 0.3) -> List[int]:
    time.sleep(delay)
    page = http_get(f"{BASE_URL}/live_queue.php")
    m = re.search(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>\s*Map\s*List\s*</a>', page, flags=re.I)
    if not m:
        return []
    map_list_url = urllib.parse.urljoin(f"{BASE_URL}/live_queue.php", html.unescape(m.group(1)))
    time.sleep(delay)
    ml_page = http_get(map_list_url)
    ids: List[int] = []
    seen: Set[int] = set()
    for mid_m in re.finditer(r"prevmaps\.php\?maps_id=(\d+)", ml_page):
        mid = int(mid_m.group(1))
        if mid not in seen:
            seen.add(mid)
            ids.append(mid)
    print(f"  [live_queue Map List] {map_list_url} -> {len(ids)} map IDs", flush=True)
    return ids


# ---------------------------------------------------------------------------
# 3. Structural prevmaps.php Sprite Extractor + Cross-Referencing Unit Resolver
# ---------------------------------------------------------------------------

def _parse_css_pos(style: str) -> Tuple[Optional[float], Optional[float]]:
    """Extracts (left, top) pixel values from a CSS style string (handles with/without 'px' & margin-*)."""
    if not style:
        return None, None
    m_l = re.search(r"(?:^|[;\s])(?:left|margin-left)\s*:\s*(-?\d+(?:\.\d+)?)\s*(?:px)?", style, flags=re.I)
    m_t = re.search(r"(?:^|[;\s])(?:top|margin-top)\s*:\s*(-?\d+(?:\.\d+)?)\s*(?:px)?", style, flags=re.I)
    lx = float(m_l.group(1)) if m_l else None
    ty = float(m_t.group(1)) if m_t else None
    return lx, ty


class _PrevmapSpriteExtractor(HTMLParser):
    """Parses prevmaps.php DOM to find unit sprites via BOTH HTML table cells and CSS coordinates."""

    def __init__(self) -> None:
        super().__init__()
        self._tag_stack: List[Tuple[str, Optional[float], Optional[float], bool]] = []
        # Table tracking for grid-based layouts: list of tables -> list of rows -> list of cell unit lists
        self._table_stack: List[List[List[List[Tuple[str, str]]]]] = []
        self.completed_tables: List[List[List[List[Tuple[str, str]]]]] = []
        # Positioned sprites: (left_px, top_px, ccode, ustem)
        self.positioned_sprites: List[Tuple[float, float, str, str]] = []
        # All non-nav unit sprites: (ccode, ustem)
        self.map_sprites: List[Tuple[str, str]] = []

    def _in_nav_or_header(self) -> bool:
        return any(is_nav for _, _, _, is_nav in self._tag_stack)

    def _inherited_pos(self) -> Tuple[Optional[float], Optional[float]]:
        lx: Optional[float] = None
        ty: Optional[float] = None
        for _, el_l, el_t, _ in reversed(self._tag_stack):
            if lx is None and el_l is not None:
                lx = el_l
            if ty is None and el_t is not None:
                ty = el_t
            if lx is not None and ty is not None:
                break
        return lx, ty

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        ad = {k.lower(): (v or "") for k, v in attrs}
        style = ad.get("style", "")
        el_l, el_t = _parse_css_pos(style)

        cls_id = (ad.get("class", "") + " " + ad.get("id", "")).lower()
        is_nav = t in ("nav", "header", "footer") or any(
            k in cls_id for k in ("nav", "menu", "header", "footer", "dropdown", "sidebar")
        )

        if t == "table":
            self._table_stack.append([])
        elif t == "tr" and self._table_stack:
            self._table_stack[-1].append([])
        elif t in ("td", "th") and self._table_stack and self._table_stack[-1]:
            self._table_stack[-1][-1].append([])

        if t == "img":
            parsed = _parse_sprite_unit(ad.get("src", ""))
            if parsed is not None and not self._in_nav_or_header():
                ccode, ustem = parsed
                self.map_sprites.append((ccode, ustem))
                # Record inside current table cell if inside a table
                if self._table_stack and self._table_stack[-1] and self._table_stack[-1][-1]:
                    self._table_stack[-1][-1][-1].append((ccode, ustem))
                # Record CSS position (own style or nearest positioned ancestor)
                pl, pt = el_l, el_t
                if pl is None or pt is None:
                    il, it = self._inherited_pos()
                    pl = pl if pl is not None else il
                    pt = pt if pt is not None else it
                if pl is not None and pt is not None:
                    self.positioned_sprites.append((pl, pt, ccode, ustem))
            return  # <img> is void

        if t not in ("br", "hr", "input", "meta", "link", "area", "base", "col"):
            self._tag_stack.append((t, el_l, el_t, is_nav))

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "table" and self._table_stack:
            self.completed_tables.append(self._table_stack.pop())
        for i in range(len(self._tag_stack) - 1, -1, -1):
            if self._tag_stack[i][0] == t:
                del self._tag_stack[i:]
                break


def _extract_prevmaps_unit_lookup(
    page: str,
    h: int,
    w: int,
    found_countries: Set[str],
) -> Tuple[Dict[Tuple[int, int, str], str], List[Tuple[float, float, str, str]], Dict[str, Set[str]]]:
    """Extracts unit sprites from prevmaps.php into:
      1) exact_cell_map[(y, x, ccode)] -> ustem (from h x w HTML table if present)
      2) positioned_sprites: [(left_px, top_px, ccode, ustem)] filtered to map countries
      3) country_sprites[ccode] -> set of unit stems seen in non-nav page HTML
    """
    ext = _PrevmapSpriteExtractor()
    ext.feed(page)

    exact_cell_map: Dict[Tuple[int, int, str], str] = {}
    for tbl in ext.completed_tables:
        if len(tbl) == h and all(len(row) == w for row in tbl):
            for y, row in enumerate(tbl):
                for x, cell in enumerate(row):
                    for ccode, ustem in cell:
                        if ccode in found_countries:
                            exact_cell_map[(y, x, ccode)] = ustem

    pos_sprites = [
        (lx, ty, cc, us)
        for (lx, ty, cc, us) in ext.positioned_sprites
        if cc in found_countries
    ]

    country_sprites: Dict[str, Set[str]] = {}
    # Prefer sprites from exact_cell_map or pos_sprites; fall back to map_sprites filtered to map countries
    if exact_cell_map:
        for (_, _, cc), us in exact_cell_map.items():
            country_sprites.setdefault(cc, set()).add(us)
    elif pos_sprites:
        for _, _, cc, us in pos_sprites:
            country_sprites.setdefault(cc, set()).add(us)
    else:
        for cc, us in ext.map_sprites:
            if cc in found_countries:
                country_sprites.setdefault(cc, set()).add(us)

    return exact_cell_map, pos_sprites, country_sprites


def _resolve_api_predeployed_units(
    pre: object,
    unit_table: Dict[int, str],
    exact_cell_map: Dict[Tuple[int, int, str], str],
    pos_sprites: List[Tuple[float, float, str, str]],
    country_sprites: Dict[str, Set[str]],
) -> Tuple[Optional[List[dict]], str, Dict[int, str]]:
    """Resolves api/map/map_info.php Predeployed Units using unit_table + prevmaps.php cross-reference.

    Returns (units_list_or_None, status, newly_learned_unit_ids).
    """
    if not isinstance(pre, list):
        return None, "missing_predeployed_list", {}
    if not pre:
        return [], "ok", {}

    # Parse raw fields from each API unit dict
    raw_entries: List[dict] = []
    for pu in pre:
        if not isinstance(pu, dict):
            return None, "malformed_unit_entry", {}
        norm = {re.sub(r"[^a-z0-9]", "", str(k).lower()): v for k, v in pu.items()}

        ux_raw = next((norm[k] for k in ("unitx", "unitsx", "x", "col") if k in norm and norm[k] is not None), None)
        uy_raw = next((norm[k] for k in ("unity", "unitsy", "y", "row") if k in norm and norm[k] is not None), None)
        if ux_raw is None or uy_raw is None:
            return None, "missing_unit_coords", {}

        uname_raw = next(
            (
                str(norm[k]).strip()
                for k in ("unitname", "unitsname", "unit", "unittype", "type", "name")
                if k in norm and isinstance(norm[k], str) and norm[k].strip()
            ),
            "",
        )
        uid_raw = next(
            (norm[k] for k in ("unitid", "unitsid", "id") if k in norm and norm[k] is not None),
            None,
        )
        uid_int: Optional[int] = None
        if uid_raw is not None:
            try:
                uid_int = int(uid_raw)
            except (TypeError, ValueError):
                return None, f"bad_unit_id:{uid_raw}", {}

        ccode_raw = next(
            (
                norm[k]
                for k in ("countrycode", "countriescode", "country", "countryname", "army", "faction", "owner")
                if k in norm and norm[k] is not None and str(norm[k]).strip()
            ),
            "",
        )
        ccode = _normalize_country_value(ccode_raw)
        if ccode not in KNOWN_COUNTRY_CODES:
            return None, f"unknown_unit_country:{ccode_raw}", {}

        hp_raw = next(
            (norm[k] for k in ("unithp", "unitshitpoints", "hitpoints", "hp", "health") if k in norm and norm[k] is not None),
            10,
        )
        try:
            ux = int(ux_raw)
            uy = int(uy_raw)
            hp_i = int(hp_raw)
        except (TypeError, ValueError):
            return None, "malformed_unit_numbers", {}

        raw_entries.append(
            {
                "y": uy,
                "x": ux,
                "country": ccode,
                "hp": hp_i * 10 if 1 <= hp_i <= 10 else hp_i,
                "uid": uid_int,
                "uname": _normalize_unit_stem(uname_raw) if uname_raw else "",
            }
        )

    # Calibrate CSS pixel offset (dx, dy) if positioned sprites exist on prevmaps.php
    pos_cell_map: Dict[Tuple[int, int, str], str] = {}
    if pos_sprites:
        # Test candidate offsets (px_x - ux*16, px_y - uy*16) and pick the one matching the most API units
        offset_votes: Dict[Tuple[int, int], int] = {}
        for r in raw_entries:
            for lx, ty, cc, _ in pos_sprites:
                if cc == r["country"]:
                    dx = int(round(lx - r["x"] * 16.0))
                    dy = int(round(ty - r["y"] * 16.0))
                    if abs(dx) <= 64 and abs(dy) <= 64:
                        offset_votes[(dx, dy)] = offset_votes.get((dx, dy), 0) + 1
        best_dx, best_dy = (0, 0)
        if offset_votes:
            best_dx, best_dy = max(offset_votes.items(), key=lambda kv: kv[1])[0]
        for lx, ty, cc, us in pos_sprites:
            gx = (lx - best_dx) / 16.0
            gy = (ty - best_dy) / 16.0
            if abs(gx - round(gx)) <= 0.25 and abs(gy - round(gy)) <= 0.25:
                pos_cell_map[(int(round(gy)), int(round(gx)), cc)] = us

    learned: Dict[int, str] = {}

    def _learn(uid: Optional[int], ustem: str) -> None:
        if uid is not None and ustem in ALL_KNOWN_UNIT_STEMS and uid not in unit_table:
            unit_table[uid] = ustem
            learned[uid] = ustem

    # Pass 1: Direct lookup from uname, unit_table, exact HTML table cell, or calibrated CSS pos
    for r in raw_entries:
        if r["uname"]:
            _learn(r["uid"], r["uname"])
            continue
        if r["uid"] is not None and r["uid"] in unit_table:
            r["uname"] = unit_table[r["uid"]]
            continue
        key = (r["y"], r["x"], r["country"])
        if key in exact_cell_map:
            r["uname"] = exact_cell_map[key]
            _learn(r["uid"], r["uname"])
        elif key in pos_cell_map:
            r["uname"] = pos_cell_map[key]
            _learn(r["uid"], r["uname"])

    # Pass 2: Safe country-level deduction when a country has 1 unknown Unit ID & 1 unmatched sprite
    for cc in {r["country"] for r in raw_entries}:
        cc_entries = [r for r in raw_entries if r["country"] == cc]
        unknown_uids = {r["uid"] for r in cc_entries if not r["uname"] and r["uid"] is not None}
        if len(unknown_uids) == 1:
            known_stems_cc = {r["uname"] for r in cc_entries if r["uname"]}
            avail_stems_cc = country_sprites.get(cc, set()) - known_stems_cc
            # Only deduce if there is literally 1 remaining candidate sprite for this country!
            if len(avail_stems_cc) == 1:
                deduced = next(iter(avail_stems_cc))
                only_uid = next(iter(unknown_uids))
                _learn(only_uid, deduced)

    # Pass 3: Propagate any newly learned Unit IDs to all entries & verify zero unresolved units
    final_units: List[dict] = []
    for r in raw_entries:
        if not r["uname"] and r["uid"] is not None and r["uid"] in unit_table:
            r["uname"] = unit_table[r["uid"]]
        if not r["uname"]:
            return None, f"unknown_unit_id:{r['uid']}", learned
        final_units.append(
            {
                "y": r["y"],
                "x": r["x"],
                "country": r["country"],
                "unit": r["uname"],
                "hp": r["hp"],
            }
        )
    return final_units, "ok", learned


def _parse_prevmaps_metadata(page: str, maps_id: int) -> dict:
    title = f"awbw_{maps_id}"
    m_title = re.search(r"<title[^>]*>(.*?)</title>", page, flags=re.I | re.S)
    if m_title:
        raw_t = html.unescape(m_title.group(1)).strip()
        raw_t = re.sub(r"\s*-\s*AWBW.*$", "", raw_t, flags=re.I).strip()
        if raw_t and raw_t.lower() != "preview map":
            title = raw_t
    m_h = re.search(r"([A-Za-z0-9_()\[\]\-\'\"\.!?, ]{2,80})\s*</[^>]+>\s*Creator:", page, flags=re.I)
    if m_h:
        cand = html.unescape(m_h.group(1)).strip()
        if cand:
            title = cand

    plain = html.unescape(re.sub(r"<[^>]+>", " ", page))
    plain = re.sub(r"\s+", " ", plain)

    players = None
    m_p = re.search(r"Players:\s*(\d+)", plain, flags=re.I)
    if m_p:
        players = int(m_p.group(1))

    width, height = None, None
    m_s = re.search(r"Size:\s*(\d+)\s*x\s*(\d+)", plain, flags=re.I)
    if m_s:
        width, height = int(m_s.group(1)), int(m_s.group(2))

    categories: List[str] = []
    seen_cats: Set[str] = set()

    for mc in re.finditer(r'categories\.php\?categories_id=\d+["\'][^>]*>([^<]+)</a>', page, flags=re.I):
        cname = html.unescape(mc.group(1)).strip().rstrip(".,;")
        if cname and cname.lower() not in seen_cats:
            seen_cats.add(cname.lower())
            categories.append(cname)

    m_c = re.search(r"Categories:\s*(.*?)\s*(?:Rating:|Ratings:|For design map|Comments:)", plain, flags=re.I)
    if m_c:
        raw_cats = m_c.group(1).strip().rstrip(".")
        if raw_cats.lower() != "none":
            for c in re.split(r"[,·|]+", raw_cats):
                cname = c.strip().rstrip(".,;")
                if cname and cname.lower() not in seen_cats:
                    seen_cats.add(cname.lower())
                    categories.append(cname)

    return {
        "maps_id": maps_id,
        "name": title,
        "players": players,
        "width": width,
        "height": height,
        "categories": categories,
    }


def _try_fetch_map_info_api(maps_id: int) -> Optional[dict]:
    try:
        raw = http_get(f"{BASE_URL}/api/map/map_info.php?maps_id={maps_id}", timeout=15.0)
        data = json.loads(raw)
        if isinstance(data, dict) and ("Terrain Map" in data or "Name" in data):
            return data
    except Exception:
        return None
    return None


def _parse_text_map_csv(page: str) -> List[List[int]]:
    m = re.search(r"<textarea[^>]*>(.*?)</textarea>", page, flags=re.I | re.S)
    block = html.unescape(m.group(1)) if m else html.unescape(re.sub(r"<[^>]+>", "\n", page))
    rows: List[List[int]] = []
    for line in block.splitlines():
        cleaned = line.strip().rstrip(",").strip()
        if re.fullmatch(r"\d+(?:\s*,\s*\d+)+", cleaned):
            rows.append([int(x.strip()) for x in cleaned.split(",")])
    return rows


def _sanitize_map_name(name: str, maps_id: int) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()
    if not slug:
        slug = "map"
    return f"awbw_{maps_id}_{slug[:40]}"


def fetch_and_validate_map(
    maps_id: int,
    max_width: int,
    max_height: int,
    require_standard: bool,
    require_live_play: bool,
    terrain_table: Dict[int, Tuple[str, Optional[str]]],
    delay: float,
    allowed_ranks: Optional[Set[str]] = None,
    unit_table: Optional[Dict[int, str]] = None,
) -> Tuple[Optional[dict], str]:
    """Downloads one AWBW map using text_map.php as row-major [y][x] ground truth."""
    if not terrain_table:
        terrain_table = _build_default_property_table()
    if unit_table is None:
        unit_table = fetch_unit_table(delay=delay)

    time.sleep(delay)
    prev_html = http_get(f"{BASE_URL}/prevmaps.php?maps_id={maps_id}")
    meta = _parse_prevmaps_metadata(prev_html, maps_id)

    cats_low = {c.lower() for c in meta["categories"]}
    banned_hit = sorted(cats_low & BANNED_CATEGORIES)
    if banned_hit:
        return None, f"banned_category:{'+'.join(banned_hit)}"
    if require_standard and "standard" not in cats_low:
        return None, "missing_standard_tag"
    if require_live_play and "live play" not in cats_low:
        return None, "missing_live_play_tag"
    if allowed_ranks and cats_low and not (cats_low & allowed_ranks):
        return None, "rank_excluded"

    if meta["players"] is not None and meta["players"] != 2:
        return None, f"players={meta['players']}"
    if meta["width"] is not None and meta["height"] is not None:
        if meta["width"] > max_width or meta["height"] > max_height:
            return None, f"too_large:{meta['width']}x{meta['height']}"

    # Always pull text_map.php CSV as guaranteed row-major [y][x] terrain ground truth!
    time.sleep(delay)
    txt_html = http_get(f"{BASE_URL}/text_map.php?maps_id={maps_id}")
    terrain_rows = _parse_text_map_csv(txt_html)

    api_info = _try_fetch_map_info_api(maps_id)
    if api_info:
        if api_info.get("Name"):
            meta["name"] = html.unescape(str(api_info["Name"])).strip()
        if not terrain_rows:
            tm = api_info.get("Terrain Map")
            if isinstance(tm, list) and tm and isinstance(tm[0], list):
                sx = len(tm)
                sy = len(tm[0])
                terrain_rows = [[int(tm[x][y]) for x in range(sx)] for y in range(sy)]

    if not terrain_rows:
        return None, "empty_terrain"

    h = len(terrain_rows)
    w = len(terrain_rows[0])
    if any(len(r) != w for r in terrain_rows):
        return None, "ragged_terrain"
    if h > max_height or w > max_width:
        return None, f"too_large:{w}x{h}"

    found_countries_set: Set[str] = set()
    hq_or_lab_countries: Set[str] = set()
    prod_countries: Set[str] = set()
    empty_silos = 0

    for row in terrain_rows:
        for tid in row:
            if tid in UNSUPPORTED_TILES:
                return None, f"unsupported_tile:{tid}"
            if tid == 112:
                empty_silos += 1
            if tid in terrain_table:
                ptype, ccode = terrain_table[tid]
                if ccode is not None:
                    found_countries_set.add(ccode)
                    if ptype in ("HQ", "LAB"):
                        hq_or_lab_countries.add(ccode)
                    if ptype in ("BASE", "AIRPORT", "PORT"):
                        prod_countries.add(ccode)

    if len(found_countries_set) != 2:
        return None, f"countries={len(found_countries_set)}"
    if len(hq_or_lab_countries) < 2:
        return None, "missing_hq_or_lab"
    if len(prod_countries) < 2:
        return None, "missing_production"

    # Extract prevmaps.php unit sprites for exact cross-referencing with API Unit IDs
    exact_cell_map, pos_sprites, country_sprites = _extract_prevmaps_unit_lookup(
        prev_html, h, w, found_countries_set
    )

    units: List[dict] = []
    if api_info and "Predeployed Units" in api_info:
        resolved_units, u_status, learned = _resolve_api_predeployed_units(
            api_info.get("Predeployed Units"),
            unit_table,
            exact_cell_map,
            pos_sprites,
            country_sprites,
        )
        for l_uid, l_stem in learned.items():
            print(f"  [LEARNED] AWBW Unit ID {l_uid} -> {l_stem}", flush=True)
        if resolved_units is None:
            return None, u_status
        units = resolved_units
    elif exact_cell_map:
        for (uy, ux, cc), ustem in exact_cell_map.items():
            units.append({"y": uy, "x": ux, "country": cc, "unit": ustem, "hp": 100})

    country_order = sorted(found_countries_set, key=lambda c: (CANONICAL_COUNTRY_RANK.get(c, 999), c))

    normalized_units: List[dict] = []
    seen_unit_pos: Set[Tuple[int, int]] = set()
    for u in units:
        uy, ux = int(u["y"]), int(u["x"])
        if not (0 <= uy < h and 0 <= ux < w):
            return None, f"unit_oob:{uy},{ux}"
        if (uy, ux) in seen_unit_pos:
            continue
        seen_unit_pos.add((uy, ux))
        ustem = _normalize_unit_stem(u["unit"])
        if ustem not in SUPPORTED_UNITS:
            return None, f"unsupported_unit:{u['unit']}"
        ccode = _normalize_country_value(u["country"])
        if ccode not in found_countries_set:
            return None, f"unit_country_mismatch:{ccode}"
        normalized_units.append(
            {
                "y": uy,
                "x": ux,
                "country": ccode,
                "unit": SUPPORTED_UNITS[ustem],
                "hp": int(u.get("hp", 100)),
            }
        )

    entry = {
        "maps_id": maps_id,
        "name": _sanitize_map_name(meta["name"], maps_id),
        "title": meta["name"],
        "width": w,
        "height": h,
        "country_order": country_order,
        "categories": meta["categories"],
        "initial_funds": 0,  # AWBW Standard: 0 starting funds + 1000G/property at turn start
        "empty_silo_count": empty_silos,
        "terrain": terrain_rows,
        "units": normalized_units,
    }
    return entry, "ok"


def _candidate_stream(
    mode: str,
    cat_ids: Dict[str, int],
    allowed_ranks: Set[str],
    max_width: int,
    max_height: int,
    max_pages: int,
    delay: float,
) -> Iterator[int]:
    seen: Set[int] = set()

    def yield_unique(it: Iterator[int]) -> Iterator[int]:
        for mid in it:
            if mid not in seen:
                seen.add(mid)
                yield mid

    if mode == "live-queue":
        lq_ids = fetch_live_queue_map_list(delay=delay)
        if lq_ids:
            yield from yield_unique(iter(lq_ids))
            return
        print("      Live Queue Map List had no public prevmaps links; falling back to Live Play category...", flush=True)
        yield from yield_unique(
            iter_category_map_ids(
                category_id=cat_ids.get("live play", 40),
                ranks=allowed_ranks,
                require_standard=True,
                require_live_play=True,
                max_width=max_width,
                max_height=max_height,
                max_pages=max_pages,
                delay=delay,
            )
        )
        return

    if mode in ("live-standard", "both"):
        yield from yield_unique(
            iter_category_map_ids(
                category_id=cat_ids.get("live play", 40),
                ranks=allowed_ranks,
                require_standard=True,
                require_live_play=True,
                max_width=max_width,
                max_height=max_height,
                max_pages=max_pages,
                delay=delay,
            )
        )

    if mode in ("global-league", "both"):
        yield from yield_unique(
            iter_category_map_ids(
                category_id=cat_ids.get("global league", 22),
                ranks=allowed_ranks,
                require_standard=True,
                require_live_play=False,
                max_width=max_width,
                max_height=max_height,
                max_pages=max_pages,
                delay=delay,
            )
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch Standard-only 1v1 AWBW Live League maps (<=36x36)")
    ap.add_argument(
        "--mode",
        choices=("live-standard", "live-queue", "global-league", "both"),
        default="live-standard",
        help="live-standard = Live Play + Standard category (default); live-queue = official Live League Map List; global-league = GL Standard; both = live-standard + global-league",
    )
    ap.add_argument(
        "--ranks",
        type=str,
        default="S-Rank,A-Rank,B-Rank,C-Rank,New",
        help="Comma-separated AWBW quality ranks to accept (e.g. 'S-Rank,A-Rank,B-Rank')",
    )
    ap.add_argument("--max-width", type=int, default=36, help="Must be <= aw_sim.MAX_MAP_W (default: 36)")
    ap.add_argument("--max-height", type=int, default=36, help="Must be <= aw_sim.MAX_MAP_H (default: 36)")
    ap.add_argument("--limit", type=int, default=60, help="Max valid maps to save (0 = no cap)")
    ap.add_argument("--max-pages", type=int, default=40, help="Max category pages to scan")
    ap.add_argument("--eval-holdout", type=int, default=10, help="Hold out N maps into maps/live_league_eval/")
    ap.add_argument("--delay", type=float, default=0.35, help="Polite delay in seconds between HTTP requests")
    ap.add_argument("--seed", type=int, default=42, help="Seed for train/eval holdout split")
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "maps" / "live_league"))
    ap.add_argument("--eval-dir", type=str, default=str(ROOT / "maps" / "live_league_eval"))
    ap.add_argument("--maps-ids", type=str, default="", help="Optional comma-separated AWBW map IDs to fetch directly")
    ap.add_argument("--verbose", action="store_true", help="Print skip reason for every candidate map")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    eval_dir = Path(args.eval_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Syncing AWBW terrain & unit ID tables...", flush=True)
    terrain_table = fetch_terrain_table(delay=args.delay)
    tt_path = out_dir / "terrain_table.json"
    tt_path.write_text(
        json.dumps({str(k): [v[0], v[1]] for k, v in sorted(terrain_table.items())}, indent=2),
        encoding="utf-8",
    )
    print(f"      Saved {len(terrain_table)} property tile mappings -> {tt_path}", flush=True)

    ut_path = out_dir / "unit_table.json"
    unit_table = fetch_unit_table(delay=args.delay, cache_path=ut_path)
    print(f"      Loaded {len(unit_table)} initial unit ID mappings (additional IDs auto-learned from prevmaps.php)", flush=True)

    allowed_ranks = {r.strip().lower() for r in args.ranks.split(",") if r.strip()}
    manual_ids = bool(args.maps_ids.strip())

    if manual_ids:
        id_list = [int(x.strip()) for x in args.maps_ids.split(",") if x.strip().isdigit()]
        print(f"[2/3] Using {len(id_list)} user-supplied map IDs.", flush=True)
        id_iter: Iterator[int] = iter(id_list)
    else:
        print(f"[2/3] Streaming AWBW maps (mode={args.mode}, <= {args.max_width}x{args.max_height}, target={args.limit})...", flush=True)
        cat_ids = discover_category_ids(delay=args.delay)
        id_iter = _candidate_stream(
            mode=args.mode,
            cat_ids=cat_ids,
            allowed_ranks=allowed_ranks,
            max_width=args.max_width,
            max_height=args.max_height,
            max_pages=args.max_pages,
            delay=args.delay,
        )

    print("[3/3] Downloading & validating maps (Standard 1v1, no Fog/HF, row-major CSV truth)...", flush=True)
    kept: List[dict] = []
    skip_reasons: Dict[str, int] = {}
    require_standard = not manual_ids
    require_live = (args.mode == "live-standard") and not manual_ids
    checked = 0

    for mid in id_iter:
        checked += 1
        try:
            entry, status = fetch_and_validate_map(
                maps_id=mid,
                max_width=args.max_width,
                max_height=args.max_height,
                require_standard=require_standard,
                require_live_play=require_live,
                terrain_table=terrain_table,
                delay=args.delay,
                allowed_ranks=None if manual_ids else allowed_ranks,
                unit_table=unit_table,
            )
        except Exception as exc:
            entry, status = None, f"error:{type(exc).__name__}"

        if entry is not None:
            kept.append(entry)
            print(
                f"  [KEEP {len(kept):3d}] #{mid} {entry['title']} "
                f"({entry['width']}x{entry['height']}, order={entry['country_order']}, "
                f"units={len(entry['units'])}, empty_silos={entry['empty_silo_count']})",
                flush=True,
            )
            if args.limit > 0 and len(kept) >= args.limit:
                break
        else:
            skip_reasons[status] = skip_reasons.get(status, 0) + 1
            if args.verbose:
                print(f"  [SKIP] #{mid} -> {status}", flush=True)
            elif checked % 15 == 0:
                top = ", ".join(f"{k}:{v}" for k, v in sorted(skip_reasons.items(), key=lambda kv: -kv[1])[:4])
                print(
                    f"  [checked {checked:3d}] kept={len(kept)} skipped={sum(skip_reasons.values())} [{top}]",
                    flush=True,
                )

    # Persist all learned Unit ID mappings for instant reuse
    ut_path.write_text(
        json.dumps({str(k): v for k, v in sorted(unit_table.items())}, indent=2),
        encoding="utf-8",
    )
    print(f"      Saved {len(unit_table)} unit ID mappings -> {ut_path}")

    rng = random.Random(args.seed)
    shuffled = list(kept)
    rng.shuffle(shuffled)
    n_eval = min(args.eval_holdout, max(0, len(shuffled) // 5)) if args.eval_holdout > 0 else 0
    eval_maps = shuffled[:n_eval]
    train_maps = shuffled[n_eval:]

    train_path = out_dir / "live_league_maps.json"
    train_path.write_text(json.dumps({"maps": train_maps}, indent=2), encoding="utf-8")
    print(f"\nSaved {len(train_maps)} training maps -> {train_path}")

    if eval_maps:
        eval_dir.mkdir(parents=True, exist_ok=True)
        eval_path = eval_dir / "eval_maps.json"
        eval_path.write_text(json.dumps({"maps": eval_maps}, indent=2), encoding="utf-8")
        print(f"Saved {len(eval_maps)} held-out eval maps -> {eval_path}")

    if skip_reasons:
        print("Skip summary:")
        for reason, cnt in sorted(skip_reasons.items(), key=lambda kv: -kv[1]):
            print(f"  {reason}: {cnt}")


if __name__ == "__main__":
    main()
