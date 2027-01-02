#!/usr/bin/env python3
"""Fetch & validate high-ELO Official Standard 1v1 AWBW replays for Behavioral Cloning (BC).

Supports two complementary sources:
  1. Hugging Face `battlelab/awbw-replays` (~963k AWBW games, 2022-08 .. 2026-12):
     - Downloads `index/games.parquet` once and filters strictly to simulator-compatible
       1v1 Standard games (nplayers=2, fog=False, team=False, funds=1000, no Tag COs,
       finished=True, days>=min_days, no replay defects / map drift).
     - Filters to [OFFICIAL] League matches (Global League `GL STD` + Live League `LL`/`Live League`
       or `--all-std` to allow non-league high-ELO Standard games).
     - Filters to matches where EITHER player has Standard ELO >= `--min-elo` (default 1000)
       using AWBW's live Standard leaderboard (`api/live/standings.php`) + Global League ELO
       table (scraped from `gamescompleted.php?type=std` / optional local JSON).
     - Validates every candidate `maps_id` once against `aw_sim`'s exact rules (<= max_w x max_h,
       2 armies, HQ/Lab, production, no live Pipe Seams 113/114, no Teleporters 195, no banned
       pre-deployed units) and caches results in `maps/bc_map_cache.json`.
     - Streams only the needed monthly `.tar.zst` shards (newest months first), extracts only
       matching game IDs, scans raw replay payloads to reject any match that builds/contains
       banned units (Black Bomb, Stealth, Piperunner, Oozium), and saves clean replays +
       `manifest.jsonl` under `--out-dir`.
  2. Live AWBW `gamescompleted.php?type=std` (optional, `--include-live --cookie "PHPSESSID=..."`):
     - Scrapes recent `[OFFICIAL]` Standard games (last ~7 days before AWBW deletes them),
       checks inline Global League ELO or Live League ELO >= `--min-elo`, validates maps,
       and downloads via `replay_download.php?games_id=<ID>`.

Dependencies:
    uv pip install pyarrow zstandard   (zstd CLI is also supported as automatic fallback)

Examples:
    # 1. Dry-run: inspect how many valid HF games pass OFFICIAL + >1000 ELO + map checks
    uv run python scripts/fetch_bc_replays.py --dry-run --min-elo 1000 --max-width 28 --max-height 26

    # 2. Download up to 2,000 validated replays from newest HF shards (e.g. 2026 months)
    uv run python scripts/fetch_bc_replays.py --limit 2000 --min-elo 1000 --max-width 28 --max-height 26

    # 3. Also pull fresh [OFFICIAL] games from the last 7 days on AWBW
    uv run python scripts/fetch_bc_replays.py --source live --cookie "PHPSESSID=YOUR_COOKIE" --min-elo 1000
"""
from __future__ import annotations

import argparse
import gzip
import html
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://awbw.amarriner.com"
HF_BASE = "https://huggingface.co/datasets/battlelab/awbw-replays/resolve/main"
USER_AGENT = "AdvanceWarsRL-BCFetcher/1.0 (+https://github.com/Deoxysis/AdvanceWars)"

# 28 COs supported by aw_sim (normalized lowercase alphanumeric)
SUPPORTED_COS: Set[str] = {
    "andy", "max", "sami", "nell", "hachi", "jake", "rachel",
    "olaf", "grit", "colin", "sasha",
    "eagle", "drake", "jess", "javier",
    "kanbei", "sonja", "sensei", "grimm",
    "flak", "lash", "adder", "hawke", "sturm", "jugger", "koal", "kindle", "vonbolt",
}

# Banned units not present in aw_sim's 22-unit roster
BANNED_UNIT_REGEX = re.compile(
    rb"(?:Black\s*Bomb|BlackBomb|Stealth|Piperunner|Pipe\s*Runner|Oozium)",
    flags=re.IGNORECASE,
)

# Official AWBW competitive Standard game title patterns in battlelab/awbw-replays
OFFICIAL_TITLE_PATTERNS = (
    re.compile(r"^\s*GL\s+STD\b", re.I),            # Global League Standard: "GL STD [T2]: A vs B"
    re.compile(r"^\s*Global\s+League\b", re.I),
    re.compile(r"^\s*Live\s+League\b", re.I),       # Live League
    re.compile(r"^\s*LL\s+(?:STD|Standard)\b", re.I),
    re.compile(r"^\s*Live\s+Queue\b", re.I),
    re.compile(r"\bLive\s+League\b", re.I),
    re.compile(r"^\s*AWBW\s+(?:Global|Live)\s+League\b", re.I),
    re.compile(r"^\s*\[OFFICIAL\]", re.I),
)


def _norm_user(name: Any) -> str:
    return str(name or "").strip().lower()


def _norm_co(name: Any) -> str:
    return re.sub(r"[^a-z]", "", str(name or "").strip().lower())


def _is_official_game_name(game_name: Any) -> bool:
    s = str(game_name or "").strip()
    if not s:
        return False
    return any(rx.search(s) for rx in OFFICIAL_TITLE_PATTERNS)


def _http_get_bytes(url: str, cookie: str = "", timeout: float = 45.0) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if cookie:
        headers["Cookie"] = cookie
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_file(url: str, dst: Path, timeout: float = 120.0) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_print = time.monotonic()
        with tmp.open("wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - last_print >= 3.0:
                    if total > 0:
                        pct = 100.0 * done / total
                        print(f"    downloaded {done/1e6:.1f}/{total/1e6:.1f} MB ({pct:.1f}%)...", flush=True)
                    else:
                        print(f"    downloaded {done/1e6:.1f} MB...", flush=True)
                    last_print = now
    os.replace(tmp, dst)


# ---------------------------------------------------------------------------
# 1. Load Map Validator from scripts/fetch_awbw_maps.py + Persistent Map Cache
# ---------------------------------------------------------------------------
def _load_map_fetcher_module():
    path = ROOT / "scripts" / "fetch_awbw_maps.py"
    if not path.exists():
        raise FileNotFoundError(f"Expected {path} to exist for map validation.")
    spec = importlib.util.spec_from_file_location("awbw_map_fetcher", str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class MapValidationCache:
    """Caches aw_sim compatibility checks per AWBW maps_id (both valid maps & skip reasons)."""

    def __init__(self, cache_path: Path, max_width: int, max_height: int, delay: float = 0.35):
        self.cache_path = cache_path
        self.max_width = max_width
        self.max_height = max_height
        self.delay = delay
        self.valid: Dict[int, dict] = {}
        self.invalid: Dict[int, str] = {}
        self._fetcher = None
        self._terrain_table: Optional[Dict[int, Tuple[str, Optional[str]]]] = None
        self._unit_table: Optional[Dict[int, str]] = None
        self._load_existing()

    def _load_existing(self) -> None:
        # 1. Seed from existing repo map bundles (zero HTTP calls for already-audited maps!)
        for rel in (
            "maps/live_league/live_league_maps.json",
            "maps/live_league_eval/eval_maps.json",
        ):
            p = ROOT / rel
            if not p.exists():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                for m in data.get("maps", []):
                    mid = int(m.get("maps_id", 0))
                    if mid > 0:
                        self.valid[mid] = m
            except Exception:
                pass

        # 2. Load saved terrain/unit tables if present
        tt_p = ROOT / "maps" / "live_league" / "terrain_table.json"
        if tt_p.exists():
            try:
                raw = json.loads(tt_p.read_text(encoding="utf-8"))
                self._terrain_table = {int(k): (v[0], v[1]) for k, v in raw.items()}
            except Exception:
                pass

        ut_p = ROOT / "maps" / "live_league" / "unit_table.json"
        if ut_p.exists():
            try:
                raw = json.loads(ut_p.read_text(encoding="utf-8"))
                self._unit_table = {int(k): str(v) for k, v in raw.items()}
            except Exception:
                pass

        # 3. Load persistent BC cache
        if self.cache_path.exists():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                for k, v in (raw.get("valid") or {}).items():
                    self.valid[int(k)] = v
                for k, v in (raw.get("invalid") or {}).items():
                    self.invalid[int(k)] = str(v)
            except Exception:
                pass

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".json.tmp")
        payload = {
            "max_width": self.max_width,
            "max_height": self.max_height,
            "valid": {str(k): v for k, v in sorted(self.valid.items())},
            "invalid": {str(k): v for k, v in sorted(self.invalid.items())},
        }
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self.cache_path)

    def _ensure_fetcher(self) -> None:
        if self._fetcher is None:
            self._fetcher = _load_map_fetcher_module()
        if not self._terrain_table:
            self._terrain_table = self._fetcher.fetch_terrain_table(delay=self.delay)
        if not self._unit_table:
            self._unit_table = self._fetcher.fetch_unit_table(delay=self.delay)

    def check_or_fetch(self, maps_id: int, allow_fetch: bool = True) -> Tuple[Optional[dict], str]:
        if maps_id in self.valid:
            m = self.valid[maps_id]
            w, h = int(m.get("width", 999)), int(m.get("height", 999))
            if w > self.max_width or h > self.max_height:
                return None, f"too_large:{w}x{h}"
            return m, "ok"

        if maps_id in self.invalid:
            reason = self.invalid[maps_id]
            # Re-check if it was only rejected previously for being slightly larger than a tighter cap
            if not reason.startswith("too_large:"):
                return None, reason

        if not allow_fetch:
            return None, "uncached_map"

        self._ensure_fetcher()
        try:
            # Validate strictly on simulator rules (no category tag restriction since replay metadata
            # already guarantees Standard 1v1, no Fog, 1000G funds!)
            entry, status = self._fetcher.fetch_and_validate_map(
                maps_id=maps_id,
                max_width=36,
                max_height=36,
                require_standard=False,
                require_live_play=False,
                terrain_table=self._terrain_table,
                delay=self.delay,
                allowed_ranks=None,
                unit_table=self._unit_table,
            )
        except Exception as exc:
            return None, f"map_fetch_err:{type(exc).__name__}"

        if entry is not None:
            self.valid[maps_id] = entry
            w, h = int(entry["width"]), int(entry["height"])
            if w > self.max_width or h > self.max_height:
                return None, f"too_large:{w}x{h}"
            return entry, "ok"

        # Cache permanent simulator incompatibilities (pipes 113/114, teleporter 195, banned units, >36x36)
        if not status.startswith("error:"):
            self.invalid[maps_id] = status
        return None, status


# ---------------------------------------------------------------------------
# 2. Player ELO Lookup (Live League API + Global League ratings from AWBW)
# ---------------------------------------------------------------------------
def fetch_elo_table(
    cache_path: Path,
    scrape_gl_pages: int = 8,
    delay: float = 0.25,
    refresh: bool = False,
) -> Dict[str, float]:
    """Builds a lowercase username -> max Standard ELO lookup table.

    Sources merged:
      1. AWBW Live League Standard leaderboard API (`api/live/standings.php`, anonymous JSON).
      2. Recent Global League Standard ELOs parsed inline from `gamescompleted.php?type=std`
         (and `ratings.php` if exposed).
    """
    elo_map: Dict[str, float] = {}
    if cache_path.exists() and not refresh:
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
        if age_hours < 24.0:
            try:
                elo_map = {str(k): float(v) for k, v in json.loads(cache_path.read_text(encoding="utf-8")).items()}
                if elo_map:
                    print(f"[ELO] Loaded {len(elo_map):,} cached Standard player ratings from {cache_path}", flush=True)
                    return elo_map
            except Exception:
                pass

    # Source A: Live League Standard leaderboard API
    try:
        req = urllib.request.Request(
            f"{BASE_URL}/api/live/standings.php",
            data=b'{"method":"leaderboard","filter":"all"}',
            headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=25.0) as resp:
            lb = json.loads(resp.read().decode("utf-8", errors="replace"))
        for row in (lb.get("players") or []):
            uname = _norm_user(row.get("name"))
            if not uname:
                continue
            try:
                std_elo = float(row.get("std") or 0.0)
            except (TypeError, ValueError):
                std_elo = 0.0
            if std_elo > 0:
                elo_map[uname] = max(elo_map.get(uname, 0.0), std_elo)
        print(f"[ELO] Fetched {len(elo_map):,} Live League Standard ratings from api/live/standings.php", flush=True)
    except Exception as exc:
        print(f"[ELO] Warning: Live League standings API failed ({exc})", flush=True)

    # Source B: Global League inline ratings from gamescompleted.php?type=std
    gl_added = 0
    for page_idx in range(scrape_gl_pages):
        start = 1 + page_idx * 50
        try:
            time.sleep(delay)
            page = _http_get_bytes(f"{BASE_URL}/gamescompleted.php?start={start}&type=std").decode("utf-8", errors="replace")
            # Matches profile links followed by inline rating e.g. profile.php?username=Foo">Foo</a> ... (1142.35)
            p_hits = list(re.finditer(r'profile\.php\?username=([^"&\'<>]+)[^>]*>[^<]*</a>', page, flags=re.I | re.S))
            for pi, pm in enumerate(p_hits):
                uname = _norm_user(urllib.parse.unquote(pm.group(1)))
                seg_end = p_hits[pi + 1].start() if pi + 1 < len(p_hits) else min(len(page), pm.end() + 260)
                tail = page[pm.end() : min(seg_end, pm.end() + 260)]
                em = re.search(r"\(\s*(\d{3,4}(?:\.\d+)?)\s*\)", tail)
                if not em:
                    continue
                rating = float(em.group(1))
                if uname and 400.0 <= rating <= 2500.0:
                    prev = elo_map.get(uname, 0.0)
                    if rating > prev:
                        elo_map[uname] = rating
                        if prev == 0.0:
                            gl_added += 1
        except Exception:
            break
    if gl_added > 0:
        print(f"[ELO] Added {gl_added:,} additional Global League player ratings from gamescompleted.php", flush=True)

    if elo_map:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(elo_map), encoding="utf-8")
    return elo_map


# ---------------------------------------------------------------------------
# 3. Replay Payload Inspection (Banned-Unit & Format Filter)
# ---------------------------------------------------------------------------
def _unpack_replay_bytes(raw: bytes) -> bytes:
    """Returns uncompressed replay text bytes from raw, gzip, or zip payloads."""
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            if not names:
                return b""
            inner = zf.read(names[0])
            return _unpack_replay_bytes(inner)
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw)
    return raw


def _replay_contains_banned_unit(raw_uncompressed: bytes) -> Optional[str]:
    m = BANNED_UNIT_REGEX.search(raw_uncompressed)
    return m.group(0).decode("ascii", errors="ignore") if m else None


# ---------------------------------------------------------------------------
# 4. Hugging Face `battlelab/awbw-replays` Index Filter + Shard Streamer
# ---------------------------------------------------------------------------
def _iter_tar_zst_members(zst_path: Path) -> Iterable[Tuple[str, bytes]]:
    """Streams (member_name, raw_bytes) from a .tar.zst shard using zstandard or zstd CLI."""
    try:
        import zstandard as zstd  # type: ignore

        with zst_path.open("rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                with tarfile.open(fileobj=reader, mode="r|*") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        f = tf.extractfile(member)
                        if f is not None:
                            yield member.name, f.read()
        return
    except ImportError:
        pass

    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise RuntimeError(
            "Neither Python `zstandard` nor `zstd` CLI is installed. "
            "Install with: uv pip install zstandard"
        )
    proc = subprocess.Popen(
        [zstd_bin, "-dc", str(zst_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                f = tf.extractfile(member)
                if f is not None:
                    yield member.name, f.read()
    finally:
        proc.stdout.close()
        proc.wait()


def _extract_gid_from_member_name(name: str) -> Optional[int]:
    stem = Path(name).name
    # Strip multi-extensions like 123456.txt.gz or 123456.zip
    m = re.search(r"(\d{5,9})", stem)
    return int(m.group(1)) if m else None


def run_hf_pipeline(
    args: argparse.Namespace,
    elo_map: Dict[str, float],
    map_cache: MapValidationCache,
    out_dir: Path,
    existing_ids: Set[int],
) -> List[dict]:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required to read Hugging Face index/games.parquet. "
            "Install with: uv pip install pyarrow zstandard"
        ) from exc

    index_path = out_dir / "hf_cache" / "games.parquet"
    if not index_path.exists() or args.refresh_index:
        print(f"[HF 1/4] Downloading {HF_BASE}/index/games.parquet ...", flush=True)
        _download_file(f"{HF_BASE}/index/games.parquet", index_path)
    else:
        print(f"[HF 1/4] Using cached index: {index_path}", flush=True)

    cols = [
        "id", "end_date", "end_month", "game_name", "map_name", "maps_id",
        "nplayers", "funds", "fog", "team", "powers", "weather", "capture_win",
        "cos", "tag_cos", "players", "days", "turns", "finished", "winners",
        "shard", "likely_replay_defect", "map_drift", "map_edited_after_game",
    ]
    tbl = pq.read_table(index_path, columns=cols)
    n_total = tbl.num_rows
    print(f"[HF 2/4] Filtering {n_total:,} indexed games...", flush=True)

    # Convert to Python column dicts in chunks so RAM stays low
    candidates: List[dict] = []
    stats = Counter()
    min_month = args.min_month.strip()

    for batch in tbl.to_batches(max_chunksize=50000):
        d = batch.to_pydict()
        blen = len(d["id"])
        for i in range(blen):
            gid = int(d["id"][i])
            if gid in existing_ids:
                stats["already_downloaded"] += 1
                continue
            if d["nplayers"][i] != 2:
                stats["not_2p"] += 1
                continue
            if d["fog"][i] is not False:
                stats["fog"] += 1
                continue
            if d["team"][i] is not False:
                stats["team"] += 1
                continue
            if d["funds"][i] != 1000:
                stats["non_1000_funds"] += 1
                continue
            if d["tag_cos"][i]:
                stats["tag_cos"] += 1
                continue
            if d["finished"][i] is not True:
                stats["unfinished"] += 1
                continue
            if d["likely_replay_defect"][i] is True:
                stats["replay_defect"] += 1
                continue
            if d["map_drift"][i] is True or d["map_edited_after_game"][i] is True:
                stats["map_drift"] += 1
                continue

            days = int(d["days"][i] or 0)
            if days < args.min_days:
                stats["too_short"] += 1
                continue

            end_month = str(d["end_month"][i] or "")
            if min_month and end_month < min_month:
                stats["before_min_month"] += 1
                continue

            gname = str(d["game_name"][i] or "")
            if not args.all_std and not _is_official_game_name(gname):
                stats["not_official"] += 1
                continue

            cos = d["cos"][i] or []
            if len(cos) != 2 or any(_norm_co(c) not in SUPPORTED_COS for c in cos):
                stats["unsupported_co"] += 1
                continue

            players = d["players"][i] or []
            if len(players) != 2:
                stats["bad_players"] += 1
                continue

            p_elos = [elo_map.get(_norm_user(p), 0.0) for p in players]
            max_elo = max(p_elos)
            if args.min_elo > 0 and max_elo < args.min_elo:
                stats["below_min_elo"] += 1
                continue

            mid = int(d["maps_id"][i] or 0)
            if mid <= 0:
                stats["missing_maps_id"] += 1
                continue

            candidates.append(
                {
                    "game_id": gid,
                    "source": "hf",
                    "end_date": str(d["end_date"][i] or ""),
                    "end_month": end_month,
                    "game_name": gname,
                    "map_name": str(d["map_name"][i] or ""),
                    "maps_id": mid,
                    "players": list(players),
                    "player_elos": p_elos,
                    "max_elo": max_elo,
                    "cos": [_norm_co(c) for c in cos],
                    "days": days,
                    "turns": int(d["turns"][i] or 0),
                    "powers": bool(d["powers"][i]) if d["powers"][i] is not None else True,
                    "weather": str(d["weather"][i] or "Clear"),
                    "capture_win": int(d["capture_win"][i] or 0),
                    "winners": list(d["winners"][i] or []),
                    "shard": str(d["shard"][i] or ""),
                }
            )

    print(
        f"    Passed metadata + OFFICIAL + ELO>={args.min_elo:.0f} filter: {len(candidates):,} games "
        f"across {len({c['maps_id'] for c in candidates}):,} unique maps.",
        flush=True,
    )
    top_skips = ", ".join(f"{k}:{v:,}" for k, v in stats.most_common(6))
    print(f"    Top metadata skips: {top_skips}", flush=True)

    if not candidates:
        return []

    # Sort newest months first, then highest ELO first
    candidates.sort(key=lambda c: (c["end_month"], c["max_elo"], c["days"]), reverse=True)

    # 3. Validate candidate maps (most-frequent maps first so we cover maximum games quickly)
    map_counts = Counter(c["maps_id"] for c in candidates)
    print(
        f"[HF 3/4] Validating maps (<= {args.max_width}x{args.max_height}, aw_sim rules) "
        f"[already cached: valid={len(map_cache.valid)}, invalid={len(map_cache.invalid)}]...",
        flush=True,
    )

    # Validate up to --max-new-maps uncached maps (ranked by game count so top maps get validated first)
    new_fetched = 0
    valid_map_ids: Set[int] = set()
    map_skip_counts = Counter()

    for mid, cnt in map_counts.most_common():
        allow_fetch = (not args.cached_maps_only) and (args.max_new_maps <= 0 or new_fetched < args.max_new_maps)
        was_cached = (mid in map_cache.valid) or (mid in map_cache.invalid)
        mentry, mstatus = map_cache.check_or_fetch(mid, allow_fetch=allow_fetch)
        if not was_cached and allow_fetch:
            new_fetched += 1
            if new_fetched % 20 == 0:
                map_cache.save()
                print(
                    f"    [maps] fetched={new_fetched} | valid_ids={len(valid_map_ids)} | "
                    f"top_skip={map_skip_counts.most_common(3)}",
                    flush=True,
                )
        if mentry is not None:
            valid_map_ids.add(mid)
        else:
            map_skip_counts[mstatus] += cnt

    map_cache.save()

    valid_candidates = [c for c in candidates if c["maps_id"] in valid_map_ids]
    print(
        f"    Simulator-valid games ready to extract: {len(valid_candidates):,} "
        f"across {len(valid_map_ids):,} valid maps.",
        flush=True,
    )
    if map_skip_counts:
        print("    Games skipped by map validation:", dict(map_skip_counts.most_common(6)), flush=True)

    if args.dry_run:
        by_shard = Counter(c["shard"] for c in valid_candidates)
        print("    [DRY-RUN] Top shards:", by_shard.most_common(10), flush=True)
        return []

    # Respect --limit by prioritizing newest shards & highest ELO
    if args.limit > 0 and len(valid_candidates) > args.limit * 1.15:
        # Keep slight headroom for banned-unit rejections inside replays
        pool = valid_candidates[: int(args.limit * 1.25)]
    else:
        pool = valid_candidates

    # Group by shard (newest shards first)
    by_shard_map: Dict[str, Dict[int, dict]] = defaultdict(dict)
    for c in pool:
        if c["shard"]:
            by_shard_map[c["shard"]][c["game_id"]] = c

    shard_order = sorted(by_shard_map.keys(), reverse=True)
    replays_dir = out_dir / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)
    shard_cache_dir = out_dir / "hf_cache" / "shards"
    shard_cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[HF 4/4] Extracting replays from up to {len(shard_order)} monthly shards...", flush=True)
    saved_entries: List[dict] = []
    banned_skips = Counter()

    for s_idx, shard_rel in enumerate(shard_order, 1):
        if args.limit > 0 and len(saved_entries) >= args.limit:
            break
        wanted = by_shard_map[shard_rel]
        shard_path = shard_cache_dir / Path(shard_rel).name
        if not shard_path.exists():
            print(
                f"  [{s_idx}/{len(shard_order)}] Downloading {shard_rel} "
                f"(want {len(wanted)} games)...",
                flush=True,
            )
            _download_file(f"{HF_BASE}/{shard_rel}", shard_path)
        else:
            print(f"  [{s_idx}/{len(shard_order)}] Reading cached {shard_path.name} (want {len(wanted)})...", flush=True)

        found_here = 0
        for member_name, raw_bytes in _iter_tar_zst_members(shard_path):
            gid = _extract_gid_from_member_name(member_name)
            if gid is None or gid not in wanted:
                continue
            try:
                unpacked = _unpack_replay_bytes(raw_bytes)
            except Exception:
                banned_skips["corrupt_replay"] += 1
                continue
            if not unpacked:
                banned_skips["empty_replay"] += 1
                continue

            bad_unit = _replay_contains_banned_unit(unpacked)
            if bad_unit:
                banned_skips[f"banned_unit:{bad_unit}"] += 1
                continue

            dst_gz = replays_dir / f"{gid}.replay.gz"
            with gzip.open(dst_gz, "wb", compresslevel=6) as gz:
                gz.write(unpacked)

            meta = dict(wanted[gid])
            meta["replay_file"] = str(dst_gz.relative_to(out_dir))
            meta["uncompressed_bytes"] = len(unpacked)
            saved_entries.append(meta)
            found_here += 1
            if args.limit > 0 and len(saved_entries) >= args.limit:
                break

        print(
            f"    -> extracted {found_here}/{len(wanted)} clean replays "
            f"(total saved={len(saved_entries)})",
            flush=True,
        )
        if not args.keep_shards and shard_path.exists():
            shard_path.unlink()

    if banned_skips:
        print("    Replay content skips:", dict(banned_skips.most_common(6)), flush=True)
    return saved_entries


# ---------------------------------------------------------------------------
# 5. Live AWBW `gamescompleted.php?type=std` Scraper (Optional, requires cookie)
# ---------------------------------------------------------------------------
def _parse_gamescompleted_page(page: str) -> List[dict]:
    """Parses completed Standard game rows from gamescompleted.php?type=std."""
    anchors = list(re.finditer(r'name=["\']game_(\d+)["\']', page, flags=re.I))
    out: List[dict] = []
    for idx, m in enumerate(anchors):
        gid = int(m.group(1))
        start = m.start()
        end = anchors[idx + 1].start() if idx + 1 < len(anchors) else min(len(page), start + 14000)
        block = page[start:end]

        is_official = bool(re.search(r">\s*OFFICIAL\s*<", block, flags=re.I))
        m_title = re.search(r"game\.php\?games_id=\d+[^>]*>.*?<b>([^<]+)</b>.*?<b>([^<]+)</b>", block, flags=re.I | re.S)
        gname = html.unescape(m_title.group(2)).strip() if m_title else f"game_{gid}"

        m_day = re.search(r"<b>\s*Day\s+(\d+)\s*</b>", block, flags=re.I)
        days = int(m_day.group(1)) if m_day else 0

        m_end = re.search(r"Ended\s+on\s+([0-9/\-]+)", block, flags=re.I)
        end_date = m_end.group(1) if m_end else ""

        m_map = re.search(r"prevmaps\.php\?maps_id=(\d+)", block, flags=re.I)
        maps_id = int(m_map.group(1)) if m_map else 0

        fog_on = bool(re.search(r"<b>\s*Fog\s*</b>.*?<span[^>]*>\s*On\s*<", block, flags=re.I | re.S))
        m_funds = re.search(r"<b>\s*Funds\s*</b>.*?<span[^>]*>\s*([0-9,]+)\s*<", block, flags=re.I | re.S)
        funds = int(m_funds.group(1).replace(",", "")) if m_funds else 1000

        # Extract players & optional inline Global League ELOs (non-overlapping spans)
        players: List[str] = []
        inline_elos: List[float] = []
        p_matches = list(
            re.finditer(r'profile\.php\?username=([^"&\'<>]+)[^>]*>[^<]*</a>', block, flags=re.I | re.S)
        )
        for pi, pm in enumerate(p_matches):
            uname = html.unescape(urllib.parse.unquote(pm.group(1))).strip()
            if not uname or uname in players:
                continue
            seg_end = p_matches[pi + 1].start() if pi + 1 < len(p_matches) else min(len(block), pm.end() + 240)
            tail = block[pm.end() : min(seg_end, pm.end() + 240)]
            em = re.search(r"\(\s*(\d{3,4}(?:\.\d+)?)\s*\)", tail)
            players.append(uname)
            inline_elos.append(float(em.group(1)) if em else 0.0)

        out.append(
            {
                "game_id": gid,
                "source": "awbw_live",
                "is_official": is_official,
                "game_name": gname,
                "maps_id": maps_id,
                "days": days,
                "end_date": end_date,
                "fog": fog_on,
                "funds": funds,
                "players": players,
                "inline_elos": inline_elos,
            }
        )
    return out


def run_live_pipeline(
    args: argparse.Namespace,
    elo_map: Dict[str, float],
    map_cache: MapValidationCache,
    out_dir: Path,
    existing_ids: Set[int],
) -> List[dict]:
    if not args.dry_run and not args.cookie:
        print(
            "[LIVE] Skipping live replay_download.php (AWBW requires --cookie 'PHPSESSID=...'). "
            "Pass --cookie from your logged-in browser or use --source hf.",
            flush=True,
        )
        return []

    replays_dir = out_dir / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)
    saved: List[dict] = []
    skips = Counter()

    for page_idx in range(args.live_pages):
        if args.limit > 0 and len(saved) >= args.limit:
            break
        start = 1 + page_idx * 50
        time.sleep(args.delay)
        page = _http_get_bytes(f"{BASE_URL}/gamescompleted.php?start={start}&type=std", cookie=args.cookie).decode(
            "utf-8", errors="replace"
        )
        rows = _parse_gamescompleted_page(page)
        if not rows:
            break

        for r in rows:
            if args.limit > 0 and len(saved) >= args.limit:
                break
            gid = r["game_id"]
            if gid in existing_ids:
                skips["already_downloaded"] += 1
                continue
            if not args.all_std and not r["is_official"]:
                skips["not_official"] += 1
                continue
            if r["fog"] or r["funds"] != 1000 or len(r["players"]) != 2:
                skips["non_std_rules"] += 1
                continue
            if r["days"] < args.min_days:
                skips["too_short"] += 1
                continue

            p_elos = [
                max(r["inline_elos"][k], elo_map.get(_norm_user(r["players"][k]), 0.0))
                for k in range(2)
            ]
            max_elo = max(p_elos)
            if args.min_elo > 0 and max_elo < args.min_elo:
                skips["below_min_elo"] += 1
                continue

            mentry, mstatus = map_cache.check_or_fetch(r["maps_id"], allow_fetch=not args.cached_maps_only)
            if mentry is None:
                skips[f"map:{mstatus}"] += 1
                continue

            if args.dry_run:
                saved.append({**r, "player_elos": p_elos, "max_elo": max_elo})
                continue

            time.sleep(args.delay)
            raw = _http_get_bytes(f"{BASE_URL}/replay_download.php?games_id={gid}", cookie=args.cookie)
            if raw.lstrip().startswith(b"{"):
                skips["download_err_json"] += 1
                continue
            try:
                unpacked = _unpack_replay_bytes(raw)
            except Exception:
                skips["corrupt_replay"] += 1
                continue
            bad_unit = _replay_contains_banned_unit(unpacked)
            if bad_unit:
                skips[f"banned_unit:{bad_unit}"] += 1
                continue

            dst_gz = replays_dir / f"{gid}.replay.gz"
            with gzip.open(dst_gz, "wb", compresslevel=6) as gz:
                gz.write(unpacked)
            saved.append(
                {
                    "game_id": gid,
                    "source": "awbw_live",
                    "end_date": r["end_date"],
                    "game_name": r["game_name"],
                    "maps_id": r["maps_id"],
                    "players": r["players"],
                    "player_elos": p_elos,
                    "max_elo": max_elo,
                    "days": r["days"],
                    "replay_file": str(dst_gz.relative_to(out_dir)),
                    "uncompressed_bytes": len(unpacked),
                }
            )
            existing_ids.add(gid)

        print(f"  [live page {page_idx+1:2d}] kept={len(saved)} skips={dict(skips.most_common(4))}", flush=True)

    map_cache.save()
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch & validate high-ELO Official Standard AWBW replays for BC")
    ap.add_argument("--source", choices=("hf", "live", "both"), default="hf", help="Replay source (default: hf)")
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "data" / "bc_replays"))
    ap.add_argument("--min-elo", type=float, default=1000.0, help="Require EITHER player ELO >= N (default: 1000)")
    ap.add_argument("--min-days", type=int, default=8, help="Drop quick resigns/boots shorter than N days")
    ap.add_argument("--min-month", type=str, default="2025-01", help="Earliest HF shard YYYY-MM (default: 2025-01)")
    ap.add_argument("--max-width", type=int, default=28, help="Max map width (<= 36; 28 keeps T4 BC fast)")
    ap.add_argument("--max-height", type=int, default=26, help="Max map height (<= 36; 26 keeps T4 BC fast)")
    ap.add_argument("--limit", type=int, default=2000, help="Max clean replays to save (0 = unlimited)")
    ap.add_argument("--max-new-maps", type=int, default=250, help="Cap new AWBW map validations per run (0 = no cap)")
    ap.add_argument("--cached-maps-only", action="store_true", help="Only accept maps already in cache/live_league")
    ap.add_argument("--all-std", action="store_true", help="Allow non-OFFICIAL Standard games too (still applies ELO filter)")
    ap.add_argument("--keep-shards", action="store_true", help="Keep downloaded .tar.zst shards on disk")
    ap.add_argument("--refresh-index", action="store_true", help="Re-download HF games.parquet")
    ap.add_argument("--refresh-elo", action="store_true", help="Re-fetch ELO tables even if cached <24h")
    ap.add_argument("--cookie", type=str, default="", help="AWBW Cookie header (e.g. 'PHPSESSID=...') for --source live/both")
    ap.add_argument("--live-pages", type=int, default=20, help="Max gamescompleted.php pages to scan in live mode")
    ap.add_argument("--delay", type=float, default=0.35, help="Polite HTTP delay (sec) for awbw.amarriner.com")
    ap.add_argument("--dry-run", action="store_true", help="Count & validate without downloading shards/replays")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    existing_ids: Set[int] = set()
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                existing_ids.add(int(json.loads(line)["game_id"]))
            except Exception:
                pass
        print(f"[INIT] Found {len(existing_ids):,} previously downloaded replays in {manifest_path}", flush=True)

    elo_map = fetch_elo_table(
        cache_path=out_dir / "elo_cache.json",
        scrape_gl_pages=8,
        delay=args.delay,
        refresh=args.refresh_elo,
    )
    map_cache = MapValidationCache(
        cache_path=ROOT / "maps" / "bc_map_cache.json",
        max_width=args.max_width,
        max_height=args.max_height,
        delay=args.delay,
    )

    new_entries: List[dict] = []
    if args.source in ("hf", "both"):
        new_entries.extend(run_hf_pipeline(args, elo_map, map_cache, out_dir, existing_ids))
    if args.source in ("live", "both"):
        new_entries.extend(run_live_pipeline(args, elo_map, map_cache, out_dir, existing_ids))

    if not args.dry_run and new_entries:
        with manifest_path.open("a", encoding="utf-8") as mf:
            for row in new_entries:
                mf.write(json.dumps(row) + "\n")
        print(f"\n[DONE] Saved {len(new_entries):,} new clean replays -> {out_dir / 'replays'}", flush=True)
        print(f"       Manifest updated: {manifest_path} (total={len(existing_ids) + len(new_entries):,})", flush=True)
        print(f"       Map cache updated: {map_cache.cache_path} (valid={len(map_cache.valid)}, invalid={len(map_cache.invalid)})", flush=True)


if __name__ == "__main__":
    main()
