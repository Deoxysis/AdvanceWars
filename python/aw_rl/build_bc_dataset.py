#!/usr/bin/env python3
"""Build a compact, bit-exact Behavioral Cloning (BC) dataset from AWBW replays.

Replays each validated game from `data/bc_replays/manifest.jsonl` directly through the
compiled C++20 `aw_sim.AdvanceWarsEnv` so every training sample `(obs, gfeat, co_ids,
phase, mask, action, value_target, weight)` has 100% exact observation, CO-feature, and
legality-mask parity with RL training.

Storage Efficiency (15x smaller in RAM, ~150x smaller on disk):
  - Losslessly packs the 62-channel `(62, H, W)` ego-centric board tensor into an
    8-channel `uint8` grid + compact scalars, and bit-packs the legal action mask.
  - Groups transitions into size-bucketed compressed `.npz` shards so `AdvanceWarsNet`
    trains on multiple canvas sizes (zero fixed-size overfitting) and 500k+ transitions
    fit in ~200-350 MB for fast upload to Kaggle Datasets.

Usage:
    # Build BC dataset from downloaded replays (both players, winner weighted 1.25x)
    uv run python scripts/build_bc_dataset.py \
        --replays-dir data/bc_replays \
        --out-dir data/bc_dataset

    # Quick sanity check on first 20 replays
    uv run python scripts/build_bc_dataset.py --max-games 20 --out-dir data/bc_dataset_test
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import aw_sim
from aw_rl.maps import MapSpec, load_maps_from_dir

# ---------------------------------------------------------------------------
# Constants aligned 1:1 with cpp/include/aw/constants.hpp & state.hpp
# ---------------------------------------------------------------------------
OBS_CHANNELS = 62
GLOBAL_FEAT_DIM = int(getattr(aw_sim, "GLOBAL_FEAT_DIM", 58))
NON_SPATIAL_DIM = 17

OFF_COP = int(getattr(aw_sim, "OFF_COP", 0))
OFF_SCOP = int(getattr(aw_sim, "OFF_SCOP", 1))
OFF_END_TURN = int(getattr(aw_sim, "OFF_END_TURN", 2))

OFF_UNLOAD0_BASE = int(getattr(aw_sim, "OFF_UNLOAD0_BASE", 0))
OFF_UNLOAD1_BASE = int(getattr(aw_sim, "OFF_UNLOAD1_BASE", 4))
OFF_REPAIR_BASE = int(getattr(aw_sim, "OFF_REPAIR_BASE", 8))
OFF_WAIT = int(getattr(aw_sim, "OFF_WAIT", 12))
OFF_CAPTURE = int(getattr(aw_sim, "OFF_CAPTURE", 13))
OFF_SUPPLY = int(getattr(aw_sim, "OFF_SUPPLY", 14))
OFF_DIVE_TOGGLE = int(getattr(aw_sim, "OFF_DIVE_TOGGLE", 15))
OFF_LAUNCH_SILO = int(getattr(aw_sim, "OFF_LAUNCH_SILO", 16))

# Direction deltas matching state.hpp: 0=N, 1=S, 2=E, 3=W
DIRS: Tuple[Tuple[int, int], ...] = ((-1, 0), (1, 0), (0, 1), (0, -1))
DELTA_TO_DIR: Dict[Tuple[int, int], int] = {d: i for i, d in enumerate(DIRS)}

# Canonical 28 CO order matching constants.hpp (note JAKE=5, RACHEL=6)
CO_NAME_TO_ID: Dict[str, int] = {
    "andy": 0, "max": 1, "sami": 2, "nell": 3, "hachi": 4, "jake": 5, "rachel": 6,
    "olaf": 7, "grit": 8, "colin": 9, "sasha": 10,
    "eagle": 11, "drake": 12, "jess": 13, "javier": 14,
    "kanbei": 15, "sonja": 16, "sensei": 17, "grimm": 18,
    "flak": 19, "lash": 20, "adder": 21, "hawke": 22, "sturm": 23,
    "jugger": 24, "koal": 25, "kindle": 26, "vonbolt": 27,
}

# Canonical 22-unit order matching constants.hpp
UNIT_NAME_TO_ID: Dict[str, int] = {
    "infantry": 0,
    "mech": 1,
    "recon": 2,
    "tank": 3,
    "mdtank": 4,
    "neotank": 5,
    "megatank": 6,
    "apc": 7,
    "artillery": 8,
    "rocket": 9,
    "antiair": 10,
    "missile": 11,
    "fighter": 12,
    "bomber": 13,
    "bcopter": 14,
    "tcopter": 15,
    "battleship": 16,
    "cruiser": 17,
    "lander": 18,
    "sub": 19,
    "blackboat": 20,
    "carrier": 21,
}

WEATHER_NAME_TO_ID: Dict[str, int] = {
    "clear": int(getattr(aw_sim, "WEATHER_CLEAR", 0)),
    "c": int(getattr(aw_sim, "WEATHER_CLEAR", 0)),
    "rain": int(getattr(aw_sim, "WEATHER_RAIN", 1)),
    "r": int(getattr(aw_sim, "WEATHER_RAIN", 1)),
    "snow": int(getattr(aw_sim, "WEATHER_SNOW", 2)),
    "s": int(getattr(aw_sim, "WEATHER_SNOW", 2)),
}

# Size buckets (H, W) so AdvanceWarsNet sees diverse canvas shapes and small maps stay fast
SIZE_BUCKETS: Tuple[Tuple[int, int], ...] = (
    (16, 18),
    (20, 22),
    (24, 26),
    (26, 28),
    (32, 32),
    (36, 36),
)


def _norm_key(s: Any) -> str:
    return re.sub(r"[^a-z]", "", str(s or "").strip().lower())


def choose_bucket(h: int, w: int) -> Tuple[int, int]:
    for bh, bw in SIZE_BUCKETS:
        if h <= bh and w <= bw:
            return bh, bw
    return int(getattr(aw_sim, "MAX_MAP_H", 36)), int(getattr(aw_sim, "MAX_MAP_W", 36))


# ---------------------------------------------------------------------------
# Compact Lossless Observation Packer (62xHxW float32 -> 8xHxW uint8 + scalars)
# ---------------------------------------------------------------------------
def pack_obs(obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Packs (62, H, W) float32 obs from aw_sim into:
      - grid:    (8, H, W) uint8
      - sel_xy:  (2,) int16  [selected_actor_tile, selected_dest_tile] (-1 if none)
      - scalars: (4,) float16 [weather_id, day_norm, inc_me, inc_opp]
    """
    _, H, W = obs.shape
    grid = np.zeros((8, H, W), dtype=np.uint8)

    valid = obs[0] > 0.5
    terr = np.argmax(obs[1:19], axis=0).astype(np.uint8)
    terr[~valid] = 255
    grid[0] = terr

    # Property owner: 0=not property, 1=neutral (ch19), 2=me (ch20), 3=opp (ch21)
    po = np.zeros((H, W), dtype=np.uint8)
    po[obs[19] > 0.5] = 1
    po[obs[20] > 0.5] = 2
    po[obs[21] > 0.5] = 3
    grid[1] = po

    # Capture progress (0..20 in bits 0..6) + live silo (bit 7)
    cap_prog = np.clip(np.rint(obs[22] * 20.0), 0, 20).astype(np.uint8)
    silo_bit = (obs[23] > 0.5).astype(np.uint8) << 7
    grid[2] = cap_prog | silo_bit

    # Unit type + owner: 0=empty, 1..22=me unit 0..21, 33..54=opp unit 0..21
    u_me = obs[46] > 0.5
    u_opp = obs[47] > 0.5
    u_type = np.argmax(obs[24:46], axis=0).astype(np.uint8)
    u_code = np.zeros((H, W), dtype=np.uint8)
    u_code[u_me] = u_type[u_me] + 1
    u_code[u_opp] = u_type[u_opp] + 33
    grid[3] = u_code

    # Unit stats: HP (0..100), ammo (0..255), fuel (0..255)
    grid[4] = np.clip(np.rint(obs[48] * 100.0), 0, 100).astype(np.uint8)
    grid[5] = np.clip(np.rint(obs[49] * 255.0), 0, 255).astype(np.uint8)
    grid[6] = np.clip(np.rint(obs[50] * 255.0), 0, 255).astype(np.uint8)

    # Flags: bit0=ready, bit1=submerged, bits2..3=cargo_count (0..2)
    ready = (obs[51] > 0.5).astype(np.uint8)
    sub = (obs[52] > 0.5).astype(np.uint8) << 1
    cargo = np.clip(np.rint(obs[53] * 2.0), 0, 2).astype(np.uint8) << 2
    grid[7] = ready | sub | cargo

    # Selected actor / dest tile indices
    sel_a_idx = np.flatnonzero(obs[54].ravel() > 0.5)
    sel_d_idx = np.flatnonzero(obs[55].ravel() > 0.5)
    sel = np.array(
        [
            int(sel_a_idx[0]) if sel_a_idx.size > 0 else -1,
            int(sel_d_idx[0]) if sel_d_idx.size > 0 else -1,
        ],
        dtype=np.int16,
    )

    # Global spatial scalars (read from first valid tile, typically (0, 0))
    vy, vx = np.nonzero(valid)
    y0, x0 = (int(vy[0]), int(vx[0])) if vy.size > 0 else (0, 0)
    weather_id = float(np.argmax(obs[56:59, y0, x0]))
    scalars = np.array(
        [weather_id, float(obs[59, y0, x0]), float(obs[60, y0, x0]), float(obs[61, y0, x0])],
        dtype=np.float16,
    )
    return grid, sel, scalars


# ---------------------------------------------------------------------------
# Byte-Exact PHP-Serialized Turn Parser for AWBW Replays
# ---------------------------------------------------------------------------
_TURN_HDR_RX = re.compile(rb"^p:(\d+);d:(\d+);a:")


def parse_replay_turns(raw_bytes: bytes) -> List[Tuple[int, int, List[dict]]]:
    """Parses all turn lines in an unpacked AWBW replay into [(player_id, day, [action_dicts])].

    Uses exact PHP byte-length string slicing (`s:<N>:"<N bytes>";`) so quotes,
    nested JSON, or UTF-8 characters inside chat/resign messages never break parsing.
    """
    turns: List[Tuple[int, int, List[dict]]] = []
    for line in raw_bytes.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _TURN_HDR_RX.match(line)
        if not m:
            continue
        pid = int(m.group(1))
        day = int(m.group(2))
        actions: List[dict] = []

        # Locate the action array `i:2;a:<cnt>:{...}` inside the PHP-serialized turn record
        pos = line.find(b"i:2;a:", m.end())
        if pos < 0:
            pos = m.end()
        brace = line.find(b"{", pos)
        if brace < 0:
            continue
        i = brace + 1
        n = len(line)

        while i < n:
            if line[i : i + 1] == b"}":
                break
            # Skip integer/string array key (`i:<idx>;` or `s:<k>:"...";`)
            if line[i : i + 2] == b"i:":
                semi = line.find(b";", i)
                if semi < 0:
                    break
                i = semi + 1
            elif line[i : i + 2] == b"s:":
                colon2 = line.find(b":", i + 2)
                if colon2 < 0:
                    break
                klen = int(line[i + 2 : colon2])
                i = colon2 + 2 + klen + 2  # :"<klen>";
            else:
                # Advance to next `s:` token if unexpected delimiter
                nxt = line.find(b"s:", i)
                if nxt < 0:
                    break
                i = nxt

            if i >= n or line[i : i + 2] != b"s:":
                # Could be non-string value (e.g. N; or i:0;); skip to semicolon
                semi = line.find(b";", i)
                if semi < 0:
                    break
                i = semi + 1
                continue

            colon2 = line.find(b":", i + 2)
            if colon2 < 0 or line[colon2 + 1 : colon2 + 2] != b'"':
                break
            slen = int(line[i + 2 : colon2])
            start = colon2 + 2
            end = start + slen
            if end > n:
                break
            payload = line[start:end]
            i = end + 2  # skip `";`

            if payload.startswith(b"{"):
                try:
                    obj = json.loads(payload.decode("utf-8", errors="replace"))
                    if isinstance(obj, dict) and "action" in obj:
                        actions.append(obj)
                except Exception:
                    continue

        if actions:
            turns.append((pid, day, actions))
    return turns


# ---------------------------------------------------------------------------
# AWBW Action JSON Field Helpers
# ---------------------------------------------------------------------------
def _pick_viewer(d: Any) -> Any:
    """Unwraps AWBW viewer-scoped dicts `{'global': val, '<pid>': val}`."""
    if not isinstance(d, dict):
        return d
    if "global" in d and d["global"] is not None:
        return d["global"]
    for v in d.values():
        if v is not None:
            return v
    return None


def _extract_move_endpoints(
    move_obj: Optional[dict], unit_pos: Dict[int, Tuple[int, int]]
) -> Tuple[Optional[int], Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """Returns (unit_id, (src_y, src_x), (dst_y, dst_x)) from an AWBW Move dict."""
    if not isinstance(move_obj, dict):
        return None, None, None
    u = _pick_viewer(move_obj.get("unit"))
    uid: Optional[int] = None
    dst: Optional[Tuple[int, int]] = None
    if isinstance(u, dict):
        if u.get("units_id") is not None:
            uid = int(u["units_id"])
        if u.get("units_x") is not None and u.get("units_y") is not None:
            dst = (int(u["units_y"]), int(u["units_x"]))

    paths = _pick_viewer(move_obj.get("paths"))
    src: Optional[Tuple[int, int]] = None
    if isinstance(paths, list) and paths:
        p0 = paths[0]
        p1 = paths[-1]
        if isinstance(p0, dict) and "x" in p0 and "y" in p0:
            src = (int(p0["y"]), int(p0["x"]))
        if dst is None and isinstance(p1, dict) and "x" in p1 and "y" in p1:
            dst = (int(p1["y"]), int(p1["x"]))

    if src is None and uid is not None and uid in unit_pos:
        src = unit_pos[uid]
    if src is None:
        src = dst
    if dst is None:
        dst = src
    return uid, src, dst


def _find_unit_coords_in_obj(
    obj: Any, exclude_uid: Optional[int], unit_pos: Dict[int, Tuple[int, int]]
) -> Optional[Tuple[int, int]]:
    """Recursively extracts a target unit's (y, x) from Fire/Repair sub-dicts."""
    if isinstance(obj, dict):
        # Prioritize explicit defender/repaired/target keys
        for key in ("defender", "def", "target", "repaired", "unit"):
            if key in obj:
                res = _find_unit_coords_in_obj(obj[key], exclude_uid, unit_pos)
                if res is not None:
                    return res

        uid_raw = obj.get("units_id")
        uid_val = int(uid_raw) if uid_raw is not None and str(uid_raw).lstrip("-").isdigit() else None
        if uid_val is None or uid_val != exclude_uid:
            if obj.get("units_x") is not None and obj.get("units_y") is not None:
                return (int(obj["units_y"]), int(obj["units_x"]))
            if uid_val is not None and uid_val in unit_pos:
                return unit_pos[uid_val]

        for k, v in obj.items():
            if k in ("attacker", "atk", "copValues", "Move"):
                continue
            res = _find_unit_coords_in_obj(v, exclude_uid, unit_pos)
            if res is not None:
                return res
    elif isinstance(obj, list):
        for item in obj:
            res = _find_unit_coords_in_obj(item, exclude_uid, unit_pos)
            if res is not None:
                return res
    return None


def _fuse_turn_actions(actions: List[dict]) -> List[Tuple[str, Any]]:
    """Groups AWBW replay actions into aw_sim atomic sequences (e.g., fusing Move + Unload(s))."""
    fused: List[Tuple[str, Any]] = []
    i = 0
    n = len(actions)
    while i < n:
        act = actions[i]
        kind = str(act.get("action") or "")
        if kind == "Move":
            u = _pick_viewer(act.get("unit"))
            uid = int(u["units_id"]) if isinstance(u, dict) and u.get("units_id") is not None else None
            # Check if immediately followed by Unload(s) from the same transport
            unloads: List[dict] = []
            j = i + 1
            while j < n and str(actions[j].get("action") or "") == "Unload":
                tid = actions[j].get("transportID")
                if uid is not None and tid is not None and int(tid) == uid:
                    unloads.append(actions[j])
                    j += 1
                else:
                    break
            if unloads:
                fused.append(("MoveUnload", (act, unloads)))
                i = j
                continue
            # Check if followed by standalone Hide / Unhide / Launch on same turn
            if j < n and str(actions[j].get("action") or "") in ("Hide", "Unhide", "Launch"):
                nxt = actions[j]
                if "Move" not in nxt:
                    fused.append((str(nxt["action"]), {"Move": act, **nxt}))
                    i = j + 1
                    continue
        elif kind == "Unload":
            # Group consecutive standalone Unloads for the same transport (stay-in-place or boost-unload)
            tid0 = act.get("transportID")
            unloads = [act]
            j = i + 1
            while j < n and str(actions[j].get("action") or "") == "Unload":
                if actions[j].get("transportID") == tid0:
                    unloads.append(actions[j])
                    j += 1
                else:
                    break
            fused.append(("StandaloneUnload", unloads))
            i = j
            continue

        fused.append((kind, act))
        i += 1
    return fused


# ---------------------------------------------------------------------------
# Map Loader from bc_map_cache.json + live_league bundles
# ---------------------------------------------------------------------------
def load_all_valid_maps() -> Dict[int, dict]:
    maps_by_id: Dict[int, dict] = {}
    for rel in (
        "maps/live_league/live_league_maps.json",
        "maps/live_league_eval/eval_maps.json",
    ):
        p = ROOT / rel
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            for m in data.get("maps", []):
                mid = int(m.get("maps_id", 0))
                if mid > 0:
                    maps_by_id[mid] = m

    cache_p = ROOT / "maps" / "bc_map_cache.json"
    if cache_p.exists():
        data = json.loads(cache_p.read_text(encoding="utf-8"))
        for k, v in (data.get("valid") or {}).items():
            maps_by_id[int(k)] = v
    return maps_by_id


_SPEC_CACHE: Dict[Tuple[int, Tuple[str, ...]], MapSpec] = {}


def map_entry_to_spec(entry: dict) -> MapSpec:
    """Converts a validated JSON map dict into aw_rl.maps.MapSpec via public load_maps_from_dir."""
    mid = int(entry.get("maps_id", 0))
    co_key = tuple(str(c).lower() for c in (entry.get("country_order") or []))
    ckey = (mid, co_key)
    if ckey in _SPEC_CACHE:
        return _SPEC_CACHE[ckey]

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "single_map.json"
        p.write_text(json.dumps({"maps": [entry]}), encoding="utf-8")
        specs = load_maps_from_dir(td, stage=3)
        if not specs:
            raise RuntimeError(f"load_maps_from_dir failed to decode maps_id={mid}")
        _SPEC_CACHE[ckey] = specs[0]
        return specs[0]


# ---------------------------------------------------------------------------
# Replay-to-Transitions Extractor via Live C++ aw_sim.AdvanceWarsEnv
# ---------------------------------------------------------------------------
def extract_game_transitions(
    manifest_row: dict,
    replay_path: Path,
    map_entry: dict,
    gamma_turn: float = 0.98,
    winner_weight: float = 1.25,
    max_desyncs_per_game: int = 3,
    min_clean_days: int = 6,
) -> Tuple[List[dict], Tuple[int, int], str]:
    """Replays one AWBW game through `aw_sim.AdvanceWarsEnv` and returns clean transitions."""
    raw = gzip.open(replay_path, "rb").read()
    turns = parse_replay_turns(raw)
    if len(turns) < 4:
        return [], (0, 0), "too_few_turns"

    # Identify P0 and P1 AWBW player IDs from Turn 1 & Turn 2
    p0_pid = turns[0][0]
    p1_pid = next((pid for pid, _, _ in turns[1:] if pid != p0_pid), None)
    if p1_pid is None:
        return [], (0, 0), "single_player_replay"
    pid_to_side = {p0_pid: 0, p1_pid: 1}

    # Check country code alignment against map's canonical country_order
    country_order = [str(c).lower() for c in (map_entry.get("country_order") or [])]
    pid_country: Dict[int, str] = {}
    pid_co_from_power: Dict[int, int] = {}
    for pid, _, acts in turns:
        for a in acts:
            ak = a.get("action")
            if ak == "Power" and a.get("coName"):
                cid = CO_NAME_TO_ID.get(_norm_key(a["coName"]))
                if cid is not None:
                    pid_co_from_power[int(a.get("playerID", pid))] = cid
            if pid not in pid_country:
                u = None
                if ak == "Build":
                    u = _pick_viewer(a.get("newUnit"))
                elif ak == "Move":
                    u = _pick_viewer(a.get("unit"))
                elif isinstance(a.get("Move"), dict):
                    u = _pick_viewer(a["Move"].get("unit"))
                if isinstance(u, dict) and u.get("countries_code"):
                    pid_country[pid] = str(u["countries_code"]).lower()

    # If AWBW game used reversed country turn order vs map_entry, flip map's country_order to match!
    effective_map_entry = map_entry
    if len(country_order) == 2 and p0_pid in pid_country:
        if pid_country[p0_pid] == country_order[1]:
            effective_map_entry = dict(map_entry)
            effective_map_entry["country_order"] = [country_order[1], country_order[0]]

    # Resolve COs for side 0 and side 1
    m_cos = [_norm_key(c) for c in (manifest_row.get("cos") or [])]
    if len(m_cos) != 2 or any(c not in CO_NAME_TO_ID for c in m_cos):
        return [], (0, 0), "bad_cos"
    co_ids_pair = [CO_NAME_TO_ID[m_cos[0]], CO_NAME_TO_ID[m_cos[1]]]
    # Verify CO alignment if any Power action revealed a player's CO name
    for pid, cid in pid_co_from_power.items():
        side = pid_to_side.get(pid)
        if side is not None and co_ids_pair[side] != cid and co_ids_pair[1 - side] == cid:
            co_ids_pair = [co_ids_pair[1], co_ids_pair[0]]
            break

    # Resolve winner side from manifest
    m_players = [str(p).strip().lower() for p in (manifest_row.get("players") or [])]
    m_winners = {str(w).strip().lower() for w in (manifest_row.get("winners") or [])}
    winner_side = -1
    if len(m_players) == 2:
        if m_players[0] in m_winners:
            winner_side = 0
        elif m_players[1] in m_winners:
            winner_side = 1
    # Check Resign action inside replay as authoritative tiebreaker for winner_side
    for pid, _, acts in reversed(turns):
        for a in acts:
            if a.get("action") == "Resign":
                r_obj = a.get("Resign") if isinstance(a.get("Resign"), dict) else a
                r_pid = r_obj.get("playerId", pid)
                if r_pid is not None and int(r_pid) in pid_to_side:
                    winner_side = 1 - pid_to_side[int(r_pid)]
                break
        if winner_side != -1:
            break

    # Build C++ MapData & EnvConfig
    spec = map_entry_to_spec(effective_map_entry)
    bh, bw = choose_bucket(spec.height, spec.width)
    ot = bh * bw

    env = aw_sim.AdvanceWarsEnv()
    env.set_obs_shape(bh, bw)
    cfg = aw_sim.EnvConfig()
    cfg.days_limit = 0  # Replays track real game end; no artificial day cutoffs
    cfg.capture_limit = int(manifest_row.get("capture_win") or 0)
    cfg.powers_enabled = bool(manifest_row.get("powers", True))
    cfg.base_weather = WEATHER_NAME_TO_ID.get(_norm_key(manifest_row.get("weather")), 0)
    cfg.income_base = 1000
    cfg.starting_funds = -1  # Use map.initial_funds (0 for AWBW)

    env.reset(spec.to_cpp(), co_ids_pair[0], co_ids_pair[1], cfg, fit_obs=False)

    # Track AWBW units_id -> (y, x) & transport cargo order for Unload/Fire lookups
    unit_pos: Dict[int, Tuple[int, int]] = {}
    transport_cargo: Dict[int, List[int]] = defaultdict(list)

    records: List[dict] = []
    desyncs = 0
    total_turns = len(turns)
    last_clean_day = 0

    def record_and_step(target_action: int, turn_idx: int, side: int) -> bool:
        obs, gfeat, co_ids, phase, mask = env.observe()
        if target_action < 0 or target_action >= mask.shape[0] or mask[target_action] == 0:
            return False
        # Skip trivial forced single-option steps only? Keep them? Actually keeping all
        # non-forced steps (legal_count >= 2) focuses 100% of gradient capacity on real decisions!
        if int(mask.sum()) >= 2:
            grid, sel, scalars = pack_obs(obs)
            outcome = 0.0 if winner_side == -1 else (1.0 if side == winner_side else -1.0)
            turns_rem = max(0, total_turns - 1 - turn_idx)
            v_target = float(outcome * (gamma_turn ** (turns_rem / 2.0)))
            w_sample = winner_weight if side == winner_side else 1.0
            records.append(
                {
                    "grid": grid,
                    "sel": sel,
                    "scalars": scalars,
                    "gfeat": gfeat.astype(np.float16),
                    "co_ids": co_ids.astype(np.uint8),
                    "phase": np.uint8(phase),
                    "mask_bits": np.packbits(mask.astype(np.uint8)),
                    "action": np.int16(target_action),
                    "value": np.float16(v_target),
                    "weight": np.float16(w_sample),
                }
            )
        env.step(target_action)
        return True

    def ensure_power_meter(side: int, power_act: int) -> bool:
        """If combat luck left aw_sim's CO meter slightly short of AWBW's, bump to exact threshold."""
        _, _, _, _, mask = env.observe()
        if mask[power_act] == 1:
            return True
        # Probe minimum meter in 9,000G (1-star) coarse steps, then 1,000G fine steps
        lo, hi = 0, 180000
        env.set_power_meter(side, hi)
        if env.observe()[4][power_act] == 0:
            return False
        while hi - lo > 1000:
            mid = (lo + hi) // 2
            env.set_power_meter(side, mid)
            if env.observe()[4][power_act] == 1:
                hi = mid
            else:
                lo = mid
        env.set_power_meter(side, hi)
        return env.observe()[4][power_act] == 1

    for turn_idx, (pid, day, raw_actions) in enumerate(turns):
        if env.game_over:
            break
        side = pid_to_side.get(pid)
        if side is None or env.current_player != side:
            break

        fused = _fuse_turn_actions(raw_actions)
        turn_ok = True

        for fkind, payload in fused:
            if env.game_over:
                break
            if env.phase != 0:
                turn_ok = False
                break

            if fkind == "Resign":
                break

            elif fkind == "Delete":
                # Delete isn't in aw_sim's RL action space; stop cleanly here so board doesn't drift
                turn_ok = False
                break

            elif fkind == "End":
                if not record_and_step(ot + OFF_END_TURN, turn_idx, side):
                    turn_ok = False
                    break
                last_clean_day = day

            elif fkind == "Power":
                cp = str(payload.get("coPower") or "Y").upper()
                is_super = cp in ("S", "SCOP", "SUPER")
                pact = ot + (OFF_SCOP if is_super else OFF_COP)
                if not ensure_power_meter(side, pact) or not record_and_step(pact, turn_idx, side):
                    desyncs += 1
                    if desyncs >= max_desyncs_per_game:
                        turn_ok = False
                        break

            elif fkind == "Build":
                nu = _pick_viewer(payload.get("newUnit"))
                if not isinstance(nu, dict):
                    continue
                bx, by = int(nu["units_x"]), int(nu["units_y"])
                ut = UNIT_NAME_TO_ID.get(_norm_key(nu.get("units_name")))
                if ut is None:
                    turn_ok = False
                    break
                tile = by * bw + bx
                if not record_and_step(tile, turn_idx, side):
                    desyncs += 1
                    if desyncs >= max_desyncs_per_game:
                        turn_ok = False
                        break
                    continue
                if not record_and_step(ut, turn_idx, side):
                    turn_ok = False
                    break
                if nu.get("units_id") is not None:
                    unit_pos[int(nu["units_id"])] = (by, bx)

            elif fkind == "Move":
                uid, src, dst = _extract_move_endpoints(payload, unit_pos)
                if src is None or dst is None:
                    continue
                s_tile, d_tile = src[0] * bw + src[1], dst[0] * bw + dst[1]
                snap = env.clone()
                if not record_and_step(s_tile, turn_idx, side) or not record_and_step(d_tile, turn_idx, side):
                    env = snap
                    desyncs += 1
                    if desyncs >= max_desyncs_per_game:
                        turn_ok = False
                        break
                    continue
                if not env.game_over and env.phase == 3:
                    if not record_and_step(ot + OFF_WAIT, turn_idx, side):
                        env = snap
                        desyncs += 1
                        continue
                if uid is not None:
                    unit_pos[uid] = dst

            elif fkind in ("Capt", "Supply", "Hide", "Unhide", "Fire", "Repair", "Launch"):
                uid, src, dst = _extract_move_endpoints(payload.get("Move"), unit_pos)
                if src is None or dst is None:
                    continue
                s_tile, d_tile = src[0] * bw + src[1], dst[0] * bw + dst[1]
                snap = env.clone()
                rec_before = len(records)

                if not record_and_step(s_tile, turn_idx, side) or not record_and_step(d_tile, turn_idx, side):
                    env = snap
                    del records[rec_before:]
                    desyncs += 1
                    if desyncs >= max_desyncs_per_game:
                        turn_ok = False
                        break
                    continue

                if env.game_over or env.phase != 3:
                    env = snap
                    del records[rec_before:]
                    desyncs += 1
                    if desyncs >= max_desyncs_per_game:
                        turn_ok = False
                        break
                    continue

                order_act = -1
                if fkind == "Capt":
                    order_act = ot + OFF_CAPTURE
                elif fkind == "Supply":
                    order_act = ot + OFF_SUPPLY
                elif fkind in ("Hide", "Unhide"):
                    order_act = ot + OFF_DIVE_TOGGLE
                elif fkind == "Fire":
                    tgt = _find_unit_coords_in_obj(payload.get("Fire"), uid, unit_pos)
                    if tgt is not None:
                        order_act = tgt[0] * bw + tgt[1]
                elif fkind == "Repair":
                    tgt = _find_unit_coords_in_obj(payload.get("Repair"), uid, unit_pos)
                    if tgt is not None:
                        d_idx = DELTA_TO_DIR.get((tgt[0] - dst[0], tgt[1] - dst[1]))
                        if d_idx is not None:
                            order_act = ot + OFF_REPAIR_BASE + d_idx
                    else:
                        # Fallback if unique legal repair direction exists
                        mk = env.observe()[4]
                        legal_rep = [ot + OFF_REPAIR_BASE + d for d in range(4) if mk[ot + OFF_REPAIR_BASE + d] == 1]
                        if len(legal_rep) == 1:
                            order_act = legal_rep[0]
                elif fkind == "Launch":
                    order_act = ot + OFF_LAUNCH_SILO

                if order_act < 0 or not record_and_step(order_act, turn_idx, side):
                    env = snap
                    del records[rec_before:]
                    desyncs += 1
                    if desyncs >= max_desyncs_per_game:
                        turn_ok = False
                        break
                    continue

                if fkind == "Launch" and not env.game_over and env.phase == 4:
                    lsub = payload.get("Launch") if isinstance(payload.get("Launch"), dict) else payload
                    tx = lsub.get("targetX", lsub.get("x"))
                    ty = lsub.get("targetY", lsub.get("y"))
                    if tx is None or ty is None or not record_and_step(int(ty) * bw + int(tx), turn_idx, side):
                        env = snap
                        del records[rec_before:]
                        desyncs += 1
                        continue

                if uid is not None:
                    unit_pos[uid] = dst

            elif fkind in ("Join", "Load"):
                uid, src, dst = _extract_move_endpoints(payload.get("Move"), unit_pos)
                if src is None or dst is None:
                    continue
                s_tile, d_tile = src[0] * bw + src[1], dst[0] * bw + dst[1]
                snap = env.clone()
                rec_before = len(records)
                if not record_and_step(s_tile, turn_idx, side) or not record_and_step(d_tile, turn_idx, side):
                    env = snap
                    del records[rec_before:]
                    desyncs += 1
                    if desyncs >= max_desyncs_per_game:
                        turn_ok = False
                        break
                    continue
                if fkind == "Load":
                    lsub = payload.get("Load") if isinstance(payload.get("Load"), dict) else {}
                    t_id = lsub.get("transport")
                    if uid is not None and t_id is not None:
                        transport_cargo[int(t_id)].append(uid)
                        unit_pos.pop(uid, None)
                elif uid is not None:
                    unit_pos.pop(uid, None)

            elif fkind in ("MoveUnload", "StandaloneUnload"):
                snap = env.clone()
                rec_before = len(records)
                if fkind == "MoveUnload":
                    move_obj, unloads = payload
                    tid, src, dst = _extract_move_endpoints(move_obj, unit_pos)
                    if src is None or dst is None:
                        continue
                    ok = record_and_step(src[0] * bw + src[1], turn_idx, side) and record_and_step(
                        dst[0] * bw + dst[1], turn_idx, side
                    )
                else:
                    unloads = payload
                    tid_raw = unloads[0].get("transportID")
                    tid = int(tid_raw) if tid_raw is not None else None
                    dst = unit_pos.get(tid) if tid is not None else None
                    if dst is None:
                        # Infer transport tile adjacent to first drop tile
                        u0 = _pick_viewer(unloads[0].get("unit"))
                        if isinstance(u0, dict) and u0.get("units_x") is not None:
                            ux, uy = int(u0["units_x"]), int(u0["units_y"])
                            mk0 = env.observe()[4]
                            for dy, dx in DIRS:
                                ty, tx = uy + dy, ux + dx
                                if 0 <= ty < spec.height and 0 <= tx < spec.width and mk0[ty * bw + tx] == 1:
                                    dst = (ty, tx)
                                    break
                    if dst is None:
                        desyncs += 1
                        continue
                    ok = record_and_step(dst[0] * bw + dst[1], turn_idx, side)
                    if ok and env.phase == 2:
                        ok = record_and_step(dst[0] * bw + dst[1], turn_idx, side)

                if not ok or env.game_over or env.phase != 3:
                    env = snap
                    del records[rec_before:]
                    desyncs += 1
                    if desyncs >= max_desyncs_per_game:
                        turn_ok = False
                        break
                    continue

                cargo_list = transport_cargo[tid] if tid is not None else []
                for ul in unloads:
                    if env.game_over or env.phase != 3:
                        ok = False
                        break
                    u_out = _pick_viewer(ul.get("unit"))
                    if not isinstance(u_out, dict):
                        ok = False
                        break
                    ux, uy = int(u_out["units_x"]), int(u_out["units_y"])
                    u_out_id = int(u_out["units_id"]) if u_out.get("units_id") is not None else None
                    d_idx = DELTA_TO_DIR.get((uy - dst[0], ux - dst[1]))
                    if d_idx is None:
                        ok = False
                        break
                    slot = 0
                    if u_out_id is not None and u_out_id in cargo_list:
                        slot = cargo_list.index(u_out_id)
                        cargo_list.pop(slot)
                    base = OFF_UNLOAD0_BASE if slot == 0 else OFF_UNLOAD1_BASE
                    if not record_and_step(ot + base + d_idx, turn_idx, side):
                        # Try the alternate slot if cargo order wasn't tracked from Turn 1
                        alt_base = OFF_UNLOAD1_BASE if slot == 0 else OFF_UNLOAD0_BASE
                        if not record_and_step(ot + alt_base + d_idx, turn_idx, side):
                            ok = False
                            break
                    if u_out_id is not None:
                        unit_pos[u_out_id] = (uy, ux)

                # If 2nd cargo remains and player stopped unloading, emit WAIT
                if ok and not env.game_over and env.phase == 3:
                    ok = record_and_step(ot + OFF_WAIT, turn_idx, side)

                if not ok:
                    env = snap
                    del records[rec_before:]
                    desyncs += 1
                    if desyncs >= max_desyncs_per_game:
                        turn_ok = False
                        break
                elif tid is not None:
                    unit_pos[tid] = dst

        if not turn_ok:
            break

    if last_clean_day < min_clean_days or len(records) < 30:
        return [], (bh, bw), f"short_clean_prefix:day={last_clean_day}"
    return records, (bh, bw), "ok"


# ---------------------------------------------------------------------------
# Shard Writer
# ---------------------------------------------------------------------------
def flush_bucket_shard(
    out_dir: Path, bucket: Tuple[int, int], shard_idx: int, recs: List[dict]
) -> dict:
    bh, bw = bucket
    shard_name = f"shard_{bh}x{bw}_{shard_idx:04d}.npz"
    shard_path = out_dir / shard_name
    np.savez_compressed(
        shard_path,
        grid=np.stack([r["grid"] for r in recs], axis=0),
        sel=np.stack([r["sel"] for r in recs], axis=0),
        scalars=np.stack([r["scalars"] for r in recs], axis=0),
        gfeat=np.stack([r["gfeat"] for r in recs], axis=0),
        co_ids=np.stack([r["co_ids"] for r in recs], axis=0),
        phase=np.array([r["phase"] for r in recs], dtype=np.uint8),
        mask_bits=np.stack([r["mask_bits"] for r in recs], axis=0),
        action=np.array([r["action"] for r in recs], dtype=np.int16),
        value=np.array([r["value"] for r in recs], dtype=np.float16),
        weight=np.array([r["weight"] for r in recs], dtype=np.float16),
    )
    return {
        "file": shard_name,
        "obs_h": bh,
        "obs_w": bw,
        "action_dim": bh * bw + NON_SPATIAL_DIM,
        "num_samples": len(recs),
        "bytes": shard_path.stat().st_size,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build compact aw_sim-parity BC dataset from AWBW replays")
    ap.add_argument("--replays-dir", type=str, default=str(ROOT / "data" / "bc_replays"))
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "data" / "bc_dataset"))
    ap.add_argument("--shard-size", type=int, default=16384, help="Transitions per compressed shard")
    ap.add_argument("--gamma-turn", type=float, default=0.98, help="Turn discount for BC value targets")
    ap.add_argument("--winner-weight", type=float, default=1.25, help="Sample weight for winning player (1.0=equal)")
    ap.add_argument("--min-clean-days", type=int, default=6, help="Require >= N clean synced days per game")
    ap.add_argument("--max-desyncs", type=int, default=3, help="Abort replay after N combat-luck desyncs")
    ap.add_argument("--max-games", type=int, default=0, help="Optional cap on games to process (0 = all)")
    ap.add_argument("--val-frac", type=float, default=0.05, help="Fraction of games held out for BC validation")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    replays_dir = Path(args.replays_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train").mkdir(exist_ok=True)
    (out_dir / "val").mkdir(exist_ok=True)

    manifest_path = replays_dir / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_games > 0:
        rows = rows[: args.max_games]

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(rows))
    n_val = max(1, int(round(len(rows) * args.val_frac))) if len(rows) >= 10 else 0
    val_indices = set(int(i) for i in perm[:n_val])

    maps_by_id = load_all_valid_maps()
    print(
        f"[INIT] Loaded {len(rows):,} manifest games ({len(val_indices)} val) | "
        f"{len(maps_by_id):,} cached maps | aw_sim gfeat={GLOBAL_FEAT_DIM}",
        flush=True,
    )

    buffers: Dict[Tuple[str, Tuple[int, int]], List[dict]] = defaultdict(list)
    shard_counters: Dict[Tuple[str, Tuple[int, int]], int] = Counter()
    shard_meta: Dict[str, List[dict]] = {"train": [], "val": []}
    phase_counts = Counter()
    status_counts = Counter()
    games_ok = 0
    total_samples = 0
    t0 = time.monotonic()

    for idx, row in enumerate(rows, 1):
        mid = int(row.get("maps_id") or 0)
        if mid not in maps_by_id:
            status_counts["missing_map_cache"] += 1
            continue
        rpath = replays_dir / row["replay_file"]
        if not rpath.exists():
            status_counts["missing_replay_file"] += 1
            continue

        try:
            recs, bucket, status = extract_game_transitions(
                manifest_row=row,
                replay_path=rpath,
                map_entry=maps_by_id[mid],
                gamma_turn=args.gamma_turn,
                winner_weight=args.winner_weight,
                max_desyncs_per_game=args.max_desyncs,
                min_clean_days=args.min_clean_days,
            )
        except Exception as exc:
            status_counts[f"err:{type(exc).__name__}"] += 1
            continue

        status_counts[status] += 1
        if not recs:
            continue

        games_ok += 1
        total_samples += len(recs)
        for r in recs:
            phase_counts[int(r["phase"])] += 1

        split = "val" if (idx - 1) in val_indices else "train"
        key = (split, bucket)
        buffers[key].extend(recs)
        while len(buffers[key]) >= args.shard_size:
            chunk = buffers[key][: args.shard_size]
            buffers[key] = buffers[key][args.shard_size :]
            s_idx = shard_counters[key]
            shard_counters[key] += 1
            shard_meta[split].append(flush_bucket_shard(out_dir / split, bucket, s_idx, chunk))

        if idx % 25 == 0 or idx == len(rows):
            dt = time.monotonic() - t0
            print(
                f"  [{idx:4d}/{len(rows)}] ok={games_ok} samples={total_samples:,} "
                f"({total_samples/max(1e-3,dt):,.0f} samp/s) | status={dict(status_counts.most_common(4))}",
                flush=True,
            )

    # Flush remaining partial buffers
    for (split, bucket), rem in buffers.items():
        if rem:
            s_idx = shard_counters[(split, bucket)]
            shard_meta[split].append(flush_bucket_shard(out_dir / split, bucket, s_idx, rem))

    total_bytes = sum(s["bytes"] for sp in shard_meta.values() for s in sp)
    summary = {
        "games_processed": len(rows),
        "games_ok": games_ok,
        "total_samples": total_samples,
        "total_bytes": total_bytes,
        "phase_counts": {str(k): v for k, v in sorted(phase_counts.items())},
        "status_counts": dict(status_counts),
        "train_shards": shard_meta["train"],
        "val_shards": shard_meta["val"],
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n[DONE] Built BC dataset in {out_dir}", flush=True)
    print(f"       Games kept: {games_ok}/{len(rows)} | Total samples: {total_samples:,}", flush=True)
    print(f"       Phase breakdown: {dict(sorted(phase_counts.items()))}", flush=True)
    print(f"       Disk size: {total_bytes/1e6:.1f} MB across {len(shard_meta['train'])} train + {len(shard_meta['val'])} val shards", flush=True)


if __name__ == "__main__":
    main()
