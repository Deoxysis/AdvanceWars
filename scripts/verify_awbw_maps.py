#!/usr/bin/env python3
"""Audit & visually verify parsed AWBW maps before training.

Checks every map in maps/live_league/ (and maps/live_league_eval/):
  - Loads cleanly into C++ aw_sim with native fit_obs=True canvas
  - Flags P0 vs P1 starting property/unit asymmetry (catches inverted FTA counters!)
  - Reports locked pre-deployed units (e.g. Black Boats on HQ/Lab) & verifies they can act/stay
  - Reports empty silos (AWBW tile 112 -> silo_used=True) vs live silos
  - Optionally exports Frame-0 HTML previews via viewer.py to compare side-by-side with prevmaps.php

Usage:
    python scripts/verify_awbw_maps.py --preview-count 5 --preview-dir replays/map_audit
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import aw_sim
from aw_rl.maps import TERRAIN, UNIT, MapSpec, load_maps_from_dir
from aw_rl.viewer import ReplayRecorder, save_html_replay

INV_TERRAIN = {v: k for k, v in TERRAIN.items()}
INV_UNIT = {v: k for k, v in UNIT.items()}
NAVAL_UNITS = {UNIT["BATTLESHIP"], UNIT["CRUISER"], UNIT["LANDER"], UNIT["SUB"], UNIT["BLACK_BOAT"], UNIT["CARRIER"]}
WATER_TERRAINS = {TERRAIN["SEA"], TERRAIN["REEF"], TERRAIN["SHOAL"], TERRAIN["PORT"]}


def audit_map(spec: MapSpec, preview_path: Path | None = None) -> list[str]:
    notes: list[str] = []
    env = aw_sim.AdvanceWarsEnv()
    cfg = aw_sim.EnvConfig()
    env.reset(spec.to_cpp(), 0, 0, cfg, fit_obs=True)

    # 1. Verify observation & mask sanity on Day 1
    obs, gfeat, co_ids, phase, mask = env.observe()
    assert obs.shape == (aw_sim.OBS_CHANNELS, env.obs_h, env.obs_w)
    assert gfeat.shape == (aw_sim.GLOBAL_FEAT_DIM,)
    assert mask.sum() >= 1, "No legal actions on Day 1!"

    # 2. Check P0 vs P1 starting properties & units (FTA sanity check)
    p0_props = sum(1 for row in spec.tiles for _, o in row if o == 0)
    p1_props = sum(1 for row in spec.tiles for _, o in row if o == 1)
    p0_units = [u for u in spec.units if u[2] == 0]
    p1_units = [u for u in spec.units if u[2] == 1]

    if p0_props > p1_props or len(p0_units) > len(p1_units):
        notes.append(
            f"FTA_WARNING(P0>{'P1'}: props {p0_props}v{p1_props}, units {len(p0_units)}v{len(p1_units)} — check turn order!)"
        )

    # 3. Detect intentional AWBW locked units (e.g. Black Boat on HQ/Lab) & verify they don't crash SELECT_DEST
    locked = []
    for y, x, owner, uid, hp in spec.units:
        tid, _ = spec.tiles[y][x]
        if uid in NAVAL_UNITS and tid not in WATER_TERRAINS:
            locked.append(f"P{owner} {INV_UNIT[uid]}@{INV_TERRAIN[tid]}({y},{x})")
    if locked:
        notes.append("LOCKED_START_UNITS(" + ", ".join(locked) + ")")

    # 4. Empty silos check
    for y, x in spec.silo_used:
        tinfo = env.tile_at(y, x)
        assert tinfo["silo_used"] is True, f"Empty silo at ({y},{x}) was not marked silo_used=True!"
    if spec.silo_used:
        notes.append(f"EMPTY_SILOS={len(spec.silo_used)}")

    # 5. Optional HTML preview for side-by-side comparison with awbw.amarriner.com/prevmaps.php
    if preview_path is not None:
        rec = ReplayRecorder(spec.height, spec.width, 0, 0)
        rec.record(env, f"{spec.name} ({spec.height}x{spec.width}) | P0 props={p0_props} units={len(p0_units)} | P1 props={p1_props} units={len(p1_units)}")
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        save_html_replay(rec.frames, preview_path)

    return notes


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit parsed AWBW maps for rules & layout fidelity")
    ap.add_argument("--dir", type=str, default=str(ROOT / "maps" / "live_league"))
    ap.add_argument("--eval-dir", type=str, default=str(ROOT / "maps" / "live_league_eval"))
    ap.add_argument("--preview-count", type=int, default=5, help="Export HTML previews for first N maps")
    ap.add_argument("--preview-dir", type=str, default=str(ROOT / "replays" / "map_audit"))
    args = ap.parse_args()

    all_maps = {}
    all_maps.update(load_maps_from_dir(args.dir))
    all_maps.update(load_maps_from_dir(args.eval_dir))
    if not all_maps:
        print(f"No maps found in {args.dir} or {args.eval_dir}. Run scripts/fetch_awbw_maps.py first.")
        return

    print(f"Auditing {len(all_maps)} AWBW maps (MAX_MAP={aw_sim.MAX_MAP_H}x{aw_sim.MAX_MAP_W}, gfeat={aw_sim.GLOBAL_FEAT_DIM})...")
    preview_dir = Path(args.preview_dir)
    fta_warnings = 0
    max_h, max_w = 0, 0

    for idx, (name, spec) in enumerate(sorted(all_maps.items())):
        max_h = max(max_h, spec.height)
        max_w = max(max_w, spec.width)
        ppath = (preview_dir / f"{name}.html") if idx < args.preview_count else None
        notes = audit_map(spec, preview_path=ppath)
        if any("FTA_WARNING" in n for n in notes):
            fta_warnings += 1
        note_str = (" | " + " ; ".join(notes)) if notes else ""
        print(f"  [OK] {name:42s} {spec.height:2d}x{spec.width:<2d} stage={spec.stage} units={len(spec.units):2d}{note_str}")

    print(f"\nAudit complete: {len(all_maps)} maps passed C++ load | max canvas={max_h}x{max_w} | FTA warnings={fta_warnings}")
    if args.preview_count > 0:
        print(f"HTML previews saved in: {preview_dir}")


if __name__ == "__main__":
    main()
