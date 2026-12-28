from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

import numpy as np
import aw_sim
from aw_rl import (
    GreedyBot,
    ReplayRecorder,
    get_curriculum_maps,
    get_map,
    load_awbw_csv,
    render_ascii,
    rotate_map_180,
    save_html_replay,
)


def verify_maps() -> None:
    maps = get_curriculum_maps(max_stage=3, include_rot180=False)
    assert len(maps) == 7
    for m in maps:
        # Check exact 180-degree symmetry (terrain + swapped owners)
        for y in range(m.height):
            for x in range(m.width):
                t1, o1 = m.tiles[y][x]
                t2, o2 = m.tiles[m.height - 1 - y][m.width - 1 - x]
                assert t1 == t2, f"{m.name} terrain asymmetric at ({y},{x})"
                expected_o2 = 1 if o1 == 0 else (0 if o1 == 1 else aw_sim.OWNER_NEUTRAL)
                assert o2 == expected_o2, f"{m.name} owner asymmetric at ({y},{x})"
        # Check rotated variant converts cleanly
        rot = rotate_map_180(m, swap_owners=False)
        env = aw_sim.AdvanceWarsEnv()
        env.reset(rot.to_cpp(), 0, 1)
        assert not env.game_over

    # Check AWBW CSV importer (OS HQ=42, BM HQ=47, OS Base=39, BM Base=44, neutral city=34)
    sample_csv = "42,39,1,34\n1,3,2,1\n1,2,3,1\n34,1,44,47"
    csv_map = load_awbw_csv(sample_csv, name="csv_test")
    assert csv_map.height == 4 and csv_map.width == 4
    assert csv_map.tiles[0][0] == (9, 0) and csv_map.tiles[3][3] == (9, 1)
    print(f"[PASS] Maps: {len(maps)} built-in 180-deg symmetric maps + AWBW CSV loader verified.")


def play_match(map_name: str, co0: int, co1: int, p0_greedy: bool, p1_greedy: bool, seed: int, record: bool = False):
    spec = get_map(map_name)
    env = aw_sim.AdvanceWarsEnv()
    cfg = aw_sim.EnvConfig()
    cfg.days_limit = 25
    env.reset(spec.to_cpp(), co0, co1, cfg)

    g0 = GreedyBot(seed=seed)
    g1 = GreedyBot(seed=seed + 1000)
    rng = np.random.default_rng(seed + 5000)
    rec = ReplayRecorder(spec.height, spec.width, co0, co1) if record else None
    if rec:
        rec.record(env, "Start")

    steps = 0
    while not env.game_over and steps < 3000:
        obs, gfeat, co_ids, phase, mask = env.observe()
        cur = env.current_player
        use_greedy = p0_greedy if cur == 0 else p1_greedy
        if use_greedy:
            action = (g0 if cur == 0 else g1).act(obs, gfeat, co_ids, phase, mask)
        else:
            legal = np.flatnonzero(mask)
            action = int(rng.choice(legal))

        prev_day = env.day
        prev_p = cur
        env.step(action)
        steps += 1

        if rec and (env.game_over or env.current_player != prev_p or env.day != prev_day):
            rec.record(env, f"End of P{prev_p} Day {prev_day}")

    return env, steps, rec


def verify_greedy_vs_random() -> None:
    wins = 0
    games = 20
    test_maps = ["micro_8x8", "twin_roads_10x10", "spann_lite_12x12", "lab_rush_12x12"]
    for i in range(games):
        mname = test_maps[i % len(test_maps)]
        greedy_is_p0 = (i % 2 == 0)
        co0, co1 = (i * 3) % aw_sim.NUM_COS, (i * 3) % aw_sim.NUM_COS
        env, _, _ = play_match(mname, co0, co1, greedy_is_p0, not greedy_is_p0, seed=100 + i)
        if env.winner == (0 if greedy_is_p0 else 1):
            wins += 1
    win_rate = wins / games
    print(f"[PASS] GreedyBot vs RandomBot: {wins}/{games} wins ({win_rate * 100:.1f}%).")
    assert win_rate >= 0.85, f"Expected GreedyBot win rate >= 85%, got {win_rate:.2f}"


def verify_viewer_and_replay() -> None:
    env, steps, rec = play_match("micro_8x8", 0, 1, True, True, seed=7, record=True)
    assert rec is not None and len(rec.frames) >= 2
    out = save_html_replay(rec.frames, ROOT / "replay_test.html")
    assert out.exists() and out.stat().st_size > 1000
    print(render_ascii(env, 8, 8, 0, 1))
    print(f"[PASS] Viewer & HTML replay saved to {out} ({len(rec.frames)} turn frames, {steps} micro-steps).")


if __name__ == "__main__":
    verify_maps()
    verify_greedy_vs_random()
    verify_viewer_and_replay()
    print("[PASS] Milestone 3 verified.")