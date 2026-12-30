from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import numpy as np
import torch
import aw_sim
from aw_rl import (
    AdvanceWarsNet,
    GreedyBot,
    ModelConfig,
    ReplayRecorder,
    get_map,
    load_awbw_csv,
    render_ascii,
    save_html_replay,
)
from aw_rl.maps import BUILTIN_MAPS, load_awbw_json

DIR_NAMES = ["N", "S", "E", "W"]
WEATHER_MAP = {
    "clear": aw_sim.WEATHER_CLEAR,
    "rain": aw_sim.WEATHER_RAIN,
    "snow": aw_sim.WEATHER_SNOW,
}
REASON_NAMES = [
    "Ongoing", "Rout", "HQ Capture", "Lab Loss", "Capture Limit",
    "Days Limit (Properties)", "Days Limit (Draw)", "Resign", "Mutual Draw",
]


def resolve_co(spec: str) -> int:
    if spec.isdigit():
        cid = int(spec)
        if 0 <= cid < aw_sim.NUM_COS:
            return cid
    low = spec.strip().lower().replace(" ", "").replace("-", "")
    for i in range(aw_sim.NUM_COS):
        if aw_sim.co_name(i).lower().replace(" ", "") == low:
            return i
    names = ", ".join(f"{i}:{aw_sim.co_name(i)}" for i in range(aw_sim.NUM_COS))
    raise ValueError(f"Unknown CO '{spec}'. Available: {names}")


def load_bot_model(ckpt_path: Path, device: torch.device) -> AdvanceWarsNet:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    net = AdvanceWarsNet(ModelConfig.from_dict(ckpt["model_cfg"])).to(device)
    net.load_state_dict(ckpt["model_state"])
    net.eval()
    return net


def describe_action(env: aw_sim.AdvanceWarsEnv, phase: int, action: int, co_id: int, gfeat: np.ndarray) -> str:
    obs_w = env.obs_w
    ot = env.obs_tiles
    act_cop = ot + aw_sim.OFF_COP
    act_scop = ot + aw_sim.OFF_SCOP
    act_end_turn = ot + aw_sim.OFF_END_TURN

    if phase == 0:
        if action == act_cop:
            return "ACTIVATE CO POWER (COP)"
        if action == act_scop:
            return "ACTIVATE SUPER CO POWER (SCOP)"
        if action == act_end_turn:
            return "END TURN"
        y, x = divmod(action, obs_w)
        u = env.unit_at(y, x)
        if u["type"] >= 0:
            vhp = (u["hp"] + 9) // 10
            return f"Unit ({y},{x}) {aw_sim.unit_name(u['type'])} {vhp}HP"
        return f"Build at ({y},{x})"

    if phase == 1:
        power_state = 2 if gfeat[5] > 0.5 else (1 if gfeat[4] > 0.5 else 0)
        cost = aw_sim.unit_cost(action, co_id, power_state)
        return f"Build {aw_sim.unit_name(action)} ({cost}G)"

    if phase == 2:
        y, x = divmod(action, obs_w)
        u = env.unit_at(y, x)
        t = env.tile_at(y, x)
        tag = ""
        if u["type"] >= 0 and u["owner"] == env.current_player:
            tag = " [STAY / LOAD / JOIN]"
        elif t["terrain"] in (9, 10, 11, 12, 13, 14, 15) and t["owner"] != env.current_player:
            tag = " [CAPTURABLE]"
        return f"Move to ({y},{x}){tag}"

    if phase == 3:
        if action < ot:
            y, x = divmod(action, obs_w)
            u = env.unit_at(y, x)
            vhp = (u["hp"] + 9) // 10
            return f"ATTACK ({y},{x}) {aw_sim.unit_name(u['type'])} {vhp}HP"
        off = action - ot
        if aw_sim.OFF_UNLOAD0_BASE <= off < aw_sim.OFF_UNLOAD0_BASE + 4:
            return f"UNLOAD slot 0 {DIR_NAMES[off - aw_sim.OFF_UNLOAD0_BASE]}"
        if aw_sim.OFF_UNLOAD1_BASE <= off < aw_sim.OFF_UNLOAD1_BASE + 4:
            return f"UNLOAD slot 1 {DIR_NAMES[off - aw_sim.OFF_UNLOAD1_BASE]}"
        if aw_sim.OFF_REPAIR_BASE <= off < aw_sim.OFF_REPAIR_BASE + 4:
            return f"REPAIR {DIR_NAMES[off - aw_sim.OFF_REPAIR_BASE]}"
        mapping = {
            aw_sim.OFF_WAIT: "WAIT",
            aw_sim.OFF_CAPTURE: "CAPTURE",
            aw_sim.OFF_SUPPLY: "SUPPLY",
            aw_sim.OFF_DIVE_TOGGLE: "DIVE / SURFACE",
            aw_sim.OFF_LAUNCH_SILO: "LAUNCH SILO",
        }
        return mapping.get(off, f"Order {action}")

    y, x = divmod(action, obs_w)
    return f"SILO IMPACT ({y},{x})"


def prompt_human_action(
    env: aw_sim.AdvanceWarsEnv,
    phase: int,
    mask: np.ndarray,
    co_id: int,
    gfeat: np.ndarray,
) -> Tuple[str, int]:
    """Returns ('action', action_id), ('resign', 0), or ('draw', 0)."""
    obs_w = env.obs_w
    ot = env.obs_tiles
    legal = [int(a) for a in np.flatnonzero(mask)]
    legal_set = set(legal)
    phase_names = ["SELECT ACTOR / BUILD / POWER", "BUILD UNIT", "SELECT DESTINATION", "SELECT ORDER", "SILO TARGET"]
    print(f"\n--- Phase {phase}: {phase_names[phase]} (CO charge {gfeat[1]*100:.0f}% of SCOP) ---")

    if phase == 4:
        print("Enter silo target coordinates as 'y x' (or 'resign' / 'draw'):")
    else:
        for idx, a in enumerate(legal):
            print(f"  [{idx:2d}] {describe_action(env, phase, a, co_id, gfeat)}")

    while True:
        raw = input("Your choice (index, 'y x', 'end', 'cap', 'wait', 'cop', 'scop', 'resign', 'draw'): ").strip().lower()
        if not raw:
            continue
        if raw == "resign":
            return "resign", 0
        if raw == "draw":
            return "draw", 0

        if phase == 0:
            if raw in ("end", "e") and (ot + aw_sim.OFF_END_TURN) in legal_set:
                return "action", int(ot + aw_sim.OFF_END_TURN)
            if raw == "cop" and (ot + aw_sim.OFF_COP) in legal_set:
                return "action", int(ot + aw_sim.OFF_COP)
            if raw == "scop" and (ot + aw_sim.OFF_SCOP) in legal_set:
                return "action", int(ot + aw_sim.OFF_SCOP)
        elif phase == 3:
            if raw in ("wait", "w") and (ot + aw_sim.OFF_WAIT) in legal_set:
                return "action", int(ot + aw_sim.OFF_WAIT)
            if raw in ("cap", "capture", "c") and (ot + aw_sim.OFF_CAPTURE) in legal_set:
                return "action", int(ot + aw_sim.OFF_CAPTURE)
            if raw == "supply" and (ot + aw_sim.OFF_SUPPLY) in legal_set:
                return "action", int(ot + aw_sim.OFF_SUPPLY)
            if raw == "silo" and (ot + aw_sim.OFF_LAUNCH_SILO) in legal_set:
                return "action", int(ot + aw_sim.OFF_LAUNCH_SILO)

        parts = raw.replace(",", " ").split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            y, x = int(parts[0]), int(parts[1])
            tid = y * obs_w + x
            if tid in legal_set:
                return "action", tid
            print(f"  Tile ({y},{x}) is not a legal choice in this phase.")
            continue

        if phase != 4 and raw.isdigit():
            idx = int(raw)
            if 0 <= idx < len(legal):
                return "action", legal[idx]

        print("  Invalid input. Enter a listed [index], 'y x', or keyword.")


def bot_choose_action(
    bot_net: Optional[AdvanceWarsNet],
    greedy: Optional[GreedyBot],
    obs: np.ndarray,
    gfeat: np.ndarray,
    co_ids: np.ndarray,
    phase: int,
    mask: np.ndarray,
    device: torch.device,
    stochastic: bool = False,
) -> Tuple[int, Optional[float]]:
    if bot_net is None:
        assert greedy is not None
        return greedy.act(obs, gfeat, co_ids, phase, mask), None
    with torch.no_grad():
        t_obs = torch.from_numpy(obs).unsqueeze(0).to(device)
        t_gf = torch.from_numpy(gfeat).unsqueeze(0).to(device)
        t_co = torch.from_numpy(co_ids).unsqueeze(0).long().to(device)
        t_ph = torch.tensor([phase], dtype=torch.long, device=device)
        t_mk = torch.from_numpy(mask).unsqueeze(0).to(device)
        act_t, _, _, val_t = bot_net.get_action_and_value(
            t_obs, t_gf, t_co, t_ph, t_mk, deterministic=not stochastic
        )
        return int(act_t.item()), float(val_t.item())


def _load_live_awbw_map(maps_id: int):
    """Fetches a live AWBW map by ID on demand for challenger matches."""
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import fetch_awbw_maps as fam

    tt = fam.fetch_terrain_table(delay=0.2)
    entry, status = fam.fetch_and_validate_map(
        maps_id=maps_id,
        max_width=aw_sim.MAX_MAP_W,
        max_height=aw_sim.MAX_MAP_H,
        require_standard=False,
        require_live_play=False,
        terrain_table=tt,
        delay=0.2,
    )
    if entry is None:
        raise RuntimeError(f"Could not load AWBW map #{maps_id}: {status}")
    return load_awbw_json(entry, extra_prop_table=tt)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Play Advance Wars against your trained NN or GreedyBot")
    p.add_argument("--checkpoint", type=str, default="", help="Path to trained .pt checkpoint (omit to play GreedyBot)")
    p.add_argument(
        "--map",
        type=str,
        default="micro_8x8",
        help=f"Map name ({', '.join(BUILTIN_MAPS.keys())}, or loaded AWBW map), or path to .csv / .json file",
    )
    p.add_argument("--awbw-id", type=int, default=0, help="Fetch & play any AWBW map ID directly from awbw.amarriner.com")
    p.add_argument("--my-co", type=str, default="Andy", help="Your CO name or ID (0..27)")
    p.add_argument("--bot-co", type=str, default="Andy", help="Bot CO name or ID (0..27)")
    p.add_argument("--side", type=int, choices=[0, 1], default=0, help="Play as P0 (first) or P1 (second)")
    # Dynamic challenger match settings
    p.add_argument("--days-limit", type=int, default=40, help="Days limit (0 = unlimited)")
    p.add_argument("--capture-limit", type=int, default=0, help="Capture limit (0 = disabled)")
    p.add_argument("--starting-funds", type=int, default=-1, help="Override starting funds (-1 = map default)")
    p.add_argument("--income-base", type=int, default=1000, help="Funds per property (default: 1000)")
    p.add_argument("--units-limit", type=int, default=0, help="Per-player unit cap (0 = unlimited)")
    p.add_argument("--no-powers", action="store_true", help="Disable CO Powers / Super CO Powers")
    p.add_argument("--weather", choices=["clear", "rain", "snow"], default="clear", help="Base match weather")
    p.add_argument("--stochastic", action="store_true", help="Sample from NN policy instead of argmax")
    p.add_argument("--replay-out", type=str, default="", help="Output HTML replay path (auto-named if empty)")
    p.add_argument("--bot-vs-bot", action="store_true", help="Run automated Bot vs GreedyBot demo (no stdin)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.awbw_id > 0:
        spec = _load_live_awbw_map(args.awbw_id)
    else:
        map_path = Path(args.map)
        if map_path.exists() and map_path.is_file():
            if map_path.suffix.lower() == ".json":
                payload = json.loads(map_path.read_text(encoding="utf-8"))
                entry = payload["maps"][0] if isinstance(payload, dict) and "maps" in payload else payload
                spec = load_awbw_json(entry)
            else:
                spec = load_awbw_csv(map_path.read_text(encoding="utf-8"), name=map_path.stem)
        else:
            spec = get_map(args.map)

    my_co = resolve_co(args.my_co)
    bot_co = resolve_co(args.bot_co)
    co0, co1 = (my_co, bot_co) if args.side == 0 else (bot_co, my_co)

    bot_net: Optional[AdvanceWarsNet] = None
    greedy_opp: Optional[GreedyBot] = None
    if args.checkpoint:
        bot_net = load_bot_model(Path(args.checkpoint), device)
        opp_label = f"NN ({Path(args.checkpoint).name})"
    else:
        greedy_opp = GreedyBot(seed=42)
        opp_label = "GreedyBot"

    human_sim_bot = GreedyBot(seed=99) if args.bot_vs_bot else None

    env = aw_sim.AdvanceWarsEnv()
    cfg = aw_sim.EnvConfig()
    cfg.days_limit = args.days_limit
    cfg.capture_limit = args.capture_limit if args.capture_limit > 0 else spec.capture_limit
    cfg.income_base = args.income_base
    cfg.starting_funds = args.starting_funds
    cfg.units_limit = args.units_limit
    cfg.powers_enabled = not args.no_powers
    cfg.base_weather = WEATHER_MAP[args.weather]
    # Native-size canvas with zero padding!
    env.reset(spec.to_cpp(), co0, co1, cfg, fit_obs=True)

    rec = ReplayRecorder(spec.height, spec.width, co0, co1)
    rec.record(env, "Match Start")

    start_f = cfg.starting_funds if cfg.starting_funds >= 0 else spec.initial_funds
    print(
        f"\n=== Advance Wars Match ===\n"
        f"Map: {spec.name} ({spec.height}x{spec.width}) | Days: {cfg.days_limit} | CapLimit: {cfg.capture_limit} | "
        f"Funds: {start_f}+{cfg.income_base}/prop | UnitsCap: {cfg.units_limit} | "
        f"Powers: {'ON' if cfg.powers_enabled else 'OFF'} | Weather: {args.weather.upper()}\n"
        f"P0: {aw_sim.co_name(co0)} ({'You' if args.side == 0 else opp_label}) vs "
        f"P1: {aw_sim.co_name(co1)} ({'You' if args.side == 1 else opp_label})\n"
    )

    last_rendered_phase0 = False
    bot_turn_log: List[str] = []
    last_bot_val: Optional[float] = None
    steps = 0
    act_end_turn = env.obs_tiles + aw_sim.OFF_END_TURN

    while not env.game_over and steps < 10000:
        obs, gfeat, co_ids, phase, mask = env.observe()
        cur = env.current_player
        cur_co = co0 if cur == 0 else co1

        if cur == args.side:
            if bot_turn_log:
                val_txt = f" | Bot eval V={last_bot_val:+.2f}" if last_bot_val is not None else ""
                print(f"\n[Bot Turn Summary{val_txt}]: " + " ; ".join(bot_turn_log[:12]) + (" ..." if len(bot_turn_log) > 12 else ""))
                bot_turn_log.clear()

            if args.bot_vs_bot:
                assert human_sim_bot is not None
                action = human_sim_bot.act(obs, gfeat, co_ids, phase, mask)
                cmd = "action"
            else:
                if phase == 0 or not last_rendered_phase0:
                    print("\n" + render_ascii(env, spec.height, spec.width, co0, co1))
                    last_rendered_phase0 = True
                cmd, action = prompt_human_action(env, phase, mask, cur_co, gfeat)

            if cmd == "resign":
                env.resign(cur)
                rec.record(env, f"P{cur} resigned")
                break
            if cmd == "draw":
                env.set_draw(cur, True)
                if last_bot_val is not None and last_bot_val < -0.15:
                    env.set_draw(1 - cur, True)
                    print("Bot accepted your draw offer!")
                    rec.record(env, "Mutual Draw accepted")
                    break
                print("Bot declined your draw offer (playing on).")
                continue
        else:
            last_rendered_phase0 = False
            action, val = bot_choose_action(
                bot_net, greedy_opp, obs, gfeat, co_ids, phase, mask, device, stochastic=args.stochastic
            )
            if val is not None:
                last_bot_val = val
            if phase in (0, 1, 3) and action != act_end_turn:
                bot_turn_log.append(describe_action(env, phase, action, cur_co, gfeat))

        prev_p, prev_d = cur, env.day
        env.step(action)
        steps += 1
        if env.game_over or env.current_player != prev_p or env.day != prev_d:
            rec.record(env, f"End of P{prev_p} Day {prev_d}")

    print("\n" + render_ascii(env, spec.height, spec.width, co0, co1))
    winner_str = "DRAW" if env.winner == aw_sim.OWNER_NEUTRAL else (
        "YOU WIN!" if env.winner == args.side else f"{opp_label} WINS!"
    )
    print(f"\n=== {winner_str} ({REASON_NAMES[env.reason]}, Day {env.day}, {steps} micro-steps) ===")

    out_path = Path(args.replay_out) if args.replay_out else Path("replays") / f"match_{spec.name}_{int(time.time())}.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_html_replay(rec.frames, out_path)
    print(f"Replay saved to: {out_path}")


if __name__ == "__main__":
    main()
