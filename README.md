# AdvanceWars RL — Headless C++20 Simulator & Size-Agnostic Masked PPO Agent

A competitive 1v1 **Advance Wars by Web (AWBW)** reinforcement learning agent built on a custom headless C++20/OpenMP simulator (`aw_sim` via `pybind11`) and a resolution- & rules-agnostic PyTorch Actor-Critic (`AdvanceWarsNet`) trained with **Multi-GPU DDP Masked PPO + Prioritized Fictitious Self-Play (PFSP)**.

Designed to train across dynamic board sizes (from `8×8` micro drills up to `36×36` AWBW Live League Standard maps) and dynamic match rulesets so human challengers can play the bot on arbitrary AWBW maps and custom match settings.

---

## 1. Locked Ruleset & Tensor Contract (LLM / Contributor Reference)

> **Important for LLMs & Contributors:** Older commits/tests used fixed `20×20` (`MAX_TILES=400`, `ACTION_DIM=417`, `GLOBAL_FEAT_DIM=48`). The current architecture is **dynamically sized at runtime** with a `36×36` C++ storage ceiling and `GLOBAL_FEAT_DIM=58`. Never hardcode `20`, `400`, `417`, or `48`.

### Game Rules & Scope
- **Format:** 1v1 deterministic full-information MDP (no Fog of War, no Tag Breaks, averaged combat luck `E[L - L_B]`).
- **Units (`NUM_UNITS = 22`):** Full AW2/DS standard roster *excluding* Stealth, Oozium, Piperunner, and Black Bomb.
- **COs (`NUM_COS = 28`):** All 28 AW1/AW2/DS COs with AWBW balancing (Sturm 80/120 & 6/10 stars; Sonja hidden HP disabled; CO tier metadata for tier-matched sampling).
- **Terrains (`NUM_TERRAINS = 18`):** Plain, Wood, Mountain, Road, River, Bridge, Sea, Reef, Shoal, HQ, City, Base, Airport, Port, Comm Tower, Lab, Silo, Pipe.
- **Victory Conditions:** Rout, HQ Capture, Lab-as-HQ fallback (`map_has_hq == false`), Capture Limit (HQ/City/Base/Airport/Port only; excludes Comm Tower & Lab), Days Limit (total properties tiebreaker / draw), plus API-only `resign()` and mutual `set_draw()` (exposed in `scripts/play.py`, excluded from RL action space).
- **AWBW Mechanics Fidelity:**
  - **Starting Funds & Economy:** Imported AWBW maps default to `initial_funds = 0` with `income_base = 1000` granted at turn start; Day 1 Player 2 skips fuel/repair upkeep before acting.
  - **Canonical Country Turn Order:** Armies are mapped by AWBW's canonical faction order (`os -> bm -> ge -> yc -> bh -> ...`) rather than top-left tile scan order, preserving P2 FTA counters.
  - **Locked Start Units (e.g., Black Boat on HQ/Lab):** Permitted during map loading and guaranteed to have stay-in-place legality in `SELECT_DEST` so HQ Black Boat boosting (`LOAD` → `UNLOAD`) and adjacent repairs work cleanly.
  - **Black Boat Repair:** Heals 1 HP (`+10` internal HP) for 10% of the target's day-to-day cost (`PowerState::NONE`) when `visual_hp < 10`; refills fuel & ammo to max for free even at 10 visual HP.
  - **Join-Capping:** Joining two same-type damaged units (`visual_hp(target) < 10`, even if target already acted) preserves `capture_progress[dst]`, adds visual HPs (`min(100, sum_vhp * 10)`), and refunds excess HP at day-to-day cost.
  - **Nested Cargo Prevention:** Loaded transports (`cargo_count > 0`) cannot load into another transport.
  - **Empty Silos & Pipe Seams:** AWBW tile `112` loads with `silo_used = 1`; Broken Pipe Seams (`115–116`) map to `PLAIN`; Live Pipe Seams (`113–114`) and Teleporters (`195`) are rejected by the map fetcher/loader.
  - **Dynamic Match Rules (`EnvConfig`):** Supports `days_limit`, `capture_limit`, `income_base`, `starting_funds` override, `units_limit` (enforced on both factory builds and Sensei spawns), `powers_enabled`, and `base_weather` (Clear/Rain/Snow).

### Dynamic Observation & Action Contract
At runtime, `AdvanceWarsEnv` and `VecEnv` expose a configurable canvas `(obs_h, obs_w)` (≤ `MAX_MAP_H=36`, `MAX_MAP_W=36`), with `T = obs_h * obs_w` (`T >= 22`) and `action_dim = T + 17`:

- `obs`: `(N, 62, obs_h, obs_w)` `float32` ego-centric spatial planes (`ch 0` = `in_bounds`, `ch 1..18` = terrain one-hot, `ch 19..21` = property owner neutral/me/opp, `ch 22` = capture progress `/20`, `ch 23` = live silo, `ch 24..45` = unit one-hot, `ch 46..47` = unit owner me/opp, `ch 48..53` = HP/ammo/fuel/ready/submerged/cargo, `ch 54..55` = `selected_actor` / `selected_dest`, `ch 56..58` = weather one-hot, `ch 59..61` = day / income me / income opp).
- `gfeat`: `(N, 58)` `float32` = `[24 me CO features, 24 opp CO features, 10 dynamic match-rule features]`:
  - `gfeat[48..57]`: `has_cap_limit`, `my_cap_props / cap_limit`, `opp_cap_props / cap_limit`, `has_days_limit`, `days_remaining / days_limit`, `clamp(prop_diff / 10, -1, 1)`, `income_base / 1000`, `has_units_limit`, `my_units / units_limit`, `powers_enabled`.
- `co_ids`: `(N, 2)` `int32` `[me_co, opp_co]` in `0..27`.
- `phase`: `(N,)` `int32` in `0..4`.
- `mask`: `(N, T + 17)` `uint8` strict legal action mask.

**Micro-Step Phases (Canvas-Relative Offsets `aw_sim.OFF_*`):**
- **Phase 0 (`SELECT_ACTOR`):** `0..T-1` unit/facility tile (`y * obs_w + x`), `T + OFF_COP (0)`, `T + OFF_SCOP (1)`, `T + OFF_END_TURN (2)`.
- **Phase 1 (`BUILD_UNIT`):** `0..21` `UnitType` (scored by dedicated `build_head`).
- **Phase 2 (`SELECT_DEST`):** `0..T-1` reachable stop tile (auto-resolves `LOAD`, `JOIN`, or lone `WAIT`).
- **Phase 3 (`SELECT_ORDER`):** `0..T-1` attack target tile; `T + 0..3` `UNLOAD0` (N/S/E/W); `T + 4..7` `UNLOAD1`; `T + 8..11` `REPAIR`; `T + 12` `WAIT`; `T + 13` `CAPTURE`; `T + 14` `SUPPLY`; `T + 15` `DIVE_TOGGLE`; `T + 16` `LAUNCH_SILO`.
- **Phase 4 (`SILO_TARGET`):** `0..T-1` silo impact center.

---

## 2. Model & Training Architecture

- **Network (`python/aw_rl/model.py` — `AdvanceWarsNet`):**
  - Zero size-dependent parameters; identical checkpoints transfer seamlessly across any `(H, W)` board size.
  - Appends 2 dynamic per-map normalized `(y, x) ∈ [-1, 1]` coordinate planes over each map's true unpadded extent (`use_coord_planes=True`).
  - Conditioning MLP encodes `gfeat (58)` + CO embeddings (`2 × 16`) + phase embedding (`16`) → `cond (128)` modulating 6 `FiLMResBlock`s (zero-initialized FiLM projections).
  - Two resolution-agnostic `SpatialSelfAttention` layers (mid + end) using **2D Rotary Position Embeddings (2D RoPE, `rope_theta=100.0`)** and `in_bounds` key masking via fused `F.scaled_dot_product_attention`.
  - Masked mean + masked max pooling feeds value, non-spatial (`17`), and build (`22`) heads; 4-channel `1×1` Conv scores spatial phases (`0, 2, 3, 4`).
  - FP16 AMP forward with strict float32 masked softmax/multinomial sampling.
- **Trainer (`python/aw_rl/train.py`):**
  - Multi-GPU **DDP** (`torchrun`, NCCL) with synchronized minibatch counts, global advantage normalization, global explained variance, synced `target_kl` early stopping, and rank-0-only checkpoint/league/replay writes.
  - Auto-sizes `VecEnv` and float16 CPU `RolloutBuffer` to the tightest `(obs_h, obs_w)` covering the active stage's map pool (`10×10` Stage 1, `16×16` Stage 2, max loaded map in Stage 3); runs evaluations at native map size (`fit_obs=True`).
  - Zero-sum potential-based shaping (income + army value + capture progress) annealed via `shaping_alpha_start → shaping_alpha_end`.
  - **Match-Rule Domain Randomization (Stage 2/3):** ~70% standard competitive rules, ~30% randomized challenger variants (capture limits, days limits, income/starting funds, unit caps, no-powers, rain/snow).
  - **PFSP League (`python/aw_rl/league.py`):** Rolling 30-checkpoint pool prioritizing opponents where learner win rate `< 65%`, plus 80% same-tier CO matching in `all_28` mode.

---

## 3. Repository Map

| Path | Description |
| :--- | :--- |
| `cpp/include/aw/constants.hpp` | 22 units, 18 terrains, 28 COs, `MAX_MAP_H/W = 36`, victory reasons, cargo rules. |
| `cpp/include/aw/damage_table.hpp` | 22×22 Primary & Secondary AWBW base damage matrices. |
| `cpp/include/aw/co_specs.hpp` | 28 CO stats, star scaling, avg luck, damage formula, 24-dim CO features. |
| `cpp/include/aw/state.hpp` | Flat `GameState`, `MapData` (incl. `initial_silo_used`), `EnvConfig`, `GLOBAL_FEAT_DIM = 58`, canvas-relative `OFF_*` constants. |
| `cpp/include/aw/movement.hpp` | Overflow-proof circular-queue Dijkstra reachability, enemy blocking, Load (no nesting) / Join-Cap legality. |
| `cpp/include/aw/powers.hpp` | All 28 CO COP/SCOP triggers with `powers_enabled` & Sensei `units_limit` enforcement. |
| `cpp/include/aw/env.hpp` | `AdvanceWarsEnv` + OpenMP `VecEnv` with dynamic `(obs_h, obs_w)` canvas, 58-dim `gfeat`, Black Boat repair & Join-Cap rules. |
| `cpp/src/bindings.cpp` | `pybind11` bindings exposing `aw_sim`. |
| `python/aw_rl/maps.py` | 7 built-in symmetric maps (Stages 1–3), `rot180`, AWBW CSV/JSON decoder (all 20+ armies, canonical turn order, empty silos, broken seams), folder loader for `maps/live_league/` & `maps/live_league_eval/`. |
| `python/aw_rl/model.py` | Size- & rules-agnostic `AdvanceWarsNet` (FiLM ResNet + 2D RoPE Attention). |
| `python/aw_rl/train.py` | DDP Masked PPO `Trainer`, `RolloutBuffer`, match-rule randomization, native-size & OOD `GreedyBot` evaluation. |
| `python/aw_rl/league.py` | `COSampler` (`andy` / `core` / `all_28` tier-matched) & `PFSPLeague`. |
| `python/aw_rl/greedy_bot.py` | Size-agnostic heuristic sparring & canary benchmark bot. |
| `python/aw_rl/viewer.py` | ASCII board renderer & responsive self-contained HTML replay viewer (scales up to `36×36`). |
| `scripts/fetch_awbw_maps.py` | Stdlib-only AWBW Standard 1v1 map fetcher (`text_map.php` ground truth + auto-learning `Unit ID` cross-referencer). |
| `scripts/verify_awbw_maps.py` | C++ map auditor (FTA asymmetry warnings, locked HQ units, empty silos, HTML Frame-0 previews). |
| `scripts/run_kaggle.py` | 3-stage curriculum CLI with Kaggle CUDA guard, 590-min (9.83h) clean stop for 30h weekly quota, `--resume` & `--transfer`. |
| `scripts/play.py` | Interactive human-vs-NN / human-vs-GreedyBot CLI supporting `--awbw-id` live fetch and full custom match rules. |
| `cpp/tests/`, `python/tests/` | C++ and Python unit/milestone test suites. |

---

## 4. Setup & Workflows

### Local Development (`uv` venv, Python 3.12)
```bash
# Install build helpers once if needed
uv pip install pybind11 setuptools wheel

# Build / rebuild the C++20 aw_sim extension after any cpp/ edit
uv pip install --no-build-isolation --no-deps -e .

# Verify compiled constants (expected: 36 36 58 1313)
uv run python -c "import aw_sim; print(aw_sim.MAX_MAP_H, aw_sim.MAX_MAP_W, aw_sim.GLOBAL_FEAT_DIM, aw_sim.ACTION_DIM)"

# Quick 2-update end-to-end smoke test
uv run python scripts/run_kaggle.py --stage stage1 --smoke
```

### Fetching & Auditing AWBW Live League Standard Maps
```bash
# 1. Quick 5-map verification (checks live Unit ID auto-learning & pre-deployed units)
uv run python scripts/fetch_awbw_maps.py \
    --mode live-standard --ranks "S-Rank,A-Rank,B-Rank" \
    --limit 5 --eval-holdout 0 --verbose

# 2. Fetch full Stage 3 pool (50 train + 10 held-out OOD eval; cap --max-width/--max-height if desired for faster T4 Stage 3)
uv run python scripts/fetch_awbw_maps.py \
    --mode live-standard --ranks "S-Rank,A-Rank,B-Rank" \
    --limit 60 --eval-holdout 10

# 3. Audit every map in C++ and dump HTML previews to replays/map_audit/
uv run python scripts/verify_awbw_maps.py --preview-count 5
```
Commit `maps/live_league/` and `maps/live_league_eval/` to Git so Kaggle clones them without live scraping.

### Training on Kaggle (GPU T4 x2 DDP)
> Use Kaggle's preinstalled CUDA Python (`sys.executable`) rather than a `uv` venv so PyTorch keeps CUDA support. Always run via **Save & Run All** with **Accelerator: GPU T4 x2**.

```python
import sys
!git clone https://github.com/Deoxysis/AdvanceWars.git /kaggle/working/repo
%cd /kaggle/working/repo
!{sys.executable} -m pip install -q pybind11
!{sys.executable} -m pip install -q --no-build-isolation --no-deps -e .

# Stage 1: Micro bootcamp (10x10 canvas, Andy vs Andy, ~1 session)
!torchrun --standalone --nproc_per_node=2 scripts/run_kaggle.py \
    --stage stage1 --save-dir /kaggle/working/aw_run --resume auto
```

**Chaining Stages (zero weight surgery needed across canvas sizes):**
```bash
# Stage 2: 6 core COs + medium maps + match-rule randomization
torchrun --standalone --nproc_per_node=2 scripts/run_kaggle.py \
    --stage stage2 --save-dir /kaggle/working/aw_run_s2 \
    --transfer /kaggle/input/<stage1-dataset>/best.pt

# Stage 3: All 28 COs + AWBW Live League Standard maps + full challenger rule randomization
torchrun --standalone --nproc_per_node=2 scripts/run_kaggle.py \
    --stage stage3 --save-dir /kaggle/working/aw_run_s3 \
    --transfer /kaggle/input/<stage2-dataset>/best.pt
```

### Challenging the Bot (`scripts/play.py`)
```bash
# Challenge on any live AWBW map ID with custom match settings
uv run python scripts/play.py \
    --checkpoint runs/aw_ppo/best.pt \
    --awbw-id 162759 \
    --my-co Andy --bot-co Andy --side 0 \
    --days-limit 35 --capture-limit 18 --starting-funds 0 --income-base 1000
```

---

## 5. Known Gaps & Roadmap (For Future Sessions / LLMs)

1. **Test Suite Alignment:** Update any legacy assertions in `cpp/tests/test_milestone{1,2}.cpp` and `python/tests/test_milestone{3,4,5}.py` that still hardcode `20`, `400`, `417`, or `48` to use `aw_sim.MAX_MAP_H`, `env.obs_tiles`, `env.action_dim`, and `aw_sim.GLOBAL_FEAT_DIM`.
2. **Repo Hygiene:** Check `pyproject.toml` and remove any stale duplicate package directory (`src/aw_rl/` vs `python/aw_rl/`), `readme.txt`, and `runs/_smoke_m6/` if unused. Also explicitly skip `unit_table.json` in `maps.py:load_maps_from_dir()` (currently caught safely by `try/except`).
3. **2-Cargo Transport Multi-Unload (Optional Polish):** In AWBW, unloading cargo slot 1 from a 2-slot transport (Lander, Black Boat, Cruiser, Carrier) lets the transport unload slot 2 on the same turn; currently `env.hpp` sets `already_acted = 1` after the first unload.
4. **Optional Behavioral Cloning (BC) Warm-Start:** Pretrain `AdvanceWarsNet` on high-Elo Standard 1v1 games from `battlelab/awbw-replays` (Hugging Face) before Stage 3 PFSP fine-tuning to accelerate macro build-order and capture-chain mastery.
5. **Inference-Time Tactical Search (Highest Post-Training Elo Gain):** Add shallow beam search / MCTS over micro-steps using `env.clone()` inside `scripts/play.py` to sharpen combat ordering and lethal attack chains against human challengers.
