PROJECT: Advance Wars RL Agent — COMPLETE (Milestones 1..6)
STACK: C++20 headless simulator + pybind11 (aw_sim) + PyTorch (Masked PPO + PFSP League)
ENV: uv-managed Python 3.12 (`pyproject.toml` uses setuptools + pybind11, OpenMP enabled).

VERIFIED BENCHMARKS:
- C++ Simulator: 1-thread fuzz w/ asserts = 395k steps/sec; VecEnv(64, 4 threads) = 2.85M micro-steps/sec.
- GreedyBot vs RandomBot: 20/20 (100%).
- AdvanceWarsNet (128ch, 6 FiLM ResBlocks, 2x SpatialSelfAttention): B=256 FP16 Peak VRAM = 3.07 GB.
- End-to-end PPO + PFSP + checkpoint save/resume smoke test passed with finite losses & active PFSP loading.

LOCKED RULESET & TENSOR CONTRACT:
- 1v1 deterministic MDP: No Fog of War, no Tag Breaks, averaged combat luck E[L - L_B].
- Units (NUM_UNITS = 22): AW2/DS standard roster EXCLUDING Stealth, Oozium, Piperunner, Black Bomb.
- COs (NUM_COS = 28): All AW1/AW2/DS COs (Sturm = AWBW 80/120, 6/10 stars; Sonja hidden HP disabled).
- Terrains (NUM_TERRAINS = 18): Plain..Pipe; padded 20x20 canvas (MAX_TILES = 400).
- Victory Conditions: Rout, HQ Capture, Lab-as-HQ fallback (map_has_hq==false), Capture Limit
  (HQ/City/Base/Airport/Port only; excludes CommTower & Lab), Days Limit (all properties tiebreaker / draw),
  Resign & Mutual Set Draw API-only (exposed in play.py, excluded from RL action space).
- Observations: obs (N, 62, 20, 20) float32 ego-centric, gfeat (N, 48) float32, co_ids (N, 2) int32,
  phase (N,) int32 in 0..4, mask (N, 417) uint8.
- Action space (ACTION_DIM = 417):
  Phase 0 (SELECT_ACTOR): 0..399 tile, 400 COP, 401 SCOP, 402 END_TURN.
  Phase 1 (BUILD_UNIT):   0..21 UnitType (dedicated build_head).
  Phase 2 (SELECT_DEST):  0..399 dst (auto-LOAD / auto-JOIN / auto-WAIT if lone order).
  Phase 3 (SELECT_ORDER): 0..399 ATTACK, 400..403 UNLOAD0, 404..407 UNLOAD1, 408..411 REPAIR,
                          412 WAIT, 413 CAPTURE, 414 SUPPLY, 415 DIVE_TOGGLE, 416 LAUNCH_SILO.
  Phase 4 (SILO_TARGET):  0..399 impact tile.

COMPLETE FILE TREE:
- pyproject.toml, setup.py, instructions.txt
- cpp/include/aw/constants.hpp      : 22 units, 18 terrains, 28 CO enums, victory reasons, cargo rules.
- cpp/include/aw/damage_table.hpp   : 22x22 Primary & Secondary AWBW base damage matrices.
- cpp/include/aw/co_specs.hpp       : 28 CO stats, star scaling, avg luck, damage formula, 24-dim FiLM features.
- cpp/include/aw/state.hpp          : Flat GameState, CargoUnit, MapData, EnvConfig.
- cpp/include/aw/movement.hpp       : Exact Dijkstra reachability with enemy blocking, fuel cap, Load/Join.
- cpp/include/aw/powers.hpp         : Instant activation for all 28 CO COP/SCOP triggers.
- cpp/include/aw/env.hpp            : AdvanceWarsEnv, two-phase masking, combat/capture/upkeep, OpenMP VecEnv.
- cpp/src/bindings.cpp              : pybind11 aw_sim module.
- cpp/tests/test_milestone1.cpp     : Rules, combat & terrain tests.
- cpp/tests/test_milestone2.cpp     : Victory conditions, CO powers, 69k-step fuzzing & VecEnv benchmark.
- python/aw_rl/maps.py              : 7 180-deg symmetric maps (stages 1..3), rot180 augmentation, AWBW CSV loader.
- python/aw_rl/greedy_bot.py        : Stateless obs-only heuristic sparring & canary bot.
- python/aw_rl/viewer.py            : ASCII board renderer & self-contained HTML replay exporter.
- python/aw_rl/model.py             : AdvanceWarsNet (FiLM ResNet + 2x SpatialSelfAttention + FP16-safe masking).
- python/aw_rl/league.py            : COSampler (andy/core/all_28) & rolling PFSPLeague.
- python/aw_rl/train.py             : RolloutBuffer (float16 obs, cross-turn GAE) & AMP Masked PPO Trainer.
- python/tests/test_milestone{3,4,5}.py : Python unit, VRAM/throughput, and PPO save/resume tests.
- scripts/run_kaggle.py             : 3-stage curriculum CLI with Kaggle auto-resume & 11h clean exit.
- scripts/play.py                   : Interactive human-vs-NN / human-vs-GreedyBot CLI + HTML replay export.

FUTURE UPGRADE IDEAS (OPTIONAL POST-TRAINING):
1. Inference-time tactical search (beam search / shallow MCTS over micro-steps using env.clone() on the
   deterministic simulator) to make the trained NN dramatically stronger at lethal attack ordering.
2. Multi-GPU DDP support in train.py to utilize both T4s on Kaggle `T4 x2` simultaneously.
3. Optional AWBW replay BC warm-start loader feeding directly into AdvanceWarsNet before Stage 3.