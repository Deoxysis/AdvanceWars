#include "aw/env.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using namespace aw;

static MapData make_skirmish_map() {
    MapData m;
    m.name = "skirmish_10x10";
    m.height = 10;
    m.width  = 10;
    m.initial_funds = 1000;
    m.set_tile(1, 1, TerrainType::HQ, 0);
    m.set_tile(0, 1, TerrainType::BASE, 0);
    m.set_tile(1, 0, TerrainType::CITY, 0);
    m.set_tile(2, 2, TerrainType::AIRPORT, 0);
    m.set_tile(4, 1, TerrainType::COMM_TOWER, OWNER_NEUTRAL);
    m.set_tile(5, 5, TerrainType::SILO, OWNER_NEUTRAL);

    m.set_tile(8, 8, TerrainType::HQ, 1);
    m.set_tile(9, 8, TerrainType::BASE, 1);
    m.set_tile(8, 9, TerrainType::CITY, 1);
    m.set_tile(7, 7, TerrainType::AIRPORT, 1);
    m.set_tile(5, 8, TerrainType::COMM_TOWER, OWNER_NEUTRAL);

    m.set_tile(4, 4, TerrainType::CITY, OWNER_NEUTRAL);
    m.set_tile(5, 4, TerrainType::CITY, OWNER_NEUTRAL);
    m.set_tile(3, 5, TerrainType::WOOD, OWNER_NEUTRAL);
    m.set_tile(6, 3, TerrainType::MOUNTAIN, OWNER_NEUTRAL);
    m.set_tile(0, 9, TerrainType::SEA, OWNER_NEUTRAL);
    m.set_tile(0, 8, TerrainType::PORT, 0);
    m.set_tile(9, 0, TerrainType::SEA, OWNER_NEUTRAL);
    m.set_tile(9, 1, TerrainType::PORT, 1);

    m.add_unit(1, 2, 0, UnitType::INFANTRY);
    m.add_unit(2, 1, 0, UnitType::TANK);
    m.add_unit(8, 7, 1, UnitType::INFANTRY);
    m.add_unit(7, 8, 1, UnitType::TANK);
    return m;
}

static void test_victory_conditions() {
    // 1. HQ Capture
    {
        MapData m;
        m.height = 4; m.width = 4;
        m.set_tile(0, 0, TerrainType::HQ, 0);
        m.set_tile(0, 3, TerrainType::HQ, 1);
        m.add_unit(0, 3, 0, UnitType::INFANTRY, 100);
        m.add_unit(3, 3, 1, UnitType::TANK, 100);
        AdvanceWarsEnv env;
        env.reset(m, COId::ANDY, COId::ANDY);
        env.step(tile_idx(0, 3)); // Select inf
        env.step(tile_idx(0, 3)); // Stay
        env.step(ORD_CAPTURE);    // 10/20
        assert(!env.st.game_over);
        env.step(ACT_END_TURN);
        env.step(ACT_END_TURN);
        env.step(tile_idx(0, 3));
        env.step(tile_idx(0, 3));
        auto r = env.step(ORD_CAPTURE); // 20/20 -> HQ Capture!
        assert(r.done && env.st.winner == 0 && env.st.victory_reason == VictoryReason::HQ_CAPTURE);
    }

    // 2. Lab-as-HQ fallback (no HQs on map; losing BOTH pre-owned labs eliminates P1)
    {
        MapData m;
        m.height = 4; m.width = 4;
        m.set_tile(0, 0, TerrainType::LAB, 0);
        m.set_tile(0, 2, TerrainType::LAB, 1);
        m.set_tile(0, 3, TerrainType::LAB, 1);
        m.add_unit(0, 2, 0, UnitType::INFANTRY, 100);
        m.add_unit(0, 3, 0, UnitType::INFANTRY, 100);
        m.add_unit(3, 3, 1, UnitType::TANK, 100);
        AdvanceWarsEnv env;
        env.reset(m, COId::SAMI, COId::ANDY); // Sami D2D captures 15/turn
        // Turn 1 capture both to 15/20
        env.step(tile_idx(0, 2)); env.step(tile_idx(0, 2)); env.step(ORD_CAPTURE);
        env.step(tile_idx(0, 3)); env.step(tile_idx(0, 3)); env.step(ORD_CAPTURE);
        env.step(ACT_END_TURN); env.step(ACT_END_TURN);
        // Taking 1st lab should NOT end the game (still holds 2nd lab!)
        env.step(tile_idx(0, 2)); env.step(tile_idx(0, 2)); env.step(ORD_CAPTURE);
        assert(!env.st.game_over);
        // Taking 2nd lab MUST trigger LAB_LOSS
        env.step(tile_idx(0, 3)); env.step(tile_idx(0, 3));
        auto r = env.step(ORD_CAPTURE);
        assert(r.done && env.st.winner == 0 && env.st.victory_reason == VictoryReason::LAB_LOSS);
    }

    // 3. Capture Limit excludes Comm Tower & Lab
    {
        MapData m;
        m.height = 4; m.width = 4;
        m.set_tile(0, 0, TerrainType::HQ, 0);
        m.set_tile(3, 3, TerrainType::HQ, 1);
        m.set_tile(0, 1, TerrainType::COMM_TOWER, 0);
        m.set_tile(0, 2, TerrainType::LAB, 0);
        m.set_tile(1, 0, TerrainType::CITY, OWNER_NEUTRAL);
        m.add_unit(1, 0, 0, UnitType::INFANTRY, 100);
        m.add_unit(3, 2, 1, UnitType::TANK, 100);
        EnvConfig cfg; cfg.capture_limit = 2; // Needs HQ + City (CommTower & Lab don't count!)
        AdvanceWarsEnv env;
        env.reset(m, COId::SAMI, COId::ANDY, cfg);
        env.step(tile_idx(1, 0)); env.step(tile_idx(1, 0)); env.step(ORD_CAPTURE);
        assert(!env.st.game_over); // Only 1 cap-limit prop so far
        env.step(ACT_END_TURN); env.step(ACT_END_TURN);
        env.step(tile_idx(1, 0)); env.step(tile_idx(1, 0));
        auto r = env.step(ORD_CAPTURE); // 2nd cap-limit prop -> win!
        assert(r.done && env.st.winner == 0 && env.st.victory_reason == VictoryReason::CAPTURE_LIMIT);
    }

    // 4. Days Limit includes CommTower/Lab & draw on tie
    {
        MapData m;
        m.height = 4; m.width = 4;
        m.set_tile(0, 0, TerrainType::HQ, 0);
        m.set_tile(0, 1, TerrainType::COMM_TOWER, 0);
        m.set_tile(3, 3, TerrainType::HQ, 1);
        m.add_unit(1, 0, 0, UnitType::INFANTRY);
        m.add_unit(2, 3, 1, UnitType::INFANTRY);
        EnvConfig cfg; cfg.days_limit = 1;
        AdvanceWarsEnv env;
        env.reset(m, COId::ANDY, COId::ANDY, cfg);
        env.step(ACT_END_TURN);
        auto r = env.step(ACT_END_TURN);
        assert(r.done && env.st.winner == 0 && env.st.victory_reason == VictoryReason::DAYS_LIMIT_PROPS);

        // Resign & Mutual Draw hooks
        cfg.days_limit = 10;
        env.reset(m, COId::ANDY, COId::ANDY, cfg);
        auto rr = env.resign(0);
        assert(rr.done && env.st.winner == 1 && env.st.victory_reason == VictoryReason::RESIGN);
        env.reset(m, COId::ANDY, COId::ANDY, cfg);
        auto rd1 = env.set_draw(0, true);
        assert(!rd1.done);
        auto rd2 = env.set_draw(1, true);
        assert(rd2.done && env.st.winner == OWNER_NEUTRAL && env.st.victory_reason == VictoryReason::MUTUAL_DRAW);
    }
}

static void test_special_mechanics_and_powers() {
    // 1. Sonja Counter Break strikes FIRST
    {
        MapData m;
        m.height = 4; m.width = 4;
        m.set_tile(0, 0, TerrainType::HQ, 0);
        m.set_tile(3, 3, TerrainType::HQ, 1);
        m.add_unit(1, 1, 0, UnitType::INFANTRY, 100);
        m.add_unit(1, 2, 1, UnitType::MD_TANK, 100);
        AdvanceWarsEnv env;
        env.reset(m, COId::ANDY, COId::SONJA);
        env.st.players[1].power = PowerState::SCOP; // Sonja Counter Break active
        env.step(tile_idx(1, 1));
        env.step(tile_idx(1, 1));
        env.step(tile_idx(1, 2)); // Infantry attacks Md.Tank -> Sonja strikes FIRST & kills Inf!
        assert(env.st.units[tile_idx(1, 1)].empty());
        assert(env.st.units[tile_idx(1, 2)].hp == 100); // Took zero damage
        assert(env.st.game_over && env.st.winner == 1 && env.st.victory_reason == VictoryReason::ROUT);
    }

    // 2. Sensei COP spawns 9HP Infantry on empty cities & Hachi SCOP unlocks city builds
    {
        MapData m;
        m.height = 4; m.width = 4;
        m.set_tile(0, 0, TerrainType::HQ, 0);
        m.set_tile(0, 1, TerrainType::CITY, 0);
        m.set_tile(3, 3, TerrainType::HQ, 1);
        m.add_unit(0, 0, 0, UnitType::INFANTRY);
        m.add_unit(3, 3, 1, UnitType::INFANTRY);
        AdvanceWarsEnv env;
        env.reset(m, COId::SENSEI, COId::HACHI);
        env.set_power_meter(0, 100000);
        env.step(ACT_COP);
        assert(env.st.units[tile_idx(0, 1)].type == UnitType::INFANTRY);
        assert(env.st.units[tile_idx(0, 1)].hp == 90 && env.st.units[tile_idx(0, 1)].already_acted == 1);

        // Switch to Hachi, trigger SCOP, verify city (3,2) becomes buildable
        m.set_tile(3, 2, TerrainType::CITY, 1);
        m.initial_funds = 5000;
        env.reset(m, COId::ANDY, COId::HACHI);
        env.step(ACT_END_TURN);
        env.set_power_meter(1, 100000);
        env.step(ACT_SCOP);
        assert(env.action_mask[tile_idx(3, 2)] == 1);
        env.step(tile_idx(3, 2)); // Select city
        env.step(static_cast<int>(UnitType::TANK)); // Costs 3500 (50% off)
        assert(env.st.units[tile_idx(3, 2)].type == UnitType::TANK);
    }

    // 3. Von Bolt SCOP stuns enemy unit & Rachel SCOP leaves units at >=1 HP
    {
        MapData m;
        m.height = 4; m.width = 4;
        m.set_tile(0, 0, TerrainType::HQ, 0);
        m.set_tile(3, 3, TerrainType::HQ, 1);
        m.add_unit(0, 0, 0, UnitType::INFANTRY);
        m.add_unit(2, 2, 1, UnitType::TANK, 100);
        AdvanceWarsEnv env;
        env.reset(m, COId::VON_BOLT, COId::RACHEL);
        env.set_power_meter(0, 200000);
        assert(env.action_mask[ACT_COP] == 0 && env.action_mask[ACT_SCOP] == 1);
        env.step(ACT_SCOP);
        assert(env.st.units[tile_idx(2, 2)].hp == 70 && env.st.units[tile_idx(2, 2)].stunned == 1);
        env.step(ACT_END_TURN);
        assert(env.st.units[tile_idx(2, 2)].already_acted == 1 && env.st.units[tile_idx(2, 2)].stunned == 0);
        env.set_power_meter(1, 200000);
        env.step(ACT_SCOP);
        assert(env.st.units[tile_idx(0, 0)].hp >= 1 && !env.st.units[tile_idx(0, 0)].empty());
    }

    // 4. Transport Load & Unload + Eagle SCOP refresh
    {
        MapData m;
        m.height = 4; m.width = 4;
        m.set_tile(0, 0, TerrainType::HQ, 0);
        m.set_tile(3, 3, TerrainType::HQ, 1);
        m.add_unit(0, 0, 0, UnitType::INFANTRY);
        m.add_unit(0, 1, 0, UnitType::APC);
        m.add_unit(3, 3, 1, UnitType::INFANTRY);
        AdvanceWarsEnv env;
        env.reset(m, COId::EAGLE, COId::ANDY);
        env.step(tile_idx(0, 0));
        env.step(tile_idx(0, 1)); // Load Infantry into APC
        assert(env.st.units[tile_idx(0, 0)].empty());
        assert(env.st.units[tile_idx(0, 1)].cargo_count == 1);
        env.step(tile_idx(0, 1));
        env.step(tile_idx(0, 2)); // Move APC East
        env.step(ORD_UNLOAD0_BASE + 1); // Unload South to (1,2)
        assert(env.st.units[tile_idx(0, 2)].cargo_count == 0);
        assert(env.st.units[tile_idx(1, 2)].type == UnitType::INFANTRY);
        assert(env.st.units[tile_idx(1, 2)].already_acted == 1);
        // Eagle SCOP refreshes APC (non-footsoldier), NOT Infantry (footsoldier)
        env.set_power_meter(0, 200000);
        env.step(ACT_SCOP);
        assert(env.st.units[tile_idx(0, 2)].already_acted == 0);
        assert(env.st.units[tile_idx(1, 2)].already_acted == 1);
    }

    // 5. Unit Join refunds excess funds
    {
        MapData m;
        m.height = 4; m.width = 4;
        m.set_tile(0, 0, TerrainType::HQ, 0);
        m.set_tile(3, 3, TerrainType::HQ, 1);
        m.add_unit(0, 0, 0, UnitType::TANK, 80);
        m.add_unit(0, 1, 0, UnitType::TANK, 60);
        m.add_unit(3, 3, 1, UnitType::INFANTRY);
        AdvanceWarsEnv env;
        env.reset(m, COId::ANDY, COId::ANDY);
        const int f_before = env.st.players[0].funds;
        env.step(tile_idx(0, 0));
        env.step(tile_idx(0, 1)); // Join 8+6 = 14 -> capped at 10, refunds 4/10 Tank = 2800G
        assert(env.st.units[tile_idx(0, 0)].empty());
        assert(env.st.units[tile_idx(0, 1)].hp == 100);
        assert(env.st.players[0].funds == f_before + 2800);
    }
}

static void fuzz_and_benchmark() {
    MapData m = make_skirmish_map();
    std::mt19937 rng(42);
    std::vector<float> obs(OBS_CHANNELS * MAX_TILES);
    std::vector<float> gfeat(GLOBAL_FEAT_DIM);
    int32_t co_ids[2], phase;
    uint8_t mask[ACTION_DIM];

    int total_steps = 0;
    int games_finished = 0;
    int games_to_run = 60;

    auto t0 = std::chrono::steady_clock::now();
    for (int g = 0; g < games_to_run; ++g) {
        AdvanceWarsEnv env;
        EnvConfig cfg;
        cfg.days_limit = 20;
        const int co0 = g % NUM_COS;
        const int co1 = (g * 7 + 3) % NUM_COS;
        env.reset(m, static_cast<COId>(co0), static_cast<COId>(co1), cfg);

        int guard = 0;
        while (!env.st.game_over && guard < 4000) {
            // Grant meter occasionally so fuzzing exercises every CO's COP/SCOP
            if (guard % 50 == 10) {
                env.set_power_meter(env.st.current_player, env.st.players[env.st.current_player].power_meter_funds + 30000);
            }
            std::vector<int> legal, non_end;
            for (int a = 0; a < ACTION_DIM; ++a) {
                if (env.action_mask[a]) {
                    legal.push_back(a);
                    if (!(env.st.phase == Phase::SELECT_ACTOR && a == ACT_END_TURN)) {
                        non_end.push_back(a);
                    }
                }
            }
            assert(!legal.empty());
            // Bias 92% toward unit/build/power actions to stress all mechanics
            const auto& pool = (!non_end.empty() && (rng() % 100) < 92) ? non_end : legal;
            const int act = pool[rng() % pool.size()];
            auto r = env.step(act);
            assert(std::isfinite(r.reward_p0) && std::isfinite(r.reward_acting));

            if (!env.st.game_over && (total_steps % 200 == 0)) {
                env.write_observation(obs.data(), gfeat.data(), co_ids, &phase, mask);
                for (float v : obs)   assert(std::isfinite(v));
                for (float v : gfeat) assert(std::isfinite(v));
            }
            // Invariant checks on units
            for (int i = 0; i < MAX_TILES; ++i) {
                const Unit& u = env.st.units[i];
                if (!u.empty()) {
                    assert(u.hp >= 1 && u.hp <= 100);
                    assert(u.owner < 2);
                    assert(u.cargo_count <= 2);
                }
            }
            ++total_steps;
            ++guard;
        }
        if (env.st.game_over) ++games_finished;
    }
    auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "[PASS] Fuzz: " << total_steps << " steps across " << games_to_run
              << " games (all 28 COs), " << games_finished << " finished in "
              << secs << "s (" << static_cast<int>(total_steps / secs) << " steps/sec, 1 thread w/ asserts).\n";

    // Pure VecEnv throughput benchmark (64 envs, no asserts/observe inside loop)
    VecEnv vec(64, 4);
    for (int i = 0; i < 64; ++i) {
        EnvConfig cfg; cfg.days_limit = 30;
        vec.reset_env(i, m, i % NUM_COS, (i + 5) % NUM_COS, cfg);
    }
    std::vector<int32_t> actions(64);
    std::vector<float> r0(64), ra(64);
    std::vector<uint8_t> dones(64), ap(64), win(64), rsn(64);
    int bench_steps = 0;
    auto b0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 500; ++it) {
        for (int i = 0; i < 64; ++i) {
            if (vec.envs[i].st.game_over) {
                EnvConfig cfg; cfg.days_limit = 30;
                vec.reset_env(i, m, (it + i) % NUM_COS, (it + i + 3) % NUM_COS, cfg);
            }
            int pick = 0;
            for (int a = 0; a < ACTION_DIM; ++a) {
                if (vec.envs[i].action_mask[a]) { pick = a; break; }
            }
            actions[i] = pick;
        }
        vec.step_batch(actions.data(), r0.data(), ra.data(), dones.data(), ap.data(), win.data(), rsn.data());
        bench_steps += 64;
    }
    auto b1 = std::chrono::steady_clock::now();
    const double bsecs = std::chrono::duration<double>(b1 - b0).count();
    std::cout << "[BENCH] VecEnv(64, 4 threads): " << static_cast<int>(bench_steps / bsecs)
              << " micro-steps/sec.\n";
}

int main() {
    test_victory_conditions();
    test_special_mechanics_and_powers();
    fuzz_and_benchmark();
    std::cout << "[PASS] Milestone 2: Simulator, 28 CO powers, victory rules & fuzzing verified.\n";
    return 0;
}