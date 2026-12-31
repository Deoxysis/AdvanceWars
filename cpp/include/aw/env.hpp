#pragma once

#include "state.hpp"
#include "movement.hpp"
#include "powers.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace aw {

struct StepResult {
    float reward_p0 = 0.0f;     // Zero-sum shaping or terminal reward from P0 perspective
    float reward_acting = 0.0f; // Reward for the player who just acted
    bool done = false;
    uint8_t acting_player = 0;
    VictoryReason reason = VictoryReason::NONE;
};

class AdvanceWarsEnv {
public:
    GameState st;
    EnvConfig cfg;

    // Runtime observation/action canvas shape (decoupled from MAX_MAP_H x MAX_MAP_W storage)
    int obs_h = MAX_MAP_H;
    int obs_w = MAX_MAP_W;

    // Multi-unload & AWBW post-act boost-unload transient state (copied automatically by clone())
    bool unload_only_mode = false;
    std::array<uint8_t, MAX_TILES> boost_unload_ready{};

    // Cached internal masks for the current micro-step so mask query + step validation stay fast
    std::array<uint8_t, MAX_TILES> cached_stop{};
    std::array<uint8_t, MAX_TILES> cached_cost{};
    std::array<uint8_t, ACTION_DIM> action_mask{};

    int obs_tiles() const { return obs_h * obs_w; }
    int obs_action_dim() const { return obs_h * obs_w + NON_SPATIAL_DIM; }

    void set_obs_shape(int h, int w) {
        if (h <= 0 || w <= 0 || h > MAX_MAP_H || w > MAX_MAP_W) {
            throw std::runtime_error("obs_shape out of bounds for MAX_MAP_H x MAX_MAP_W");
        }
        if (h * w < NUM_UNITS) {
            throw std::runtime_error("obs_h * obs_w must be >= NUM_UNITS (22) for BUILD_UNIT phase");
        }
        if (st.height > 0 && (st.height > h || st.width > w)) {
            throw std::runtime_error("obs_shape is smaller than active map dimensions");
        }
        obs_h = h;
        obs_w = w;
    }

    // Translates an external canvas action in [0, obs_h*obs_w + 17) into internal [0, ACTION_DIM)
    int decode_action(int ext_action) const {
        const int ot = obs_tiles();
        const int ad = ot + NON_SPATIAL_DIM;
        if (ext_action < 0 || ext_action >= ad) {
            return -1;
        }
        if (obs_h == MAX_MAP_H && obs_w == MAX_MAP_W) {
            return ext_action;
        }
        if (st.phase == Phase::BUILD_UNIT) {
            return (ext_action < NUM_UNITS) ? ext_action : -1;
        }
        if (ext_action >= ot) {
            return MAX_TILES + (ext_action - ot);
        }
        const int y = ext_action / obs_w;
        const int x = ext_action % obs_w;
        if (y < 0 || y >= st.height || x < 0 || x >= st.width) {
            return -1;
        }
        return tile_idx(y, x);
    }

    void reset(const MapData& map, COId co0, COId co1, const EnvConfig& config = EnvConfig{}, bool fit_obs = false) {
        if (map.height <= 0 || map.width <= 0 || map.height > MAX_MAP_H || map.width > MAX_MAP_W) {
            throw std::runtime_error("Map dimensions exceed MAX_MAP_H x MAX_MAP_W");
        }
        if (fit_obs) {
            int fh = map.height;
            int fw = map.width;
            while (fh * fw < NUM_UNITS) {
                if (fh <= fw && fh < MAX_MAP_H) ++fh;
                else if (fw < MAX_MAP_W) ++fw;
                else break;
            }
            obs_h = fh;
            obs_w = fw;
        } else if (map.height > obs_h || map.width > obs_w) {
            throw std::runtime_error(
                "Map dimensions exceed configured obs_h x obs_w; call set_obs_shape() or pass fit_obs=true"
            );
        }

        cfg = config;
        st = GameState{};
        unload_only_mode = false;
        boost_unload_ready.fill(0);

        st.height         = map.height;
        st.width          = map.width;
        st.days_limit     = cfg.days_limit;
        st.capture_limit  = cfg.capture_limit;
        st.income_base    = cfg.income_base;
        st.units_limit    = cfg.units_limit;
        st.powers_enabled = cfg.powers_enabled;
        st.base_weather   = cfg.base_weather;
        st.weather        = cfg.base_weather;
        st.terrain        = map.terrain;
        st.tile_owner     = map.owner;
        st.silo_used      = map.initial_silo_used;
        st.players[0].co  = co0;
        st.players[1].co  = co1;

        const int start_funds = (cfg.starting_funds >= 0) ? cfg.starting_funds : map.initial_funds;
        st.players[0].funds = start_funds;
        st.players[1].funds = start_funds;

        // Detect HQ presence vs Lab-as-HQ fallback
        st.map_has_hq = false;
        for (int y = 0; y < st.height; ++y) {
            for (int x = 0; x < st.width; ++x) {
                const int i = tile_idx(y, x);
                if (st.terrain[i] == TerrainType::HQ) {
                    st.map_has_hq = true;
                } else if (st.terrain[i] == TerrainType::LAB && st.tile_owner[i] < NUM_PLAYERS) {
                    st.players[st.tile_owner[i]].initial_labs += 1;
                }
            }
        }

        // Pre-deployed units (including AWBW locked units like Black Boats on HQ/Lab)
        for (const auto& sp : map.initial_units) {
            st.units[tile_idx(sp.y, sp.x)] = GameState::spawn_unit(sp.type, sp.owner, sp.hp, false);
        }

        // Start Day 1 for Player 0 (AWBW rule: income granted at start of each turn)
        begin_turn(0, true);
        rebuild_action_mask();
    }

    AdvanceWarsEnv clone() const { return *this; }
    void set_power_meter(uint8_t p, int funds) {
        st.players[p].power_meter_funds = funds;
        rebuild_action_mask();
    }

    // Manual resign (CLI/eval only, NOT part of RL action space)
    StepResult resign(uint8_t player) {
        StepResult res;
        if (st.game_over) return res;
        res.acting_player = player;
        finish_game(1 - player, VictoryReason::RESIGN);
        res.done = true;
        res.reason = VictoryReason::RESIGN;
        res.reward_p0 = (st.winner == 0) ? 1.0f : -1.0f;
        res.reward_acting = -1.0f;
        return res;
    }

    // Mutual Set Draw (CLI/eval only, NOT part of RL action space)
    StepResult set_draw(uint8_t player, bool offer = true) {
        StepResult res;
        if (st.game_over) return res;
        res.acting_player = player;
        st.players[player].draw_offered = offer;
        if (st.players[0].draw_offered && st.players[1].draw_offered) {
            finish_game(OWNER_NEUTRAL, VictoryReason::MUTUAL_DRAW);
            res.done = true;
            res.reason = VictoryReason::MUTUAL_DRAW;
            res.reward_p0 = cfg.draw_reward;
            res.reward_acting = cfg.draw_reward;
        }
        return res;
    }

    // Potential function from Player 0's perspective (zero-sum, wealth-neutral shaping).
    // Includes liquid funds alongside D2D-valued army HP so buying expensive useless units
    // (e.g. Missiles with no airports, Anti-Air vs Tanks) yields 0.0 fake shaping reward;
    // only winning combat trades, capturing properties, and out-earning the opponent raise Phi.
    float compute_potential() const {
        int prop_diff = st.count_income_props(0) - st.count_income_props(1);
        double wealth[2] = {
            static_cast<double>(st.players[0].funds),
            static_cast<double>(st.players[1].funds)
        };
        double cap[2] = {0.0, 0.0};
        for (int y = 0; y < st.height; ++y) {
            for (int x = 0; x < st.width; ++x) {
                const int i = tile_idx(y, x);
                const Unit& u = st.units[i];
                if (!u.empty()) {
                    const COId uco = st.players[u.owner].co;
                    const double base = static_cast<double>(unit_build_cost(u.type, uco, PowerState::NONE));
                    wealth[u.owner] += base * visual_hp(u.hp) / 10.0;
                    for (int k = 0; k < u.cargo_count; ++k) {
                        const double cb = static_cast<double>(
                            unit_build_cost(u.cargo[k].type, uco, PowerState::NONE)
                        );
                        wealth[u.owner] += cb * visual_hp(u.cargo[k].hp) / 10.0;
                    }
                    if (st.capture_progress[i] > 0) {
                        cap[u.owner] += st.capture_progress[i];
                    }
                }
            }
        }
        return cfg.w_income * static_cast<float>(prop_diff)
             + cfg.w_army   * static_cast<float>((wealth[0] - wealth[1]) / 1000.0)
             + cfg.w_cap    * static_cast<float>((cap[0] - cap[1]) / 20.0);
    }

    StepResult step(int ext_action) {
        if (st.game_over) {
            throw std::runtime_error("step() called on finished game");
        }
        const int action = decode_action(ext_action);
        if (action < 0 || action >= ACTION_DIM || action_mask[action] == 0) {
            throw std::runtime_error("Illegal action executed in AdvanceWarsEnv");
        }

        const uint8_t actor = st.current_player;
        const float phi_before = compute_potential();

        switch (st.phase) {
            case Phase::SELECT_ACTOR:
                exec_phase_select_actor(action);
                break;
            case Phase::BUILD_UNIT:
                exec_phase_build_unit(action);
                break;
            case Phase::SELECT_DEST:
                exec_phase_select_dest(action);
                break;
            case Phase::SELECT_ORDER:
                exec_phase_select_order(action);
                break;
            case Phase::SILO_TARGET:
                exec_phase_silo_target(action);
                break;
        }

        StepResult res;
        res.acting_player = actor;
        res.done = st.game_over;
        res.reason = st.victory_reason;

        if (st.game_over) {
            if (st.winner == OWNER_NEUTRAL) {
                res.reward_p0 = cfg.draw_reward;
                res.reward_acting = cfg.draw_reward;
            } else {
                res.reward_p0 = (st.winner == 0) ? 1.0f : -1.0f;
                res.reward_acting = (st.winner == actor) ? 1.0f : -1.0f;
            }
        } else {
            const float phi_after = compute_potential();
            res.reward_p0 = phi_after - phi_before;
            res.reward_acting = (actor == 0) ? res.reward_p0 : -res.reward_p0;
            rebuild_action_mask();
        }
        return res;
    }

    // Write ego-centric (OBS_CHANNELS, obs_h, obs_w) float32 tensor, 58-dim gfeat, and (obs_h*obs_w + 17) mask
    void write_observation(float* obs_out, float* global_out, int32_t* co_out, int32_t* phase_out, uint8_t* mask_out) const {
        const uint8_t me  = st.current_player;
        const uint8_t opp = 1 - me;
        const int ot      = obs_tiles();
        const int ad      = obs_action_dim();

        std::memset(obs_out, 0, sizeof(float) * OBS_CHANNELS * ot);
        auto plane   = [&](int ch) -> float* { return obs_out + ch * ot; };
        auto out_idx = [&](int y, int x) -> int { return y * obs_w + x; };

        float* p_bounds  = plane(0);
        float* p_cap     = plane(22);
        float* p_silo    = plane(23);
        float* p_hp      = plane(48);
        float* p_ammo    = plane(49);
        float* p_fuel    = plane(50);
        float* p_ready   = plane(51);
        float* p_sub     = plane(52);
        float* p_cargo   = plane(53);
        float* p_sel_a   = plane(54);
        float* p_sel_d   = plane(55);
        float* p_weather = plane(56 + static_cast<int>(st.weather));
        float* p_day     = plane(59);
        float* p_inc_me  = plane(60);
        float* p_inc_opp = plane(61);

        const float day_norm = std::min(1.0f, static_cast<float>(st.day) / 50.0f);
        const float inc_me   = static_cast<float>(st.compute_income(me)) / 15000.0f;
        const float inc_opp  = static_cast<float>(st.compute_income(opp)) / 15000.0f;

        for (int y = 0; y < st.height; ++y) {
            for (int x = 0; x < st.width; ++x) {
                const int i = tile_idx(y, x);
                const int o = out_idx(y, x);
                p_bounds[o]  = 1.0f;
                p_weather[o] = 1.0f;
                p_day[o]     = day_norm;
                p_inc_me[o]  = inc_me;
                p_inc_opp[o] = inc_opp;

                const auto terr = st.terrain[i];
                const int ti = static_cast<int>(terr);
                plane(1 + ti)[o] = 1.0f;

                if (TERRAIN_SPECS[ti].is_property) {
                    const uint8_t own = st.tile_owner[i];
                    if (own == OWNER_NEUTRAL) plane(19)[o] = 1.0f;
                    else if (own == me)       plane(20)[o] = 1.0f;
                    else                      plane(21)[o] = 1.0f;
                }
                if (st.capture_progress[i] > 0) {
                    p_cap[o] = static_cast<float>(st.capture_progress[i]) / 20.0f;
                }
                if (terr == TerrainType::SILO && st.silo_used[i] == 0) {
                    p_silo[o] = 1.0f;
                }

                const Unit& u = st.units[i];
                if (!u.empty()) {
                    const int ui = static_cast<int>(u.type);
                    const auto& us = UNIT_SPECS[ui];
                    plane(24 + ui)[o] = 1.0f;
                    if (u.owner == me) plane(46)[o] = 1.0f;
                    else               plane(47)[o] = 1.0f;
                    p_hp[o]   = static_cast<float>(u.hp) / 100.0f;
                    p_ammo[o] = us.max_ammo > 0 ? static_cast<float>(u.ammo) / us.max_ammo : 0.0f;
                    p_fuel[o] = us.max_fuel > 0 ? static_cast<float>(u.fuel) / us.max_fuel : 0.0f;
                    if (u.owner == me &&
                        (u.already_acted == 0 ||
                         (boost_unload_ready[i] != 0 && u.cargo_count > 0 && has_any_valid_unload(i, i)))) {
                        p_ready[o] = 1.0f;
                    }
                    if (u.submerged) p_sub[o] = 1.0f;
                    if (u.cargo_count > 0) p_cargo[o] = static_cast<float>(u.cargo_count) / 2.0f;
                }
            }
        }

        if (st.phase != Phase::SELECT_ACTOR && st.selected_actor >= 0) {
            p_sel_a[out_idx(tile_y(st.selected_actor), tile_x(st.selected_actor))] = 1.0f;
        }
        if ((st.phase == Phase::SELECT_ORDER || st.phase == Phase::SILO_TARGET) && st.selected_dest >= 0) {
            p_sel_d[out_idx(tile_y(st.selected_dest), tile_x(st.selected_dest))] = 1.0f;
        }

        // Global CO feature vector (me first, then enemy) + 10 dynamic match-rule scalars
        const auto f_me  = extract_co_features(st.make_player_ctx(me),  st.players[me].power_meter_funds,  st.players[me].powers_used,  st.weather);
        const auto f_opp = extract_co_features(st.make_player_ctx(opp), st.players[opp].power_meter_funds, st.players[opp].powers_used, st.weather);
        std::memcpy(global_out, f_me.data(), sizeof(float) * CO_FEAT_DIM);
        std::memcpy(global_out + CO_FEAT_DIM, f_opp.data(), sizeof(float) * CO_FEAT_DIM);

        float* r_out = global_out + 2 * CO_FEAT_DIM;
        const bool has_cap   = (st.capture_limit > 0);
        const bool has_days  = (st.days_limit > 0);
        const bool has_ulim  = (st.units_limit > 0);
        const int my_cap_p   = st.count_properties(me, true);
        const int opp_cap_p  = st.count_properties(opp, true);
        const int prop_diff  = st.count_properties(me, false) - st.count_properties(opp, false);

        r_out[0] = has_cap ? 1.0f : 0.0f;
        r_out[1] = has_cap ? std::min(1.0f, static_cast<float>(my_cap_p)  / static_cast<float>(st.capture_limit)) : 0.0f;
        r_out[2] = has_cap ? std::min(1.0f, static_cast<float>(opp_cap_p) / static_cast<float>(st.capture_limit)) : 0.0f;
        r_out[3] = has_days ? 1.0f : 0.0f;
        r_out[4] = has_days ? std::clamp(static_cast<float>(st.days_limit - st.day + 1) / static_cast<float>(st.days_limit), 0.0f, 1.0f) : 0.0f;
        r_out[5] = std::clamp(static_cast<float>(prop_diff) / 10.0f, -1.0f, 1.0f);
        r_out[6] = static_cast<float>(st.income_base) / 1000.0f;
        r_out[7] = has_ulim ? 1.0f : 0.0f;
        r_out[8] = has_ulim ? std::min(1.0f, static_cast<float>(st.count_units(me)) / static_cast<float>(st.units_limit)) : 0.0f;
        r_out[9] = st.powers_enabled ? 1.0f : 0.0f;

        co_out[0] = static_cast<int32_t>(st.players[me].co);
        co_out[1] = static_cast<int32_t>(st.players[opp].co);
        *phase_out = static_cast<int32_t>(st.phase);

        std::memset(mask_out, 0, ad);
        if (st.game_over) return;

        if (obs_h == MAX_MAP_H && obs_w == MAX_MAP_W) {
            std::memcpy(mask_out, action_mask.data(), ACTION_DIM);
        } else if (st.phase == Phase::BUILD_UNIT) {
            std::memcpy(mask_out, action_mask.data(), NUM_UNITS);
        } else {
            for (int y = 0; y < st.height; ++y) {
                for (int x = 0; x < st.width; ++x) {
                    mask_out[out_idx(y, x)] = action_mask[tile_idx(y, x)];
                }
            }
            for (int k = 0; k < NON_SPATIAL_DIM; ++k) {
                mask_out[ot + k] = action_mask[MAX_TILES + k];
            }
        }
    }

    // Public helper for testing/inspection
    bool can_build_at(int idx, uint8_t p, TerrainType& out_fac_type) const {
        if (st.units_limit > 0 && st.count_units(p) >= st.units_limit) return false;
        if (!st.units[idx].empty() || st.tile_owner[idx] != p) return false;
        const TerrainType t = st.terrain[idx];
        if (t == TerrainType::BASE || t == TerrainType::AIRPORT || t == TerrainType::PORT) {
            out_fac_type = t;
        } else if (t == TerrainType::CITY &&
                   st.players[p].co == COId::HACHI &&
                   st.players[p].power == PowerState::SCOP) {
            out_fac_type = TerrainType::BASE; // Merchant Union builds ground units on cities
        } else {
            return false;
        }
        const auto& ps = st.players[p];
        for (int u = 0; u < NUM_UNITS; ++u) {
            if (UNIT_SPECS[u].build_facility != out_fac_type) continue;
            if (unit_build_cost(static_cast<UnitType>(u), ps.co, ps.power) <= ps.funds) return true;
        }
        return false;
    }

private:
    // Shared AWBW unload legality check:
    //  - Transport tile dst_idx MUST be passable for the passenger's MoveType
    //    (e.g. Lander/Black Boat must be on Shoal/Port/HQ/Lab, T-Copter cannot drop from Sea/Reef,
    //     Cruiser/Carrier can drop air units from Sea/Reef/Port).
    //  - Adjacent drop tile nidx MUST be empty (or vacated actor_idx) and passable for passenger.
    bool scan_unload_actions(int actor_idx, int dst_idx, std::array<uint8_t, ACTION_DIM>* out_mask) const {
        const Unit& u = st.units[actor_idx];
        if (u.empty() || u.cargo_count == 0) return false;
        const auto& ps = st.players[u.owner];
        const int dy = tile_y(dst_idx);
        const int dx = tile_x(dst_idx);
        const bool stayed = (dst_idx == actor_idx);
        bool any = false;

        for (int slot = 0; slot < u.cargo_count; ++slot) {
            const auto& cu = u.cargo[slot];
            const auto& cs = UNIT_SPECS[static_cast<size_t>(cu.type)];
            // AWBW rule: transport must sit on a tile passable by the disembarking passenger
            if (effective_terrain_cost(st.terrain[dst_idx], cs.move_type, st.weather, ps.co, ps.power) == IMPASSABLE) {
                continue;
            }
            const int base = (slot == 0) ? ORD_UNLOAD0_BASE : ORD_UNLOAD1_BASE;
            for (int d = 0; d < 4; ++d) {
                const int ny = dy + DIR_DY[d], nx = dx + DIR_DX[d];
                if (!st.in_bounds(ny, nx)) continue;
                const int nidx = tile_idx(ny, nx);
                const bool free_tile = st.units[nidx].empty() || (nidx == actor_idx && !stayed);
                if (!free_tile) continue;
                const uint8_t mc = effective_terrain_cost(
                    st.terrain[nidx], cs.move_type, st.weather, ps.co, ps.power
                );
                if (mc != IMPASSABLE) {
                    if (out_mask) (*out_mask)[base + d] = 1;
                    any = true;
                }
            }
        }
        return any;
    }

    bool has_any_valid_unload(int actor_idx, int dst_idx) const {
        return scan_unload_actions(actor_idx, dst_idx, nullptr);
    }

    void finish_game(uint8_t winner, VictoryReason reason) {
        st.game_over = true;
        st.winner = winner;
        st.victory_reason = reason;
        unload_only_mode = false;
        boost_unload_ready.fill(0);
        action_mask.fill(0);
    }

    void check_victory_after_action() {
        if (st.game_over) return;
        const bool p0_dead = (st.count_units(0) == 0);
        const bool p1_dead = (st.count_units(1) == 0);
        if (p0_dead && p1_dead) {
            finish_game(OWNER_NEUTRAL, VictoryReason::DAYS_LIMIT_DRAW);
            return;
        }
        if (p1_dead) { finish_game(0, VictoryReason::ROUT); return; }
        if (p0_dead) { finish_game(1, VictoryReason::ROUT); return; }

        if (st.capture_limit > 0) {
            const int c0 = st.count_properties(0, true);
            const int c1 = st.count_properties(1, true);
            if (c0 >= st.capture_limit) { finish_game(0, VictoryReason::CAPTURE_LIMIT); return; }
            if (c1 >= st.capture_limit) { finish_game(1, VictoryReason::CAPTURE_LIMIT); return; }
        }
    }

    void begin_turn(uint8_t p, bool first_turn) {
        st.current_player = p;
        st.phase = Phase::SELECT_ACTOR;
        st.selected_actor = -1;
        st.selected_dest  = -1;
        unload_only_mode = false;
        boost_unload_ready.fill(0);

        // Track whether this is player p's very first turn (Day 1 for both P0 and P1)
        bool is_player_first_turn = first_turn;

        if (!first_turn) {
            if (p == 0) {
                st.day += 1;
                if (st.days_limit > 0 && st.day > st.days_limit) {
                    const int p0_props = st.count_properties(0, false);
                    const int p1_props = st.count_properties(1, false);
                    if (p0_props > p1_props)      finish_game(0, VictoryReason::DAYS_LIMIT_PROPS);
                    else if (p1_props > p0_props) finish_game(1, VictoryReason::DAYS_LIMIT_PROPS);
                    else                          finish_game(OWNER_NEUTRAL, VictoryReason::DAYS_LIMIT_DRAW);
                    return;
                }
            } else if (st.day == 1) {
                // Player 1 on Day 1 has not acted yet -> skip fuel upkeep & repair drain
                is_player_first_turn = true;
            }
            // Clear active CO power & restore caster's weather to base_weather
            st.players[p].power = PowerState::NONE;
            if (st.weather_caster == p) {
                st.weather = st.base_weather;
                st.weather_caster = OWNER_NEUTRAL;
            }
        }

        // Income granted at start of turn
        st.players[p].funds += st.compute_income(p);

        const auto& co_spec = CO_SPECS[static_cast<size_t>(st.players[p].co)];

        if (!is_player_first_turn) {
            // Track units standing on a compatible owned repair property (exempt from daily fuel drain)
            std::array<uint8_t, MAX_TILES> on_repair_prop{};

            // 1. Property repairs & refuels (AWBW: HQ/City/Base for land, Airport for air, Port for sea;
            //    Comm Towers & Labs do NOT repair or resupply)
            for (int y = 0; y < st.height; ++y) {
                for (int x = 0; x < st.width; ++x) {
                    const int i = tile_idx(y, x);
                    Unit& u = st.units[i];
                    if (u.empty() || u.owner != p) continue;

                    const auto& us = UNIT_SPECS[static_cast<size_t>(u.type)];
                    const TerrainType t = st.terrain[i];
                    bool can_repair = false;
                    if (st.tile_owner[i] == p) {
                        if (has_flag(u.type, UF::AIR) && t == TerrainType::AIRPORT) can_repair = true;
                        else if (has_flag(u.type, UF::NAVAL) && t == TerrainType::PORT) can_repair = true;
                        else if (!has_flag(u.type, UF::AIR) && !has_flag(u.type, UF::NAVAL) &&
                                 (t == TerrainType::HQ || t == TerrainType::CITY || t == TerrainType::BASE)) {
                            can_repair = true;
                        }
                    }

                    if (can_repair) {
                        on_repair_prop[i] = 1;
                        u.ammo = us.max_ammo;
                        u.fuel = us.max_fuel;
                        const int cur_vhp = visual_hp(u.hp);
                        if (cur_vhp < 10) {
                            const int max_heal_vhp = (20 + co_spec.repair_hp_bonus) / 10;
                            const int unit_cost = unit_build_cost(u.type, st.players[p].co, PowerState::NONE);
                            const int cost_per_hp = unit_cost / 10;
                            int healed_vhp = 0;
                            for (int h = 0; h < max_heal_vhp && cur_vhp + healed_vhp < 10; ++h) {
                                if (st.players[p].funds >= cost_per_hp) {
                                    st.players[p].funds -= cost_per_hp;
                                    ++healed_vhp;
                                } else {
                                    break;
                                }
                            }
                            if (healed_vhp > 0) {
                                u.hp = static_cast<uint8_t>(std::min(MAX_HP, static_cast<int>(u.hp) + healed_vhp * 10));
                            }
                        }
                    }
                }
            }

            // 2. Auto-supply from APCs, Cruisers & Carriers BEFORE daily fuel upkeep
            //    (AWBW: units adjacent to APC survive on 0 fuel; Carriers & Cruisers resupply ammo/fuel ONLY, no HP repair)
            for (int y = 0; y < st.height; ++y) {
                for (int x = 0; x < st.width; ++x) {
                    const int i = tile_idx(y, x);
                    Unit& u = st.units[i];
                    if (u.empty() || u.owner != p) continue;
                    if (has_flag(u.type, UF::CAN_SUPPLY)) {
                        for (int d = 0; d < 4; ++d) {
                            const int ny = y + DIR_DY[d], nx = x + DIR_DX[d];
                            if (!st.in_bounds(ny, nx)) continue;
                            Unit& adj = st.units[tile_idx(ny, nx)];
                            if (!adj.empty() && adj.owner == p) {
                                const auto& as = UNIT_SPECS[static_cast<size_t>(adj.type)];
                                adj.ammo = as.max_ammo;
                                adj.fuel = as.max_fuel;
                            }
                        }
                    }
                    if ((u.type == UnitType::CARRIER || u.type == UnitType::CRUISER) && u.cargo_count > 0) {
                        for (int k = 0; k < u.cargo_count; ++k) {
                            auto& cu = u.cargo[k];
                            const auto& cs = UNIT_SPECS[static_cast<size_t>(cu.type)];
                            cu.ammo = cs.max_ammo;
                            cu.fuel = cs.max_fuel;
                        }
                    }
                }
            }

            // 3. Daily fuel upkeep for Air & Naval units not on a compatible repair property
            //    (AWBW: both Air and Naval units crash/sink when fuel reaches 0)
            for (int y = 0; y < st.height; ++y) {
                for (int x = 0; x < st.width; ++x) {
                    const int i = tile_idx(y, x);
                    Unit& u = st.units[i];
                    if (u.empty() || u.owner != p || on_repair_prop[i]) continue;

                    const auto& us = UNIT_SPECS[static_cast<size_t>(u.type)];
                    int upkeep = us.fuel_per_day;
                    if (has_flag(u.type, UF::AIR)) {
                        upkeep = std::max(0, upkeep - co_spec.air_fuel_reduction);
                    }
                    if (u.type == UnitType::SUB && u.submerged) {
                        upkeep = 5;
                    }
                    if (upkeep > 0) {
                        if (u.fuel <= upkeep) {
                            if (has_flag(u.type, UF::AIR) || has_flag(u.type, UF::NAVAL)) {
                                u.clear(); // Crash / sink out of fuel
                                continue;
                            }
                            u.fuel = 0;
                        } else {
                            u.fuel = static_cast<uint8_t>(u.fuel - upkeep);
                        }
                    }
                }
            }
        }

        // 4. Reset readiness (respecting Von Bolt stun)
        for (int y = 0; y < st.height; ++y) {
            for (int x = 0; x < st.width; ++x) {
                Unit& u = st.units[tile_idx(y, x)];
                if (!u.empty() && u.owner == p) {
                    if (u.stunned) {
                        u.already_acted = 1;
                        u.stunned = 0;
                    } else {
                        u.already_acted = 0;
                    }
                }
            }
        }

        // Fuel crashes can cause a Rout (skip on first turn so 0-unit build-only start maps don't instant-end)
        if (!is_player_first_turn) {
            check_victory_after_action();
        }
    }

    void rebuild_action_mask() {
        action_mask.fill(0);
        if (st.game_over) return;

        const uint8_t p = st.current_player;

        if (st.phase == Phase::SELECT_ACTOR) {
            for (int y = 0; y < st.height; ++y) {
                for (int x = 0; x < st.width; ++x) {
                    const int i = tile_idx(y, x);
                    const Unit& u = st.units[i];
                    if (!u.empty()) {
                        if (u.owner == p &&
                            (u.already_acted == 0 ||
                             (boost_unload_ready[i] != 0 && u.cargo_count > 0 && has_any_valid_unload(i, i)))) {
                            action_mask[i] = 1;
                        }
                    } else {
                        TerrainType fac;
                        if (can_build_at(i, p, fac)) {
                            action_mask[i] = 1;
                        }
                    }
                }
            }
            if (st.powers_enabled) {
                if (can_activate_power(st, p, false)) action_mask[ACT_COP]  = 1;
                if (can_activate_power(st, p, true))  action_mask[ACT_SCOP] = 1;
            }
            action_mask[ACT_END_TURN] = 1;
        } else if (st.phase == Phase::BUILD_UNIT) {
            TerrainType fac = TerrainType::BASE;
            if (can_build_at(st.selected_actor, p, fac)) {
                const auto& ps = st.players[p];
                for (int u = 0; u < NUM_UNITS; ++u) {
                    if (UNIT_SPECS[u].build_facility != fac) continue;
                    if (unit_build_cost(static_cast<UnitType>(u), ps.co, ps.power) <= ps.funds) {
                        action_mask[u] = 1;
                    }
                }
            }
        } else if (st.phase == Phase::SELECT_DEST) {
            compute_reachable_tiles(st, st.selected_actor, cached_stop, cached_cost);
            // Always allow staying on own tile (essential for locked AWBW units like Black Boat on HQ)
            cached_stop[st.selected_actor] = 1;
            cached_cost[st.selected_actor] = 0;
            for (int y = 0; y < st.height; ++y) {
                for (int x = 0; x < st.width; ++x) {
                    const int i = tile_idx(y, x);
                    if (cached_stop[i]) action_mask[i] = 1;
                }
            }
        } else if (st.phase == Phase::SELECT_ORDER) {
            fill_order_mask();
        } else if (st.phase == Phase::SILO_TARGET) {
            for (int y = 0; y < st.height; ++y) {
                for (int x = 0; x < st.width; ++x) {
                    action_mask[tile_idx(y, x)] = 1;
                }
            }
        }
    }

    void fill_order_mask() {
        const uint8_t p   = st.current_player;
        const uint8_t opp = 1 - p;
        const Unit& u     = st.units[st.selected_actor];
        const int dst     = st.selected_dest;
        const int dy      = tile_y(dst);
        const int dx      = tile_x(dst);
        const auto& ps    = st.players[p];
        const bool stayed = (dst == st.selected_actor);

        // WAIT is always legal on an empty stop tile (or self)
        action_mask[ORD_WAIT] = 1;

        // UNLOAD cargo slot 0 / slot 1 (enforces embark/disembark terrain + HQ Black Boat boosting)
        scan_unload_actions(st.selected_actor, dst, &action_mask);

        // Mid-multi-unload (2nd cargo drop) or post-act boost-unload: only UNLOAD + WAIT are legal
        if (unload_only_mode) {
            return;
        }

        // ATTACK targets (indirects must stay put)
        const bool can_fire = has_flag(u.type, UF::DIRECT) ||
                              (has_flag(u.type, UF::INDIRECT) && stayed);
        if (can_fire) {
            int min_r = 0, max_r = 0;
            effective_range(u.type, ps.co, ps.power, min_r, max_r);
            for (int ty = 0; ty < st.height; ++ty) {
                for (int tx = 0; tx < st.width; ++tx) {
                    const int tidx = tile_idx(ty, tx);
                    const Unit& tgt = st.units[tidx];
                    if (tgt.empty() || tgt.owner != opp) continue;
                    const int dist = std::abs(ty - dy) + std::abs(tx - dx);
                    if (dist < min_r || dist > max_r) continue;
                    bool uses_p = false;
                    if (get_base_damage(u.type, tgt.type, u.ammo, tgt.submerged != 0, uses_p) > 0) {
                        action_mask[tidx] = 1;
                    }
                }
            }
        }

        // CAPTURE
        const TerrainType dt = st.terrain[dst];
        if (has_flag(u.type, UF::CAN_CAPTURE) &&
            TERRAIN_SPECS[static_cast<size_t>(dt)].is_property &&
            st.tile_owner[dst] != p) {
            action_mask[ORD_CAPTURE] = 1;
        }

        // SUPPLY (APC)
        if (has_flag(u.type, UF::CAN_SUPPLY)) {
            for (int d = 0; d < 4; ++d) {
                const int ny = dy + DIR_DY[d], nx = dx + DIR_DX[d];
                if (!st.in_bounds(ny, nx)) continue;
                const Unit& adj = st.units[tile_idx(ny, nx)];
                if (!adj.empty() && adj.owner == p) {
                    action_mask[ORD_SUPPLY] = 1;
                    break;
                }
            }
        }

        // DIVE / SURFACE (Sub)
        if (has_flag(u.type, UF::CAN_SUBMERGE)) {
            action_mask[ORD_DIVE_TOGGLE] = 1;
        }

        // SILO launch (Infantry / Mech on unused Silo)
        if (has_flag(u.type, UF::CAN_CAPTURE) &&
            dt == TerrainType::SILO && st.silo_used[dst] == 0) {
            action_mask[ORD_LAUNCH_SILO] = 1;
        }

        // BLACK BOAT REPAIR adjacent friendly unit (1 HP + free ammo/fuel refill)
        if (has_flag(u.type, UF::CAN_REPAIR)) {
            for (int d = 0; d < 4; ++d) {
                const int ny = dy + DIR_DY[d], nx = dx + DIR_DX[d];
                if (!st.in_bounds(ny, nx)) continue;
                const int nidx = tile_idx(ny, nx);
                if (nidx == st.selected_actor) continue;
                const Unit& adj = st.units[nidx];
                if (adj.empty() || adj.owner != p) continue;
                const auto& as = UNIT_SPECS[static_cast<size_t>(adj.type)];
                if (visual_hp(adj.hp) < 10 || adj.fuel < as.max_fuel || adj.ammo < as.max_ammo) {
                    action_mask[ORD_REPAIR_BASE + d] = 1;
                }
            }
        }
    }

    void exec_phase_select_actor(int action) {
        const uint8_t p = st.current_player;
        if (action == ACT_COP) {
            activate_power(st, p, false);
            return;
        }
        if (action == ACT_SCOP) {
            activate_power(st, p, true);
            return;
        }
        if (action == ACT_END_TURN) {
            begin_turn(1 - p, false);
            return;
        }
        st.selected_actor = action;
        if (!st.units[action].empty()) {
            if (st.units[action].already_acted != 0 && boost_unload_ready[action] != 0) {
                // Post-act transport boost-unload: cannot move/attack/repair, go straight to UNLOAD/WAIT
                st.selected_dest = action;
                unload_only_mode = true;
                st.phase = Phase::SELECT_ORDER;
            } else {
                unload_only_mode = false;
                st.phase = Phase::SELECT_DEST;
            }
        } else {
            unload_only_mode = false;
            st.phase = Phase::BUILD_UNIT;
        }
    }

    void exec_phase_build_unit(int action) {
        const uint8_t p = st.current_player;
        const UnitType ut = static_cast<UnitType>(action);
        const int cost = unit_build_cost(ut, st.players[p].co, st.players[p].power);
        st.players[p].funds -= cost;
        // Newly built units cannot act on the turn they are built
        st.units[st.selected_actor] = GameState::spawn_unit(ut, p, MAX_HP, true);
        st.selected_actor = -1;
        st.phase = Phase::SELECT_ACTOR;
    }

    void exec_phase_select_dest(int dst) {
        const int src = st.selected_actor;
        Unit mover = st.units[src];
        const uint8_t fuel_spent = cached_cost[dst];
        mover.fuel = (mover.fuel > fuel_spent) ? static_cast<uint8_t>(mover.fuel - fuel_spent) : 0;

        if (dst != src && !st.units[dst].empty()) {
            // Immediate LOAD or JOIN onto friendly unit
            Unit& target = st.units[dst];
            st.capture_progress[src] = 0;
            if (can_load_into(mover, target)) {
                target.cargo[target.cargo_count++] = CargoUnit{
                    mover.type, mover.hp, mover.ammo, mover.fuel
                };
                // AWBW free-action boosting: even an already-acted transport can unload freshly loaded cargo
                if (target.already_acted != 0) {
                    boost_unload_ready[dst] = 1;
                }
                st.units[src].clear();
            } else {
                // AWBW JOIN (preserves st.capture_progress[dst] for join-capping!)
                // Uses visual HP addition (e.g. 5HP + 5HP = 10HP) and day-to-day cost for excess HP refund
                const auto& sp = UNIT_SPECS[static_cast<size_t>(mover.type)];
                const int sum_vhp = visual_hp(mover.hp) + visual_hp(target.hp);
                if (sum_vhp > 10) {
                    const int unit_cost = unit_build_cost(mover.type, st.players[mover.owner].co, PowerState::NONE);
                    st.players[mover.owner].funds += (unit_cost * (sum_vhp - 10)) / 10;
                }
                target.hp   = static_cast<uint8_t>(std::min(MAX_HP, sum_vhp * 10));
                target.ammo = static_cast<uint8_t>(std::min<int>(sp.max_ammo, mover.ammo + target.ammo));
                target.fuel = static_cast<uint8_t>(std::min<int>(sp.max_fuel, mover.fuel + target.fuel));
                target.already_acted = 1;
                st.units[src].clear();
            }
            st.selected_actor = -1;
            st.selected_dest  = -1;
            st.phase = Phase::SELECT_ACTOR;
            return;
        }

        // Check if WAIT is the only legal order at dst -> auto-commit to skip redundant step
        st.selected_dest = dst;
        action_mask.fill(0);
        fill_order_mask();
        int order_count = 0;
        for (int y = 0; y < st.height; ++y) {
            for (int x = 0; x < st.width; ++x) {
                order_count += action_mask[tile_idx(y, x)];
            }
        }
        for (int k = 0; k < NON_SPATIAL_DIM; ++k) {
            order_count += action_mask[MAX_TILES + k];
        }

        if (order_count == 1 && action_mask[ORD_WAIT] == 1) {
            commit_move(src, dst);
            st.capture_progress[dst] = 0;
            st.units[dst].already_acted = 1;
            st.selected_actor = -1;
            st.selected_dest  = -1;
            st.phase = Phase::SELECT_ACTOR;
            return;
        }

        st.phase = Phase::SELECT_ORDER;
    }

    void commit_move(int src, int dst) {
        if (dst == src) return;
        const uint8_t fuel_spent = cached_cost[dst];
        Unit u = st.units[src];
        u.fuel = (u.fuel > fuel_spent) ? static_cast<uint8_t>(u.fuel - fuel_spent) : 0;
        st.units[dst] = u;
        st.units[src].clear();
        st.capture_progress[src] = 0;
    }

    void exec_phase_select_order(int action) {
        const int src = st.selected_actor;
        const int dst = st.selected_dest;
        const uint8_t p = st.current_player;

        if (action == ORD_LAUNCH_SILO) {
            commit_move(src, dst);
            st.capture_progress[dst] = 0;
            unload_only_mode = false;
            st.phase = Phase::SILO_TARGET;
            return;
        }

        if (!unload_only_mode) {
            commit_move(src, dst);
        }
        Unit& u = st.units[dst];
        u.already_acted = 1;

        const bool is_unload0 = (action >= ORD_UNLOAD0_BASE && action < ORD_UNLOAD0_BASE + 4);
        const bool is_unload1 = (action >= ORD_UNLOAD1_BASE && action < ORD_UNLOAD1_BASE + 4);

        if (is_unload0 || is_unload1) {
            st.capture_progress[dst] = 0;
            const int slot = is_unload0 ? 0 : 1;
            const int dir  = is_unload0 ? (action - ORD_UNLOAD0_BASE) : (action - ORD_UNLOAD1_BASE);
            unload_cargo(u, dst, slot, dir);

            // AWBW 2-cargo multi-unload: if a 2nd unit remains and a valid adjacent drop tile exists,
            // stay in SELECT_ORDER (unload_only_mode) so the transport can drop the 2nd unit or WAIT.
            if (u.cargo_count > 0 && has_any_valid_unload(dst, dst)) {
                st.selected_actor = dst;
                st.selected_dest  = dst;
                unload_only_mode  = true;
                st.phase          = Phase::SELECT_ORDER;
                check_victory_after_action();
                return;
            }

            boost_unload_ready[dst] = 0;
            unload_only_mode        = false;
            st.selected_actor       = -1;
            st.selected_dest        = -1;
            st.phase                = Phase::SELECT_ACTOR;
            check_victory_after_action();
            return;
        }

        if (action < MAX_TILES) {
            st.capture_progress[dst] = 0;
            resolve_combat(dst, action);
        } else if (action >= ORD_REPAIR_BASE && action < ORD_REPAIR_BASE + 4) {
            // AWBW Black Boat Repair: refills ammo & fuel for free; if visual_hp < 10 and affordable, heals 1 HP for 10% D2D cost
            st.capture_progress[dst] = 0;
            const int dir = action - ORD_REPAIR_BASE;
            const int tidx = tile_idx(tile_y(dst) + DIR_DY[dir], tile_x(dst) + DIR_DX[dir]);
            Unit& adj = st.units[tidx];
            const auto& as = UNIT_SPECS[static_cast<size_t>(adj.type)];
            adj.ammo = as.max_ammo;
            adj.fuel = as.max_fuel;
            if (visual_hp(adj.hp) < 10) {
                const int cost_per_hp = unit_build_cost(adj.type, st.players[p].co, PowerState::NONE) / 10;
                if (st.players[p].funds >= cost_per_hp) {
                    st.players[p].funds -= cost_per_hp;
                    adj.hp = static_cast<uint8_t>(std::min(MAX_HP, static_cast<int>(adj.hp) + 10));
                }
            }
        } else if (action == ORD_WAIT) {
            st.capture_progress[dst] = 0;
        } else if (action == ORD_CAPTURE) {
            resolve_capture(dst, u);
        } else if (action == ORD_SUPPLY) {
            st.capture_progress[dst] = 0;
            const int dy = tile_y(dst), dx = tile_x(dst);
            for (int d = 0; d < 4; ++d) {
                const int ny = dy + DIR_DY[d], nx = dx + DIR_DX[d];
                if (!st.in_bounds(ny, nx)) continue;
                Unit& adj = st.units[tile_idx(ny, nx)];
                if (!adj.empty() && adj.owner == p) {
                    const auto& as = UNIT_SPECS[static_cast<size_t>(adj.type)];
                    adj.ammo = as.max_ammo;
                    adj.fuel = as.max_fuel;
                }
            }
        } else if (action == ORD_DIVE_TOGGLE) {
            st.capture_progress[dst] = 0;
            u.submerged = u.submerged ? 0 : 1;
        }

        boost_unload_ready[dst] = 0;
        unload_only_mode        = false;
        st.selected_actor       = -1;
        st.selected_dest        = -1;
        st.phase                = Phase::SELECT_ACTOR;
        check_victory_after_action();
    }

    void exec_phase_silo_target(int target_idx) {
        const int dst = st.selected_dest;
        st.silo_used[dst] = 1;
        st.units[dst].already_acted = 1;

        const int ty = tile_y(target_idx);
        const int tx = tile_x(target_idx);
        // Silo hits ALL units (friendly fire enabled) in Manhattan diamond radius 2, 3 HP dmg, min 1
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                if (std::abs(dy) + std::abs(dx) > 2) continue;
                const int ny = ty + dy, nx = tx + dx;
                if (!st.in_bounds(ny, nx)) continue;
                Unit& u = st.units[tile_idx(ny, nx)];
                if (!u.empty()) {
                    u.hp = static_cast<uint8_t>(std::max(1, static_cast<int>(u.hp) - 30));
                }
            }
        }
        st.selected_actor = -1;
        st.selected_dest  = -1;
        st.phase = Phase::SELECT_ACTOR;
    }

    void unload_cargo(Unit& transport, int dst, int slot, int dir) {
        const CargoUnit cu = transport.cargo[slot];
        if (slot == 0 && transport.cargo_count == 2) {
            transport.cargo[0] = transport.cargo[1];
        }
        transport.cargo_count -= 1;

        const int ny = tile_y(dst) + DIR_DY[dir];
        const int nx = tile_x(dst) + DIR_DX[dir];
        Unit placed;
        placed.type          = cu.type;
        placed.owner         = transport.owner;
        placed.hp            = cu.hp;
        placed.ammo          = cu.ammo;
        placed.fuel          = cu.fuel;
        placed.already_acted = 1; // Unloaded units cannot act same turn
        st.units[tile_idx(ny, nx)] = placed;
    }

    void charge_meter_from_damage(uint8_t attacker, uint8_t defender, UnitType def_type, int dmg_hp) {
        if (dmg_hp <= 0) return;
        const int def_cost = UNIT_SPECS[static_cast<size_t>(def_type)].cost;
        const int value_lost = (def_cost * dmg_hp) / 100;
        if (st.players[defender].power == PowerState::NONE) {
            st.players[defender].power_meter_funds += value_lost;
        }
        if (st.players[attacker].power == PowerState::NONE) {
            st.players[attacker].power_meter_funds += value_lost / 2;
        }
    }

    void resolve_strike(int atk_idx, int def_idx, bool is_counter) {
        Unit& atk = st.units[atk_idx];
        Unit& def = st.units[def_idx];
        if (atk.empty() || def.empty()) return;

        const PlayerContext atk_ctx = st.make_player_ctx(atk.owner);
        const PlayerContext def_ctx = st.make_player_ctx(def.owner);
        bool uses_primary = false;
        const int dmg_pct = compute_damage_pct(
            atk.type, atk.hp, atk.ammo, st.terrain[atk_idx], atk_ctx,
            def.type, def.hp, def.submerged != 0, st.terrain[def_idx], def_ctx,
            st.weather, is_counter, uses_primary
        );
        if (uses_primary && atk.ammo > 0) atk.ammo -= 1;

        const int old_hp = def.hp;
        const int new_hp = std::max(0, old_hp - dmg_pct);
        const int actual_dmg = old_hp - new_hp;
        def.hp = static_cast<uint8_t>(new_hp);

        charge_meter_from_damage(atk.owner, def.owner, def.type, actual_dmg);

        // Sasha SCOP (War Bonds): earn 50% of damage value dealt
        if (atk_ctx.co == COId::SASHA && atk_ctx.power == PowerState::SCOP && actual_dmg > 0) {
            const int def_cost = UNIT_SPECS[static_cast<size_t>(def.type)].cost;
            st.players[atk.owner].funds += (def_cost * actual_dmg) / 200;
        }

        if (def.hp == 0) {
            def.clear();
            st.capture_progress[def_idx] = 0;
        }
    }

    void resolve_combat(int atk_idx, int def_idx) {
        const Unit& atk = st.units[atk_idx];
        const Unit& def = st.units[def_idx];
        const int dist = manhattan(atk_idx, def_idx);
        const bool is_direct = (dist == 1);

        bool can_counter = false;
        if (is_direct && has_flag(def.type, UF::DIRECT)) {
            bool dummy = false;
            can_counter = (get_base_damage(def.type, atk.type, def.ammo, atk.submerged != 0, dummy) > 0);
        }

        const bool sonja_first = can_counter &&
            st.players[def.owner].co == COId::SONJA &&
            st.players[def.owner].power == PowerState::SCOP;

        if (sonja_first) {
            resolve_strike(def_idx, atk_idx, true);
            if (!st.units[atk_idx].empty()) {
                resolve_strike(atk_idx, def_idx, false);
            }
        } else {
            resolve_strike(atk_idx, def_idx, false);
            if (can_counter && !st.units[def_idx].empty()) {
                resolve_strike(def_idx, atk_idx, true);
            }
        }
    }

    void resolve_capture(int idx, const Unit& u) {
        const uint8_t p   = u.owner;
        const uint8_t opp = 1 - p;
        const auto& ps    = st.players[p];
        const int add = capture_power(u.hp, ps.co, ps.power);
        st.capture_progress[idx] = static_cast<uint8_t>(std::min(20, static_cast<int>(st.capture_progress[idx]) + add));

        if (st.capture_progress[idx] >= 20) {
            const TerrainType t = st.terrain[idx];
            st.tile_owner[idx] = p;
            st.capture_progress[idx] = 0;

            if (t == TerrainType::HQ) {
                finish_game(p, VictoryReason::HQ_CAPTURE);
                return;
            }
            if (!st.map_has_hq && t == TerrainType::LAB &&
                st.players[opp].initial_labs > 0 && st.count_labs(opp) == 0) {
                finish_game(p, VictoryReason::LAB_LOSS);
                return;
            }
            if (st.capture_limit > 0 && st.count_properties(p, true) >= st.capture_limit) {
                finish_game(p, VictoryReason::CAPTURE_LIMIT);
                return;
            }
        }
    }
};

// OpenMP-parallel vectorized batch of environments with runtime (obs_h, obs_w) canvas
class VecEnv {
public:
    std::vector<AdvanceWarsEnv> envs;
    int num_envs = 0;
    int num_threads = 1;
    int obs_h = MAX_MAP_H;
    int obs_w = MAX_MAP_W;

    VecEnv(int n, int threads = 4, int h = MAX_MAP_H, int w = MAX_MAP_W)
        : envs(n), num_envs(n), num_threads(threads) {
        set_obs_shape(h, w);
    }

    int obs_tiles() const { return obs_h * obs_w; }
    int obs_action_dim() const { return obs_h * obs_w + NON_SPATIAL_DIM; }

    void set_obs_shape(int h, int w) {
        if (h <= 0 || w <= 0 || h > MAX_MAP_H || w > MAX_MAP_W) {
            throw std::runtime_error("VecEnv obs_shape out of bounds for MAX_MAP_H x MAX_MAP_W");
        }
        if (h * w < NUM_UNITS) {
            throw std::runtime_error("VecEnv obs_h * obs_w must be >= NUM_UNITS (22)");
        }
        obs_h = h;
        obs_w = w;
        for (auto& e : envs) {
            e.set_obs_shape(h, w);
        }
    }

    void reset_env(int i, const MapData& map, int co0, int co1, const EnvConfig& cfg) {
        envs[i].reset(map, static_cast<COId>(co0), static_cast<COId>(co1), cfg, false);
    }

    void step_batch(
        const int32_t* actions,
        float* rewards_p0,
        float* rewards_acting,
        uint8_t* dones,
        uint8_t* acting_players,
        uint8_t* winners,
        uint8_t* reasons
    ) {
#ifdef _OPENMP
        #pragma omp parallel for num_threads(num_threads) schedule(static) if(num_envs >= 8)
#endif
        for (int i = 0; i < num_envs; ++i) {
            if (envs[i].st.game_over) {
                rewards_p0[i]     = 0.0f;
                rewards_acting[i] = 0.0f;
                dones[i]          = 1;
                acting_players[i] = envs[i].st.current_player;
                winners[i]        = envs[i].st.winner;
                reasons[i]        = static_cast<uint8_t>(envs[i].st.victory_reason);
                continue;
            }
            StepResult r = envs[i].step(actions[i]);
            rewards_p0[i]     = r.reward_p0;
            rewards_acting[i] = r.reward_acting;
            dones[i]          = r.done ? 1 : 0;
            acting_players[i] = r.acting_player;
            winners[i]        = envs[i].st.winner;
            reasons[i]        = static_cast<uint8_t>(r.reason);
        }
    }

    void observe_batch(
        float* obs,         // [N, 62, obs_h, obs_w]
        float* global_feat, // [N, 58]
        int32_t* co_ids,    // [N, 2]
        int32_t* phases,    // [N]
        uint8_t* masks,     // [N, obs_h * obs_w + 17]
        uint8_t* cur_player // [N]
    ) const {
        const size_t obs_stride  = static_cast<size_t>(OBS_CHANNELS) * obs_tiles();
        const size_t mask_stride = static_cast<size_t>(obs_action_dim());
#ifdef _OPENMP
        #pragma omp parallel for num_threads(num_threads) schedule(static) if(num_envs >= 8)
#endif
        for (int i = 0; i < num_envs; ++i) {
            envs[i].write_observation(
                obs + i * obs_stride,
                global_feat + i * GLOBAL_FEAT_DIM,
                co_ids + i * 2,
                phases + i,
                masks + i * mask_stride
            );
            cur_player[i] = envs[i].st.current_player;
        }
    }
};

} // namespace aw
