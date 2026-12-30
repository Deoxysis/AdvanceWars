#pragma once

#include "constants.hpp"
#include "co_specs.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace aw {

constexpr int MAX_TILES       = MAX_MAP_H * MAX_MAP_W; // 1296 at 36x36 ceiling
constexpr int NON_SPATIAL_DIM = 17;
constexpr int ACTION_DIM      = MAX_TILES + NON_SPATIAL_DIM;
constexpr int OBS_CHANNELS    = 62;
constexpr int RULES_FEAT_DIM  = 10;                    // Dynamic match settings visible to FiLM
constexpr int GLOBAL_FEAT_DIM = CO_FEAT_DIM * 2 + RULES_FEAT_DIM; // 58 (me + opp + rules)

// Owner encoding for tiles/units
constexpr uint8_t OWNER_NEUTRAL = 2;

// Unified micro-step phases (runtime canvas uses obs_h * obs_w + OFF_*)
enum class Phase : uint8_t {
    SELECT_ACTOR = 0, // 0..T-1 tile, T+0 COP, T+1 SCOP, T+2 END_TURN
    BUILD_UNIT   = 1, // 0..21 UnitType
    SELECT_DEST  = 2, // 0..T-1 destination tile (auto-resolves LOAD / JOIN / lone WAIT)
    SELECT_ORDER = 3, // 0..T-1 ATTACK, T+0..3 UNLOAD0, T+4..7 UNLOAD1, T+8..11 REPAIR,
                      // T+12 WAIT, T+13 CAPTURE, T+14 SUPPLY, T+15 DIVE_TOGGLE, T+16 LAUNCH_SILO
    SILO_TARGET  = 4  // 0..T-1 silo impact center
};

// Canvas-relative non-spatial offsets (action = obs_h * obs_w + OFF_*)
constexpr int OFF_COP          = 0;
constexpr int OFF_SCOP         = 1;
constexpr int OFF_END_TURN     = 2;

constexpr int OFF_UNLOAD0_BASE = 0;  // +dir (N=0, S=1, E=2, W=3)
constexpr int OFF_UNLOAD1_BASE = 4;  // +dir
constexpr int OFF_REPAIR_BASE  = 8;  // +dir
constexpr int OFF_WAIT         = 12;
constexpr int OFF_CAPTURE      = 13;
constexpr int OFF_SUPPLY       = 14;
constexpr int OFF_DIVE_TOGGLE  = 15;
constexpr int OFF_LAUNCH_SILO  = 16;

// Internal max-canvas action IDs (always derived from MAX_TILES)
constexpr int ACT_COP          = MAX_TILES + OFF_COP;
constexpr int ACT_SCOP         = MAX_TILES + OFF_SCOP;
constexpr int ACT_END_TURN     = MAX_TILES + OFF_END_TURN;

constexpr int ORD_UNLOAD0_BASE = MAX_TILES + OFF_UNLOAD0_BASE;
constexpr int ORD_UNLOAD1_BASE = MAX_TILES + OFF_UNLOAD1_BASE;
constexpr int ORD_REPAIR_BASE  = MAX_TILES + OFF_REPAIR_BASE;
constexpr int ORD_WAIT         = MAX_TILES + OFF_WAIT;
constexpr int ORD_CAPTURE      = MAX_TILES + OFF_CAPTURE;
constexpr int ORD_SUPPLY       = MAX_TILES + OFF_SUPPLY;
constexpr int ORD_DIVE_TOGGLE  = MAX_TILES + OFF_DIVE_TOGGLE;
constexpr int ORD_LAUNCH_SILO  = MAX_TILES + OFF_LAUNCH_SILO;

constexpr int DIR_DY[4] = {-1, 1, 0, 0}; // N, S, E, W
constexpr int DIR_DX[4] = { 0, 0, 1,-1};

constexpr int tile_idx(int y, int x) { return y * MAX_MAP_W + x; }
constexpr int tile_y(int idx) { return idx / MAX_MAP_W; }
constexpr int tile_x(int idx) { return idx % MAX_MAP_W; }

struct CargoUnit {
    UnitType type = UnitType::NONE;
    uint8_t hp    = 0;
    uint8_t ammo  = 0;
    uint8_t fuel  = 0;
};

struct Unit {
    UnitType type         = UnitType::NONE;
    uint8_t owner         = OWNER_NEUTRAL;
    uint8_t hp            = 0; // Internal [1..100]
    uint8_t ammo          = 0;
    uint8_t fuel          = 0;
    uint8_t already_acted = 0;
    uint8_t submerged     = 0;
    uint8_t stunned       = 0; // Set by Von Bolt Ex Machina; blocks next turn
    uint8_t cargo_count   = 0;
    CargoUnit cargo[2]{};

    bool empty() const { return type == UnitType::NONE; }
    void clear() { *this = Unit{}; }
};

struct PlayerState {
    COId co               = COId::ANDY;
    PowerState power      = PowerState::NONE;
    int funds             = 0;
    int power_meter_funds = 0;
    int powers_used       = 0;
    int initial_labs      = 0;
    bool draw_offered     = false;
};

struct MapUnitSpawn {
    int y = 0;
    int x = 0;
    uint8_t owner = 0;
    UnitType type = UnitType::INFANTRY;
    uint8_t hp = 100;
};

struct MapData {
    std::string name;
    int height = 0;
    int width  = 0;
    int initial_funds = 0;
    std::array<TerrainType, MAX_TILES> terrain{};
    std::array<uint8_t, MAX_TILES> owner{};
    std::array<uint8_t, MAX_TILES> initial_silo_used{}; // 1 for AWBW empty silos (tile ID 112)
    std::vector<MapUnitSpawn> initial_units;

    MapData() {
        terrain.fill(TerrainType::PLAIN);
        owner.fill(OWNER_NEUTRAL);
        initial_silo_used.fill(0);
    }

    void set_tile(int y, int x, TerrainType t, uint8_t own = OWNER_NEUTRAL) {
        const int i = tile_idx(y, x);
        terrain[i] = t;
        owner[i]   = own;
    }

    void set_silo_used(int y, int x, bool used = true) {
        initial_silo_used[tile_idx(y, x)] = used ? 1 : 0;
    }

    void add_unit(int y, int x, uint8_t own, UnitType u, uint8_t hp = 100) {
        initial_units.push_back({y, x, own, u, hp});
    }
};

struct EnvConfig {
    int days_limit     = 40;    // 0 = disabled
    int capture_limit  = 0;     // 0 = disabled (excludes CommTower & Lab)
    int income_base    = 1000;  // Funds per income-generating property
    int starting_funds = -1;    // < 0 = use map.initial_funds; >= 0 overrides for custom matches
    int units_limit    = 0;     // 0 = unlimited; > 0 caps active units per player
    bool powers_enabled = true; // Allow CO Power / Super CO Power activation
    Weather base_weather = Weather::CLEAR; // Default/starting weather
    float w_income     = 0.05f; // Dense zero-sum shaping weights
    float w_army       = 0.005f;
    float w_cap        = 0.02f;
    float draw_reward  = -0.1f; // Small penalty discourages passive stalemates
};

struct GameState {
    int height = 0;
    int width  = 0;
    int day    = 1;
    int days_limit    = 40;
    int capture_limit = 0;
    int income_base   = 1000;
    int units_limit   = 0;
    bool powers_enabled = true;
    uint8_t current_player = 0;
    uint8_t weather_caster = OWNER_NEUTRAL; // Restores base_weather at caster's next turn start
    Weather base_weather   = Weather::CLEAR;
    Weather weather        = Weather::CLEAR;
    bool map_has_hq        = false;
    bool game_over         = false;
    uint8_t winner         = OWNER_NEUTRAL; // 0, 1, or OWNER_NEUTRAL for draw
    VictoryReason victory_reason = VictoryReason::NONE;

    // Micro-step state
    Phase phase        = Phase::SELECT_ACTOR;
    int selected_actor = -1; // Internal tile index in [0..MAX_TILES-1]
    int selected_dest  = -1; // Internal tile index in [0..MAX_TILES-1]

    PlayerState players[NUM_PLAYERS];

    std::array<TerrainType, MAX_TILES> terrain{};
    std::array<uint8_t, MAX_TILES> tile_owner{};
    std::array<uint8_t, MAX_TILES> capture_progress{};
    std::array<uint8_t, MAX_TILES> silo_used{};
    std::array<Unit, MAX_TILES> units{};

    bool in_bounds(int y, int x) const {
        return y >= 0 && y < height && x >= 0 && x < width;
    }

    int count_comm_towers(uint8_t p) const {
        int c = 0;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const int i = tile_idx(y, x);
                if (terrain[i] == TerrainType::COMM_TOWER && tile_owner[i] == p) ++c;
            }
        }
        return c;
    }

    int count_properties(uint8_t p, bool cap_limit_only = false) const {
        int c = 0;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const int i = tile_idx(y, x);
                if (tile_owner[i] != p) continue;
                const auto& ts = TERRAIN_SPECS[static_cast<size_t>(terrain[i])];
                if (cap_limit_only ? ts.is_cap_limit_prop : ts.is_property) ++c;
            }
        }
        return c;
    }

    int count_income_props(uint8_t p) const {
        int c = 0;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const int i = tile_idx(y, x);
                if (tile_owner[i] == p && TERRAIN_SPECS[static_cast<size_t>(terrain[i])].generates_income) {
                    ++c;
                }
            }
        }
        return c;
    }

    int count_labs(uint8_t p) const {
        int c = 0;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const int i = tile_idx(y, x);
                if (terrain[i] == TerrainType::LAB && tile_owner[i] == p) ++c;
            }
        }
        return c;
    }

    int count_units(uint8_t p) const {
        int c = 0;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const Unit& u = units[tile_idx(y, x)];
                if (!u.empty() && u.owner == p) ++c;
            }
        }
        return c;
    }

    int compute_income(uint8_t p) const {
        const auto& spec = CO_SPECS[static_cast<size_t>(players[p].co)];
        return count_income_props(p) * (income_base + spec.income_bonus_per_prop);
    }

    PlayerContext make_player_ctx(uint8_t p) const {
        return PlayerContext{
            players[p].co,
            players[p].power,
            players[p].funds,
            count_comm_towers(p),
            count_properties(p, false)
        };
    }

    static Unit spawn_unit(UnitType ut, uint8_t own, uint8_t hp = 100, bool acted = false) {
        const auto& spec = UNIT_SPECS[static_cast<size_t>(ut)];
        Unit u;
        u.type          = ut;
        u.owner         = own;
        u.hp            = hp;
        u.ammo          = spec.max_ammo;
        u.fuel          = spec.max_fuel;
        u.already_acted = acted ? 1 : 0;
        return u;
    }
};

} // namespace aw