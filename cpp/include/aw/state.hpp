#pragma once

#include "constants.hpp"
#include "co_specs.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace aw {

constexpr int MAX_TILES       = MAX_MAP_H * MAX_MAP_W; // 400
constexpr int ACTION_DIM      = 417;
constexpr int OBS_CHANNELS    = 62;
constexpr int GLOBAL_FEAT_DIM = CO_FEAT_DIM * 2;       // 48 (me + enemy)

// Owner encoding for tiles/units
constexpr uint8_t OWNER_NEUTRAL = 2;

// Unified micro-step phases
enum class Phase : uint8_t {
    SELECT_ACTOR = 0, // 0..399 tile, 400 COP, 401 SCOP, 402 END_TURN
    BUILD_UNIT   = 1, // 0..21 UnitType
    SELECT_DEST  = 2, // 0..399 destination tile (auto-resolves LOAD / JOIN / lone WAIT)
    SELECT_ORDER = 3, // 0..399 ATTACK, 400..403 UNLOAD0, 404..407 UNLOAD1, 408..411 REPAIR,
                      // 412 WAIT, 413 CAPTURE, 414 SUPPLY, 415 DIVE_TOGGLE, 416 LAUNCH_SILO
    SILO_TARGET  = 4  // 0..399 silo impact center
};

// Action IDs
constexpr int ACT_COP          = 400;
constexpr int ACT_SCOP         = 401;
constexpr int ACT_END_TURN     = 402;

constexpr int ORD_UNLOAD0_BASE = 400; // +dir (N=0, S=1, E=2, W=3)
constexpr int ORD_UNLOAD1_BASE = 404; // +dir
constexpr int ORD_REPAIR_BASE  = 408; // +dir
constexpr int ORD_WAIT         = 412;
constexpr int ORD_CAPTURE      = 413;
constexpr int ORD_SUPPLY       = 414;
constexpr int ORD_DIVE_TOGGLE  = 415;
constexpr int ORD_LAUNCH_SILO  = 416;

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
    std::vector<MapUnitSpawn> initial_units;

    MapData() {
        terrain.fill(TerrainType::PLAIN);
        owner.fill(OWNER_NEUTRAL);
    }

    void set_tile(int y, int x, TerrainType t, uint8_t own = OWNER_NEUTRAL) {
        const int i = tile_idx(y, x);
        terrain[i] = t;
        owner[i]   = own;
    }

    void add_unit(int y, int x, uint8_t own, UnitType u, uint8_t hp = 100) {
        initial_units.push_back({y, x, own, u, hp});
    }
};

struct EnvConfig {
    int days_limit    = 40;    // 0 = disabled
    int capture_limit = 0;     // 0 = disabled (excludes CommTower & Lab)
    int income_base   = 1000;
    float w_income    = 0.05f; // Dense zero-sum shaping weights
    float w_army      = 0.005f;
    float w_cap       = 0.02f;
    float draw_reward = -0.1f; // Small penalty discourages passive stalemates
};

struct GameState {
    int height = 0;
    int width  = 0;
    int day    = 1;
    int days_limit    = 40;
    int capture_limit = 0;
    int income_base   = 1000;
    uint8_t current_player = 0;
    uint8_t weather_caster = OWNER_NEUTRAL; // Clears weather at caster's next turn start
    Weather weather        = Weather::CLEAR;
    bool map_has_hq        = false;
    bool game_over         = false;
    uint8_t winner         = OWNER_NEUTRAL; // 0, 1, or OWNER_NEUTRAL for draw
    VictoryReason victory_reason = VictoryReason::NONE;

    // Micro-step state
    Phase phase        = Phase::SELECT_ACTOR;
    int selected_actor = -1; // Tile index in [0..399]
    int selected_dest  = -1; // Tile index in [0..399]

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