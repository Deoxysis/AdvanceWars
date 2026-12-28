#include "aw/constants.hpp"
#include "aw/damage_table.hpp"
#include "aw/co_specs.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

using namespace aw;

int main() {
    // 1. Roster & enum integrity
    static_assert(NUM_UNITS == 22, "Must have exactly 22 units");
    static_assert(NUM_COS == 28, "Must have exactly 28 COs");
    static_assert(NUM_TERRAINS == 18, "Must have 18 terrain types");

    // 2. Verify weapon selection (Tank vs Infantry uses MG=75, saves ammo)
    bool primary = true;
    int dmg = get_base_damage(UnitType::TANK, UnitType::INFANTRY, 9, false, primary);
    assert(dmg == 75 && !primary);

    // Tank vs Tank uses Cannon=55 with ammo, falls back to MG=6 at 0 ammo
    dmg = get_base_damage(UnitType::TANK, UnitType::TANK, 9, false, primary);
    assert(dmg == 55 && primary);
    dmg = get_base_damage(UnitType::TANK, UnitType::TANK, 0, false, primary);
    assert(dmg == 6 && !primary);

    // Submerged Sub can only be hit by Cruiser or Sub
    assert(get_base_damage(UnitType::BATTLESHIP, UnitType::SUB, 9, true, primary) == 0);
    assert(get_base_damage(UnitType::CRUISER,    UnitType::SUB, 9, true, primary) == 90 && primary);
    assert(get_base_damage(UnitType::SUB,        UnitType::SUB, 6, true, primary) == 55 && primary);

    // 3. Deterministic averaged-luck AWBW combat benchmarks
    PlayerContext andy{COId::ANDY, PowerState::NONE, 0, 0, 0};

    // Andy 10HP Tank vs Andy 10HP Infantry on Plain (1*): (75 + 4.5) * 0.9 = 71.55 -> 71%
    int d1 = compute_damage_pct(
        UnitType::TANK, 100, 9, TerrainType::PLAIN, andy,
        UnitType::INFANTRY, 100, false, TerrainType::PLAIN, andy,
        Weather::CLEAR, false, primary
    );
    assert(d1 == 71 && !primary);

    // Andy 10HP Tank vs Andy 10HP Tank on Wood (2*): (55 + 4.5) * 0.8 = 47.6 -> 47%
    int d2 = compute_damage_pct(
        UnitType::TANK, 100, 9, TerrainType::PLAIN, andy,
        UnitType::TANK, 100, false, TerrainType::WOOD, andy,
        Weather::CLEAR, false, primary
    );
    assert(d2 == 47 && primary);

    // Kanbei D2D (130/130) Tank vs Andy Tank on Plain: (55*1.3 + 4.5) * 0.9 = 68.4 -> 68%
    PlayerContext kanbei{COId::KANBEI, PowerState::NONE, 0, 0, 0};
    int d3 = compute_damage_pct(
        UnitType::TANK, 100, 9, TerrainType::PLAIN, kanbei,
        UnitType::TANK, 100, false, TerrainType::PLAIN, andy,
        Weather::CLEAR, false, primary
    );
    assert(d3 == 68);

    // Nell SCOP (110% atk, +49.5 avg luck) Infantry vs Andy Tank on Plain: (5.5 + 49.5) * 0.9 = 49.5 -> 49%
    PlayerContext nell_scop{COId::NELL, PowerState::SCOP, 0, 0, 0};
    int d4 = compute_damage_pct(
        UnitType::INFANTRY, 100, 0, TerrainType::PLAIN, nell_scop,
        UnitType::TANK, 100, false, TerrainType::PLAIN, andy,
        Weather::CLEAR, false, primary
    );
    assert(d4 == 49);

    // Lash SCOP on City (3* -> 6*, +10% power + 60% terrain = 170%): (55*1.7 + 4.5)*0.9 = 88.2 -> 88%
    PlayerContext lash_scop{COId::LASH, PowerState::SCOP, 0, 0, 0};
    int d5 = compute_damage_pct(
        UnitType::TANK, 100, 9, TerrainType::CITY, lash_scop,
        UnitType::TANK, 100, false, TerrainType::PLAIN, andy,
        Weather::CLEAR, false, primary
    );
    assert(d5 == 88);

    // Javier D2D (2 Comm Towers => +20% tower def + 20% indirect def = 140) vs Andy Artillery
    // (70 + 4.5) * (200 - 150)/100 = 37.25 -> 37%
    PlayerContext javier_2t{COId::JAVIER, PowerState::NONE, 0, 2, 0};
    int d6 = compute_damage_pct(
        UnitType::ARTILLERY, 100, 9, TerrainType::PLAIN, andy,
        UnitType::TANK, 100, false, TerrainType::PLAIN, javier_2t,
        Weather::CLEAR, false, primary
    );
    assert(d6 == 37);

    // Kindle D2D (+40% urban) Infantry on City vs Andy Infantry on Plain: (55*1.4 + 4.5)*0.9 = 73.35 -> 73%
    PlayerContext kindle{COId::KINDLE, PowerState::NONE, 0, 0, 0};
    int d7 = compute_damage_pct(
        UnitType::INFANTRY, 100, 0, TerrainType::CITY, kindle,
        UnitType::INFANTRY, 100, false, TerrainType::PLAIN, andy,
        Weather::CLEAR, false, primary
    );
    assert(d7 == 73);

    // 4. Terrain movement & weather overrides
    assert(effective_terrain_cost(TerrainType::WOOD, MoveType::TIRES, Weather::CLEAR, COId::ANDY, PowerState::NONE) == 3);
    assert(effective_terrain_cost(TerrainType::WOOD, MoveType::TIRES, Weather::CLEAR, COId::STURM, PowerState::NONE) == 1);
    assert(effective_terrain_cost(TerrainType::WOOD, MoveType::TIRES, Weather::SNOW,  COId::STURM, PowerState::NONE) == 4);
    assert(effective_terrain_cost(TerrainType::WOOD, MoveType::TREADS, Weather::SNOW, COId::OLAF,  PowerState::NONE) == 2);
    assert(effective_terrain_cost(TerrainType::PIPE, MoveType::AIR,   Weather::CLEAR, COId::STURM, PowerState::NONE) == IMPASSABLE);

    // 5. Property classification matches AWBW Capture Limit vs Days Limit rules
    assert(TERRAIN_SPECS[static_cast<size_t>(TerrainType::CITY)].is_property);
    assert(TERRAIN_SPECS[static_cast<size_t>(TerrainType::CITY)].is_cap_limit_prop);
    assert(TERRAIN_SPECS[static_cast<size_t>(TerrainType::COMM_TOWER)].is_property);
    assert(!TERRAIN_SPECS[static_cast<size_t>(TerrainType::COMM_TOWER)].is_cap_limit_prop);
    assert(TERRAIN_SPECS[static_cast<size_t>(TerrainType::LAB)].is_property);
    assert(!TERRAIN_SPECS[static_cast<size_t>(TerrainType::LAB)].is_cap_limit_prop);

    // 6. CO FiLM feature vector finite check
    for (int i = 0; i < NUM_COS; ++i) {
        PlayerContext pc{static_cast<COId>(i), PowerState::NONE, 10000, 1, 8};
        auto feats = extract_co_features(pc, 27000, 0, Weather::CLEAR);
        for (float v : feats) assert(std::isfinite(v));
    }

    std::cout << "[PASS] Milestone 1: 22 units, 28 COs, AWBW combat & terrain verified.\n";
    return 0;
}