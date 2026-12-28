#pragma once

#include "constants.hpp"
#include "damage_table.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace aw {

// AWBW competitive tier buckets (0 = Broken/T0 .. 4 = Low/T4) for curriculum sampling
struct COSpec {
    COId id;
    std::string_view name;
    uint8_t tier;
    uint8_t cop_stars;   // 0 if CO has no COP (Von Bolt)
    uint8_t scop_stars;
    int income_bonus_per_prop; // Sasha: +100 per owned income property
    int repair_hp_bonus;       // Rachel: +10 internal HP (+1 visual HP) on properties
    int air_fuel_reduction;    // Eagle: -2 fuel/day for air units
    bool ignores_snow;         // Olaf
    bool ignores_rain;         // Drake
    bool perfect_move_clear;   // Sturm D2D (1 move cost on legal terrain except snow)
};

constexpr std::array<COSpec, NUM_COS> CO_SPECS = {{
    // Orange Star
    {COId::ANDY,     "Andy",     3, 3,  6,   0,  0, 0, false, false, false},
    {COId::MAX,      "Max",      2, 3,  6,   0,  0, 0, false, false, false},
    {COId::SAMI,     "Sami",     2, 3,  8,   0,  0, 0, false, false, false},
    {COId::NELL,     "Nell",     0, 3,  6,   0,  0, 0, false, false, false},
    {COId::HACHI,    "Hachi",    0, 3,  5,   0,  0, 0, false, false, false},
    {COId::JAKE,     "Jake",     4, 3,  6,   0,  0, 0, false, false, false},
    {COId::RACHEL,   "Rachel",   3, 3,  6,   0, 10, 0, false, false, false},
    // Blue Moon
    {COId::OLAF,     "Olaf",     2, 3,  7,   0,  0, 0, true,  false, false},
    {COId::GRIT,     "Grit",     0, 3,  6,   0,  0, 0, false, false, false},
    {COId::COLIN,    "Colin",    0, 2,  6,   0,  0, 0, false, false, false},
    {COId::SASHA,    "Sasha",    1, 2,  6, 100,  0, 0, false, false, false},
    // Green Earth
    {COId::EAGLE,    "Eagle",    2, 3,  9,   0,  0, 2, false, false, false},
    {COId::DRAKE,    "Drake",    3, 4,  7,   0,  0, 0, false, true,  false},
    {COId::JESS,     "Jess",     4, 3,  6,   0,  0, 0, false, false, false},
    {COId::JAVIER,   "Javier",   2, 3,  6,   0,  0, 0, false, false, false},
    // Yellow Comet
    {COId::KANBEI,   "Kanbei",   0, 4,  7,   0,  0, 0, false, false, false},
    {COId::SONJA,    "Sonja",    4, 3,  5,   0,  0, 0, false, false, false},
    {COId::SENSEI,   "Sensei",   0, 2,  6,   0,  0, 0, false, false, false},
    {COId::GRIMM,    "Grimm",    4, 3,  6,   0,  0, 0, false, false, false},
    // Black Hole
    {COId::FLAK,     "Flak",     4, 3,  6,   0,  0, 0, false, false, false},
    {COId::LASH,     "Lash",     3, 4,  7,   0,  0, 0, false, false, false},
    {COId::ADDER,    "Adder",    4, 2,  5,   0,  0, 0, false, false, false},
    {COId::HAWKE,    "Hawke",    1, 5,  9,   0,  0, 0, false, false, false},
    {COId::STURM,    "Sturm",    0, 6, 10,   0,  0, 0, false, false, true },
    {COId::JUGGER,   "Jugger",   4, 3,  7,   0,  0, 0, false, false, false},
    {COId::KOAL,     "Koal",     4, 3,  5,   0,  0, 0, false, false, false},
    {COId::KINDLE,   "Kindle",   3, 3,  6,   0,  0, 0, false, false, false},
    {COId::VON_BOLT, "VonBolt",  1, 0, 10,   0,  0, 0, false, false, false}
}};

// AWBW Star value: 9,000 base, +20% per power use up to 10 uses (280%), then 200% on 11+
inline int star_funds_cost(int powers_used) {
    if (powers_used <= 10) {
        return 9000 + 1800 * powers_used;
    }
    return 18000;
}

// Deterministic expected luck E[L - L_B] per CO & PowerState
inline double expected_luck(COId co, PowerState ps) {
    switch (co) {
        case COId::NELL:
            if (ps == PowerState::SCOP) return 49.5; // 0..99
            if (ps == PowerState::COP)  return 29.5; // 0..59
            return 9.5;                              // 0..19
        case COId::RACHEL:
            if (ps == PowerState::COP)  return 19.5; // 0..39
            return 4.5;
        case COId::SONJA:
            return 0.0;                              // -9..+9
        case COId::FLAK:
            if (ps == PowerState::SCOP) return 25.0; // -39..+89
            if (ps == PowerState::COP)  return 15.0; // -19..+49
            return 7.5;                              // -9..+24
        case COId::JUGGER:
            if (ps == PowerState::SCOP) return 25.0; // -44..+94
            if (ps == PowerState::COP)  return 15.0; // -24..+54
            return 7.5;                              // -14..+29
        default:
            return 4.5;                              // 0..9
    }
}

struct PlayerContext {
    COId co = COId::ANDY;
    PowerState power = PowerState::NONE;
    int funds = 0;
    int comm_towers = 0;
    int owned_urban = 0; // All owned properties (Kindle SCOP +3% per owned property)
};

// Unit build cost after CO & power discounts (rounded to nearest integer as in AWBW)
inline int unit_build_cost(UnitType u, COId co, PowerState ps) {
    int base = UNIT_SPECS[static_cast<size_t>(u)].cost;
    int pct = 100;
    if (co == COId::HACHI) {
        pct = (ps == PowerState::NONE) ? 90 : 50;
    } else if (co == COId::COLIN) {
        pct = 80;
    } else if (co == COId::KANBEI) {
        pct = 120;
    }
    return (base * pct) / 100;
}

// Effective movement allowance for a unit
inline int effective_move(UnitType u, COId co, PowerState ps) {
    int mv = UNIT_SPECS[static_cast<size_t>(u)].move;
    const uint32_t f = UNIT_SPECS[static_cast<size_t>(u)].flags;
    const bool is_foot    = (f & UF::FOOTSOLDIER) != 0;
    const bool is_veh     = (f & UF::VEHICLE) != 0;
    const bool is_direct  = (f & UF::DIRECT) != 0;
    const bool is_naval   = (f & UF::NAVAL) != 0;
    const bool is_trans   = (f & UF::TRANSPORT) != 0;

    switch (co) {
        case COId::ANDY:
            if (ps == PowerState::SCOP) mv += 1;
            break;
        case COId::MAX:
            if (is_direct && !is_foot) {
                if (ps == PowerState::COP)  mv += 1;
                if (ps == PowerState::SCOP) mv += 2;
            }
            break;
        case COId::SAMI:
            if (is_trans) mv += 1;
            if (is_foot) {
                if (ps == PowerState::COP)  mv += 1;
                if (ps == PowerState::SCOP) mv += 2;
            }
            break;
        case COId::JAKE:
            if (is_veh && ps == PowerState::SCOP) mv += 2;
            break;
        case COId::DRAKE:
            if (is_naval) mv += 1;
            break;
        case COId::JESS:
            if (is_veh) {
                if (ps == PowerState::COP)  mv += 1;
                if (ps == PowerState::SCOP) mv += 2;
            }
            break;
        case COId::SENSEI:
            if (is_trans) mv += 1;
            break;
        case COId::ADDER:
        case COId::KOAL:
            if (ps == PowerState::COP)  mv += 1;
            if (ps == PowerState::SCOP) mv += 2;
            break;
        default:
            break;
    }
    return mv;
}

// Effective min/max attack range
inline void effective_range(UnitType u, COId co, PowerState ps, int& out_min, int& out_max) {
    const auto& s = UNIT_SPECS[static_cast<size_t>(u)];
    out_min = s.min_range;
    out_max = s.max_range;
    if ((s.flags & UF::INDIRECT) == 0) return;

    if (co == COId::MAX) {
        out_max = std::max(out_min, out_max - 1);
    } else if (co == COId::GRIT) {
        out_max += 1;
        if (ps == PowerState::COP)  out_max += 1;
        if (ps == PowerState::SCOP) out_max += 2;
    } else if (co == COId::JAKE && (s.flags & UF::VEHICLE)) {
        if (ps == PowerState::COP || ps == PowerState::SCOP) out_max += 1;
    }
}

// Effective terrain movement cost considering weather + CO terrain overrides
inline uint8_t effective_terrain_cost(
    TerrainType t, MoveType mt, Weather w, COId co, PowerState ps
) {
    Weather eff_w = w;
    if (co == COId::OLAF && w == Weather::SNOW)  eff_w = Weather::CLEAR;
    if (co == COId::DRAKE && w == Weather::RAIN) eff_w = Weather::CLEAR;

    uint8_t base = TERRAIN_SPECS[static_cast<size_t>(t)]
                       .move_cost[static_cast<size_t>(eff_w)][static_cast<size_t>(mt)];
    if (base == IMPASSABLE) return IMPASSABLE;

    // Sturm D2D and Lash COP/SCOP reduce all legal terrain costs to 1 except in Snow
    bool perfect_move = (co == COId::STURM) ||
                        (co == COId::LASH && ps != PowerState::NONE);
    if (perfect_move && eff_w != Weather::SNOW) {
        return 1;
    }
    return base;
}

// Attack value A_V (percentage points, e.g. 100 = normal)
inline int effective_attack(
    UnitType u, const PlayerContext& ctx, TerrainType atk_terrain, Weather w
) {
    const uint32_t f = UNIT_SPECS[static_cast<size_t>(u)].flags;
    const bool is_foot   = (f & UF::FOOTSOLDIER) != 0;
    const bool is_veh    = (f & UF::VEHICLE) != 0;
    const bool is_air    = (f & UF::AIR) != 0;
    const bool is_naval  = (f & UF::NAVAL) != 0;
    const bool is_direct = (f & UF::DIRECT) != 0;
    const bool is_ind    = (f & UF::INDIRECT) != 0;
    const bool is_copter = (f & UF::COPTER) != 0;

    int av = 100;
    // Universal +10% on COP/SCOP
    if (ctx.power != PowerState::NONE) av += 10;

    switch (ctx.co) {
        case COId::ANDY:
            if (ctx.power == PowerState::SCOP) av += 10; // Total +20% on SCOP
            break;
        case COId::MAX:
            if (is_direct && !is_foot) {
                av += 20;
                if (ctx.power == PowerState::COP)  av += 10; // 140% total
                if (ctx.power == PowerState::SCOP) av += 30; // 160% total
            } else if (is_ind) {
                av -= 10;
            }
            break;
        case COId::SAMI:
            if (is_foot) {
                av += 30;
                if (ctx.power == PowerState::COP)  av += 20; // 160% total
                if (ctx.power == PowerState::SCOP) av += 40; // 180% total
            } else if (is_direct) {
                av -= 10;
            }
            break;
        case COId::JAKE:
            if (atk_terrain == TerrainType::PLAIN) {
                if (ctx.power == PowerState::NONE) av += 10;
                else if (ctx.power == PowerState::COP) av += 20;
                else av += 40;
            }
            break;
        case COId::OLAF:
            if (w == Weather::SNOW) av += 20;
            break;
        case COId::GRIT:
            if (is_ind) {
                av += 20;
                if (ctx.power != PowerState::NONE) av += 30; // 160% total on COP/SCOP
            } else if (is_direct && !is_foot) {
                av -= 20;
            }
            break;
        case COId::COLIN:
            av -= 10;
            if (ctx.power == PowerState::SCOP) {
                // +3.33% per 1000 funds (+1% per 300 funds)
                av += ctx.funds / 300;
            }
            break;
        case COId::EAGLE:
            if (is_air) {
                av += 15;
                if (ctx.power != PowerState::NONE) av += 5; // 130% total
            } else if (is_naval) {
                av -= 30;
            }
            break;
        case COId::DRAKE:
            if (is_air) av -= 30;
            break;
        case COId::JESS:
            if (is_veh) {
                av += 10;
                if (ctx.power == PowerState::COP)  av += 10; // 130% total
                if (ctx.power == PowerState::SCOP) av += 30; // 150% total
            } else {
                av -= 10;
            }
            break;
        case COId::KANBEI:
            av += 30;
            if (ctx.power != PowerState::NONE) av += 10; // 150% total
            break;
        case COId::SENSEI:
            if (is_copter) {
                av += 50;
                if (ctx.power != PowerState::NONE) av += 15; // 175% total
            } else if (is_foot) {
                av += 40;
            } else if (is_veh || is_naval) {
                av -= 10;
            }
            break;
        case COId::GRIMM:
            av += 30;
            if (ctx.power == PowerState::COP)  av += 20; // 160% total
            if (ctx.power == PowerState::SCOP) av += 50; // 190% total
            break;
        case COId::LASH:
            if (!is_air) {
                int stars = TERRAIN_SPECS[static_cast<size_t>(atk_terrain)].defense_stars;
                if (ctx.power == PowerState::SCOP) stars *= 2;
                av += 10 * stars;
            }
            break;
        case COId::HAWKE:
            av += 10;
            break;
        case COId::STURM:
            av -= 20; // AWBW balanced Sturm (80/120 D2D, 90/130 on powers)
            break;
        case COId::KOAL:
            if (atk_terrain == TerrainType::ROAD) {
                if (ctx.power == PowerState::NONE) av += 10;
                else if (ctx.power == PowerState::COP) av += 20;
                else av += 30;
            }
            break;
        case COId::KINDLE:
            if (TERRAIN_SPECS[static_cast<size_t>(atk_terrain)].is_urban) {
                if (ctx.power == PowerState::NONE) av += 40;
                else if (ctx.power == PowerState::COP) av += 80;
                else av += 130;
            }
            if (ctx.power == PowerState::SCOP) {
                av += 3 * ctx.owned_urban;
            }
            break;
        case COId::VON_BOLT:
            av += 10;
            break;
        default:
            break;
    }

    // Comm Tower attack bonus (+10% each; Javier doubles on COP, triples on SCOP)
    int tower_mult = 1;
    if (ctx.co == COId::JAVIER) {
        if (ctx.power == PowerState::COP)  tower_mult = 2;
        if (ctx.power == PowerState::SCOP) tower_mult = 3;
    }
    av += 10 * tower_mult * ctx.comm_towers;
    return std::max(0, av);
}

// Defense value D_V (percentage points, e.g. 100 = normal)
inline int effective_defense(
    UnitType defender, UnitType attacker, const PlayerContext& ctx
) {
    const uint32_t df = UNIT_SPECS[static_cast<size_t>(defender)].flags;
    const uint32_t af = UNIT_SPECS[static_cast<size_t>(attacker)].flags;
    const bool def_air   = (df & UF::AIR) != 0;
    const bool def_naval = (df & UF::NAVAL) != 0;
    const bool atk_ind   = (af & UF::INDIRECT) != 0;

    int dv = 100;
    if (ctx.power != PowerState::NONE) dv += 10;

    switch (ctx.co) {
        case COId::EAGLE:
            if (def_air) {
                dv += 10;
                if (ctx.power != PowerState::NONE) dv += 10; // 130% total
            }
            break;
        case COId::DRAKE:
            if (def_naval) dv += 10;
            break;
        case COId::JAVIER: {
            int tower_mult = (ctx.power == PowerState::SCOP) ? 3 :
                             (ctx.power == PowerState::COP)  ? 2 : 1;
            dv += 10 * tower_mult * ctx.comm_towers;
            if (atk_ind) {
                if (ctx.power == PowerState::NONE) dv += 20;
                else if (ctx.power == PowerState::COP) dv += 40;
                else dv += 80;
            }
            break;
        }
        case COId::KANBEI:
            dv += 30;
            if (ctx.power == PowerState::SCOP) dv += 20; // 160% total
            break;
        case COId::GRIMM:
            dv -= 20;
            break;
        case COId::STURM:
            dv += 20;
            break;
        case COId::VON_BOLT:
            dv += 10;
            break;
        default:
            break;
    }
    return dv;
}

// Capture progress added per action (base = visual_hp; Sami D2D = 1.5x; Sami SCOP = instant 20)
inline int capture_power(int internal_hp, COId co, PowerState ps) {
    int vhp = visual_hp(internal_hp);
    if (co == COId::SAMI) {
        if (ps == PowerState::SCOP) return 20;
        return (vhp * 3) / 2; // Floor(1.5 * visual_hp)
    }
    return vhp;
}

// Deterministic averaged-luck AWBW combat damage (returns integer % HP damage, 0..100+)
inline int compute_damage_pct(
    UnitType attacker,
    int attacker_internal_hp,
    int attacker_ammo,
    TerrainType attacker_terrain,
    const PlayerContext& atk_ctx,
    UnitType defender,
    int defender_internal_hp,
    bool defender_submerged,
    TerrainType defender_terrain,
    const PlayerContext& def_ctx,
    Weather weather,
    bool is_counterattack,
    bool& out_uses_primary
) {
    int base = get_base_damage(attacker, defender, attacker_ammo, defender_submerged, out_uses_primary);
    if (base <= 0 || attacker_internal_hp <= 0 || defender_internal_hp <= 0) return 0;

    int av = effective_attack(attacker, atk_ctx, attacker_terrain, weather);
    int dv = effective_defense(defender, attacker, def_ctx);

    // Counterattack multiplier (Sonja D2D & Kanbei SCOP: 1.5x counterattack damage)
    double counter_mult = 1.0;
    if (is_counterattack) {
        if (atk_ctx.co == COId::SONJA ||
            (atk_ctx.co == COId::KANBEI && atk_ctx.power == PowerState::SCOP)) {
            counter_mult = 1.5;
        }
    }

    int dtr = 0;
    if (!has_flag(defender, UF::AIR)) {
        dtr = TERRAIN_SPECS[static_cast<size_t>(defender_terrain)].defense_stars;
        if (def_ctx.co == COId::LASH && def_ctx.power == PowerState::SCOP) {
            dtr *= 2;
        }
        // Sonja COP/SCOP reduces enemy terrain defense stars by 1 (min 0)
        if (atk_ctx.co == COId::SONJA && atk_ctx.power != PowerState::NONE) {
            dtr = std::max(0, dtr - 1);
        }
    }

    const int hp_a = visual_hp(attacker_internal_hp);
    const int hp_d = visual_hp(defender_internal_hp);
    const double luck = expected_luck(atk_ctx.co, atk_ctx.power);

    const double off_term = ((static_cast<double>(base) * av / 100.0) + luck) * counter_mult;
    const double def_term = std::max(0.0, (200.0 - static_cast<double>(dv + dtr * hp_d)) / 100.0);
    const double raw = off_term * (static_cast<double>(hp_a) / 10.0) * def_term;

    // AWBW rounding: ceil to nearest 0.05, then floor to integer
    const double ceil_005 = std::ceil(raw * 20.0 - 1e-9) / 20.0;
    return std::max(0, static_cast<int>(std::floor(ceil_005 + 1e-9)));
}

// Global CO feature vector (24 floats per player) for FiLM conditioning
constexpr int CO_FEAT_DIM = 24;

inline std::array<float, CO_FEAT_DIM> extract_co_features(
    const PlayerContext& ctx,
    int power_meter_funds,
    int powers_used,
    Weather weather
) {
    const auto& spec = CO_SPECS[static_cast<size_t>(ctx.co)];
    const float star_val = static_cast<float>(star_funds_cost(powers_used));
    const float cop_req  = spec.cop_stars  > 0 ? spec.cop_stars  * star_val : 1e9f;
    const float scop_req = spec.scop_stars * star_val;

    // Probe representative unit classes to expose active physics directly to FiLM
    auto norm_atk = [&](UnitType u, TerrainType t = TerrainType::PLAIN) {
        return effective_attack(u, ctx, t, weather) / 100.0f;
    };
    auto norm_def = [&](UnitType u, UnitType vs = UnitType::TANK) {
        return effective_defense(u, vs, ctx) / 100.0f;
    };

    return {{
        static_cast<float>(ctx.funds) / 20000.0f,
        static_cast<float>(power_meter_funds) / std::max(1.0f, scop_req),
        (spec.cop_stars > 0 && power_meter_funds >= cop_req) ? 1.0f : 0.0f,
        (power_meter_funds >= scop_req) ? 1.0f : 0.0f,
        (ctx.power == PowerState::COP)  ? 1.0f : 0.0f,
        (ctx.power == PowerState::SCOP) ? 1.0f : 0.0f,
        norm_atk(UnitType::INFANTRY),
        norm_atk(UnitType::TANK),
        norm_atk(UnitType::ARTILLERY),
        norm_atk(UnitType::B_COPTER),
        norm_atk(UnitType::BATTLESHIP),
        norm_atk(UnitType::TANK, TerrainType::CITY),
        norm_atk(UnitType::TANK, TerrainType::ROAD),
        norm_def(UnitType::TANK, UnitType::TANK),
        norm_def(UnitType::TANK, UnitType::ARTILLERY),
        norm_def(UnitType::B_COPTER, UnitType::ANTI_AIR),
        static_cast<float>(unit_build_cost(UnitType::TANK, ctx.co, ctx.power)) / 7000.0f,
        static_cast<float>(effective_move(UnitType::INFANTRY, ctx.co, ctx.power) - 3) / 2.0f,
        static_cast<float>(effective_move(UnitType::TANK, ctx.co, ctx.power) - 6) / 2.0f,
        static_cast<float>(expected_luck(ctx.co, ctx.power)) / 50.0f,
        static_cast<float>(capture_power(100, ctx.co, ctx.power)) / 20.0f,
        static_cast<float>(ctx.comm_towers) / 4.0f,
        (ctx.co == COId::SONJA && ctx.power == PowerState::SCOP) ? 1.0f : 0.0f,
        static_cast<float>(spec.income_bonus_per_prop) / 100.0f
    }};
}

} // namespace aw