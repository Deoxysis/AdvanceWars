#pragma once

#include "state.hpp"
#include "movement.hpp"
#include <algorithm>
#include <cstdint>

namespace aw {

namespace detail {

inline void heal_owned_units(GameState& st, uint8_t p, int amount_hp) {
    for (int y = 0; y < st.height; ++y) {
        for (int x = 0; x < st.width; ++x) {
            Unit& u = st.units[tile_idx(y, x)];
            if (!u.empty() && u.owner == p) {
                u.hp = static_cast<uint8_t>(std::min(MAX_HP, static_cast<int>(u.hp) + amount_hp));
            }
        }
    }
}

// Power damage never destroys units (clamped to min 1 internal HP) and does not charge meter.
inline void damage_enemy_units(GameState& st, uint8_t caster, int amount_hp, bool urban_only = false) {
    const uint8_t opp = 1 - caster;
    for (int y = 0; y < st.height; ++y) {
        for (int x = 0; x < st.width; ++x) {
            const int i = tile_idx(y, x);
            Unit& u = st.units[i];
            if (u.empty() || u.owner != opp) continue;
            if (urban_only && !TERRAIN_SPECS[static_cast<size_t>(st.terrain[i])].is_urban) continue;
            u.hp = static_cast<uint8_t>(std::max(1, static_cast<int>(u.hp) - amount_hp));
        }
    }
}

inline void halve_enemy_fuel(GameState& st, uint8_t caster) {
    const uint8_t opp = 1 - caster;
    for (int y = 0; y < st.height; ++y) {
        for (int x = 0; x < st.width; ++x) {
            Unit& u = st.units[tile_idx(y, x)];
            if (!u.empty() && u.owner == opp) {
                u.fuel = static_cast<uint8_t>(u.fuel / 2);
            }
        }
    }
}

inline void resupply_owned_units(GameState& st, uint8_t p) {
    for (int y = 0; y < st.height; ++y) {
        for (int x = 0; x < st.width; ++x) {
            Unit& u = st.units[tile_idx(y, x)];
            if (!u.empty() && u.owner == p) {
                const auto& sp = UNIT_SPECS[static_cast<size_t>(u.type)];
                u.ammo = sp.max_ammo;
                u.fuel = sp.max_fuel;
            }
        }
    }
}

inline void spawn_sensei_units(GameState& st, uint8_t p, UnitType ut) {
    int cur_units = st.count_units(p);
    for (int y = 0; y < st.height; ++y) {
        for (int x = 0; x < st.width; ++x) {
            if (st.units_limit > 0 && cur_units >= st.units_limit) {
                return;
            }
            const int i = tile_idx(y, x);
            if (st.terrain[i] == TerrainType::CITY && st.tile_owner[i] == p && st.units[i].empty()) {
                // Spawned units have 9 visual HP (90 internal HP) and cannot act same turn
                st.units[i] = GameState::spawn_unit(ut, p, 90, true);
                ++cur_units;
            }
        }
    }
}

// Mode: 0 = max enemy funds value damaged, 1 = max enemy HP damaged, 2 = max enemy footsoldier HP damaged
inline void fire_auto_missile(
    GameState& st, uint8_t caster, int dmg_hp, int mode, bool stun_hit
) {
    const uint8_t opp = 1 - caster;
    int best_idx = tile_idx(0, 0);
    int64_t best_score = -1;

    for (int cy = 0; cy < st.height; ++cy) {
        for (int cx = 0; cx < st.width; ++cx) {
            int64_t score = 0;
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    if (std::abs(dy) + std::abs(dx) > 2) continue;
                    const int ny = cy + dy;
                    const int nx = cx + dx;
                    if (!st.in_bounds(ny, nx)) continue;
                    const Unit& u = st.units[tile_idx(ny, nx)];
                    if (u.empty() || u.owner != opp) continue;
                    const int effective_dmg = std::min(dmg_hp, std::max(0, static_cast<int>(u.hp) - 1));
                    if (mode == 0) {
                        const int cost = UNIT_SPECS[static_cast<size_t>(u.type)].cost;
                        score += static_cast<int64_t>(cost) * effective_dmg / 100;
                    } else if (mode == 1) {
                        score += effective_dmg;
                    } else {
                        if (has_flag(u.type, UF::FOOTSOLDIER)) {
                            score += effective_dmg;
                        }
                    }
                }
            }
            if (score > best_score) {
                best_score = score;
                best_idx = tile_idx(cy, cx);
            }
        }
    }

    // Fallback for mode 2 when opponent has no footsoldiers
    if (mode == 2 && best_score == 0) {
        fire_auto_missile(st, caster, dmg_hp, 1, stun_hit);
        return;
    }

    const int by = tile_y(best_idx);
    const int bx = tile_x(best_idx);
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            if (std::abs(dy) + std::abs(dx) > 2) continue;
            const int ny = by + dy;
            const int nx = bx + dx;
            if (!st.in_bounds(ny, nx)) continue;
            Unit& u = st.units[tile_idx(ny, nx)];
            if (u.empty()) continue;
            // Sturm/Von Bolt/Rachel power missiles damage enemy units (unlike neutral silos)
            if (u.owner == opp) {
                u.hp = static_cast<uint8_t>(std::max(1, static_cast<int>(u.hp) - dmg_hp));
                if (stun_hit) u.stunned = 1;
            }
        }
    }
}

} // namespace detail

inline bool can_activate_power(const GameState& st, uint8_t p, bool is_scop) {
    if (!st.powers_enabled) return false;
    const auto& ps = st.players[p];
    if (ps.power != PowerState::NONE) return false;
    const auto& spec = CO_SPECS[static_cast<size_t>(ps.co)];
    const int stars = is_scop ? spec.scop_stars : spec.cop_stars;
    if (stars == 0) return false;
    return ps.power_meter_funds >= stars * star_funds_cost(ps.powers_used);
}

inline void activate_power(GameState& st, uint8_t p, bool is_scop) {
    auto& ps = st.players[p];
    const uint8_t opp = 1 - p;
    ps.power = is_scop ? PowerState::SCOP : PowerState::COP;
    ps.power_meter_funds = 0;
    ps.powers_used += 1;

    switch (ps.co) {
        case COId::ANDY:
            detail::heal_owned_units(st, p, is_scop ? 50 : 20);
            break;
        case COId::RACHEL:
            if (is_scop) {
                // Covering Fire: 3 auto-targeted 3-HP missiles (HP, value, footsoldiers)
                detail::fire_auto_missile(st, p, 30, 1, false);
                detail::fire_auto_missile(st, p, 30, 0, false);
                detail::fire_auto_missile(st, p, 30, 2, false);
            }
            break;
        case COId::OLAF:
            st.weather = Weather::SNOW;
            st.weather_caster = p;
            if (is_scop) detail::damage_enemy_units(st, p, 20, false);
            break;
        case COId::COLIN:
            if (!is_scop) {
                ps.funds = ps.funds + ps.funds / 2; // Gold Rush: 1.5x funds
            }
            break;
        case COId::SASHA:
            if (!is_scop) {
                // Market Crash: drains enemy meter proportional to funds (50% funds scaling)
                const int drain = ps.funds / 2;
                st.players[opp].power_meter_funds =
                    std::max(0, st.players[opp].power_meter_funds - drain);
            }
            break;
        case COId::EAGLE:
            if (is_scop) {
                // Lightning Strike: refresh all non-footsoldier owned units
                for (int y = 0; y < st.height; ++y) {
                    for (int x = 0; x < st.width; ++x) {
                        Unit& u = st.units[tile_idx(y, x)];
                        if (!u.empty() && u.owner == p && !has_flag(u.type, UF::FOOTSOLDIER)) {
                            u.already_acted = 0;
                        }
                    }
                }
            }
            break;
        case COId::DRAKE:
            st.weather = Weather::RAIN;
            st.weather_caster = p;
            detail::halve_enemy_fuel(st, p);
            detail::damage_enemy_units(st, p, is_scop ? 20 : 10, false);
            break;
        case COId::JESS:
            detail::resupply_owned_units(st, p);
            break;
        case COId::SENSEI:
            detail::spawn_sensei_units(st, p, is_scop ? UnitType::MECH : UnitType::INFANTRY);
            break;
        case COId::HAWKE:
            detail::damage_enemy_units(st, p, is_scop ? 20 : 10, false);
            detail::heal_owned_units(st, p, is_scop ? 20 : 10);
            break;
        case COId::STURM:
            // AWBW Sturm: COP 4-HP meteor, SCOP 8-HP meteor
            detail::fire_auto_missile(st, p, is_scop ? 80 : 40, 0, false);
            break;
        case COId::KINDLE:
            if (!is_scop) {
                detail::damage_enemy_units(st, p, 30, true); // Urban Blight
            }
            break;
        case COId::VON_BOLT:
            if (is_scop) {
                detail::fire_auto_missile(st, p, 30, 0, true); // Ex Machina (3 HP + stun)
            }
            break;
        default:
            break; // Pure stat/modifier COs handled in co_specs.hpp & env.hpp
    }
}

} // namespace aw
