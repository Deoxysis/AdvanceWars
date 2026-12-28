#pragma once

#include "constants.hpp"
#include <array>
#include <cstdint>

namespace aw {

// Column order (0..21):
//  0:Inf  1:Mech  2:Rec  3:Tnk  4:MdT  5:Neo  6:Meg  7:APC  8:Art  9:Rkt 10:AA  11:Msl
// 12:Ftr 13:Bmb  14:BCp 15:TCp 16:BSh 17:Crs 18:Lnd 19:Sub 20:BBt 21:Car

constexpr std::array<std::array<uint8_t, NUM_UNITS>, NUM_UNITS> PRIMARY_DAMAGE = {{
    // 0: INFANTRY (no primary)
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    // 1: MECH (Bazooka, 3 ammo)
    {  0,  0, 85, 55, 15, 15,  5, 75, 70, 85, 65, 85,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    // 2: RECON (no primary)
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    // 3: TANK (Cannon, 9 ammo; uses MG vs Inf/Mech/Copters)
    {  0,  0, 85, 55, 15, 15, 10, 75, 70, 85, 65, 85,   0,  0,  0,  0,   1,  5, 10,  1, 10,  1},
    // 4: MD_TANK (Cannon, 8 ammo)
    {  0,  0,105, 85, 55, 45, 25,105,105,105,105,105,   0,  0,  0,  0,  10, 55, 35, 10, 35, 10},
    // 5: NEOTANK (Cannon, 9 ammo)
    {  0,  0,125,105, 75, 55, 35,125,115,125,115,125,   0,  0,  0,  0,  15, 50, 40, 15, 40, 15},
    // 6: MEGA_TANK (Mega Cannon, 3 ammo)
    {  0,  0,195,180,125,115, 65,195,195,195,195,195,   0,  0,  0,  0,  45, 65, 75, 45,105, 45},
    // 7: APC (unarmed)
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    // 8: ARTILLERY (Cannon, 9 ammo)
    { 90, 85, 80, 70, 45, 40, 15, 70, 75, 80, 75, 80,   0,  0,  0,  0,  40, 65, 55, 60, 55, 45},
    // 9: ROCKET (Rockets, 6 ammo)
    { 95, 90, 90, 80, 55, 50, 25, 80, 80, 85, 85, 90,   0,  0,  0,  0,  55, 85, 60, 85, 60, 60},
    // 10: ANTI_AIR (Vulcan, 9 ammo)
    {105,105, 60, 25, 10,  5,  1, 50, 50, 55, 45, 55,  65, 75,120,120,   0,  0,  0,  0,  0,  0},
    // 11: MISSILE (Missiles, 6 ammo)
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 100,100,120,120,   0,  0,  0,  0,  0,  0},
    // 12: FIGHTER (Missiles, 9 ammo)
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  55,100,100,100,   0,  0,  0,  0,  0,  0},
    // 13: BOMBER (Bombs, 9 ammo)
    {110,110,105,105, 95, 90, 35,105,105,105, 95,105,   0,  0,  0,  0,  75, 85, 95, 95, 95, 75},
    // 14: B_COPTER (Missiles, 6 ammo; uses MG vs Inf/Mech/Copters)
    {  0,  0, 55, 55, 25, 20, 10, 60, 65, 65, 25, 65,   0,  0,  0,  0,  25, 55, 25, 25, 25, 25},
    // 15: T_COPTER (unarmed)
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    // 16: BATTLESHIP (Cannon, 9 ammo)
    { 95, 90, 90, 80, 55, 50, 25, 80, 80, 85, 85, 90,   0,  0,  0,  0,  50, 95, 95, 95, 95, 60},
    // 17: CRUISER (Anti-Sub Missiles, 9 ammo; AA Gun is secondary)
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0, 90, 25,  5},
    // 18: LANDER (unarmed)
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    // 19: SUB (Torpedoes, 6 ammo)
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,  55, 25, 95, 55, 95, 75},
    // 20: BLACK_BOAT (unarmed)
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    // 21: CARRIER (Anti-Air Missiles, 9 ammo)
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 100,100,115,115,   0,  0,  0,  0,  0,  0}
}};

constexpr std::array<std::array<uint8_t, NUM_UNITS>, NUM_UNITS> SECONDARY_DAMAGE = {{
    // 0: INFANTRY (MG)
    { 55, 45, 12,  5,  1,  1,  1, 14, 15, 25,  5, 25,   0,  0,  7, 30,   0,  0,  0,  0,  0,  0},
    // 1: MECH (MG)
    { 65, 55, 18,  6,  1,  1,  1, 20, 32, 35,  6, 35,   0,  0,  9, 35,   0,  0,  0,  0,  0,  0},
    // 2: RECON (MG)
    { 70, 65, 35,  6,  1,  1,  1, 45, 45, 55,  4, 28,   0,  0, 10, 35,   0,  0,  0,  0,  0,  0},
    // 3: TANK (MG)
    { 75, 70, 40,  6,  1,  1,  1, 45, 45, 55,  5, 30,   0,  0, 10, 40,   0,  0,  0,  0,  0,  0},
    // 4: MD_TANK (MG)
    {105, 95, 45,  8,  1,  1,  1, 45, 45, 55,  7, 35,   0,  0, 12, 45,   0,  0,  0,  0,  0,  0},
    // 5: NEOTANK (MG)
    {125,115, 65, 10,  1,  1,  1, 65, 65, 75, 17, 55,   0,  0, 22, 55,   0,  0,  0,  0,  0,  0},
    // 6: MEGA_TANK (MG)
    {135,125, 65, 10,  1,  1,  1, 65, 65, 75, 17, 55,   0,  0, 22, 55,   0,  0,  0,  0,  0,  0},
    // 7..13: no secondary
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    // 14: B_COPTER (MG)
    { 75, 75, 30,  6,  1,  1,  1, 20, 25, 35,  6, 35,   0,  0, 65, 95,   0,  0,  0,  0,  0,  0},
    // 15..16: no secondary
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    // 17: CRUISER (Anti-Air Gun — unlimited ammo)
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  55, 65,115,115,   0,  0,  0,  0,  0,  0},
    // 18..21: no secondary
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0},
    {  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,  0,  0,  0,   0,  0,  0,  0,  0,  0}
}};

// Returns base damage (0 if target cannot be attacked).
// Note: submerged Subs can only be attacked by Cruisers and Subs.
constexpr int get_base_damage(
    UnitType attacker, UnitType defender, int ammo, bool defender_submerged, bool& uses_primary
) {
    if (defender_submerged && attacker != UnitType::CRUISER && attacker != UnitType::SUB) {
        uses_primary = false;
        return 0;
    }
    const size_t a = static_cast<size_t>(attacker);
    const size_t d = static_cast<size_t>(defender);
    const int p = (ammo > 0) ? PRIMARY_DAMAGE[a][d] : 0;
    const int s = SECONDARY_DAMAGE[a][d];
    if (p > 0 && p >= s) {
        uses_primary = true;
        return p;
    }
    uses_primary = false;
    return s;
}

} // namespace aw