#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace aw {

constexpr int NUM_PLAYERS    = 2;
constexpr int NUM_UNITS      = 22;
constexpr int NUM_MOVE_TYPES = 7;
constexpr int NUM_TERRAINS   = 18;
constexpr int NUM_WEATHERS   = 3;
constexpr int NUM_COS        = 28;
constexpr int MAX_MAP_H      = 36; // Compile-time storage ceiling (36x36); runtime obs canvas is dynamic (obs_h x obs_w)
constexpr int MAX_MAP_W      = 36;
constexpr int MAX_HP         = 100; // Internal HP in [1..100]; visual HP = ceil(hp / 10)
constexpr uint8_t IMPASSABLE = 99;

// 22-unit roster (Stealth, Oozium, Piperunner, Black Bomb excluded)
enum class UnitType : uint8_t {
    // Land (0..11)
    INFANTRY   = 0,
    MECH       = 1,
    RECON      = 2,
    TANK       = 3,
    MD_TANK    = 4,
    NEOTANK    = 5,
    MEGA_TANK  = 6,
    APC        = 7,
    ARTILLERY  = 8,
    ROCKET     = 9,
    ANTI_AIR   = 10,
    MISSILE    = 11,
    // Air (12..15)
    FIGHTER    = 12,
    BOMBER     = 13,
    B_COPTER   = 14,
    T_COPTER   = 15,
    // Sea (16..21)
    BATTLESHIP = 16,
    CRUISER    = 17,
    LANDER     = 18,
    SUB        = 19,
    BLACK_BOAT = 20,
    CARRIER    = 21,
    NONE       = 255
};

enum class MoveType : uint8_t {
    FOOT   = 0, // Infantry
    BOOTS  = 1, // Mech
    TREADS = 2, // Tracked vehicles
    TIRES  = 3, // Wheeled vehicles
    AIR    = 4, // Air units
    SEA    = 5, // Combat ships & subs
    LANDER = 6  // Lander & Black Boat (can beach on Shoals)
};

enum class TerrainType : uint8_t {
    PLAIN      = 0,
    WOOD       = 1,
    MOUNTAIN   = 2,
    ROAD       = 3,
    RIVER      = 4,
    BRIDGE     = 5,
    SEA        = 6,
    REEF       = 7,
    SHOAL      = 8,
    HQ         = 9,
    CITY       = 10,
    BASE       = 11,
    AIRPORT    = 12,
    PORT       = 13,
    COMM_TOWER = 14,
    LAB        = 15,
    SILO       = 16,
    PIPE       = 17 // Impassable obstacle on maps that use pipes
};

enum class Weather : uint8_t {
    CLEAR = 0,
    RAIN  = 1,
    SNOW  = 2
};

enum class PowerState : uint8_t {
    NONE = 0,
    COP  = 1,
    SCOP = 2
};

enum class COId : uint8_t {
    // Orange Star (0..6)
    ANDY     = 0,
    MAX      = 1,
    SAMI     = 2,
    NELL     = 3,
    HACHI    = 4,
    JAKE     = 5,
    RACHEL   = 6,
    // Blue Moon (7..10)
    OLAF     = 7,
    GRIT     = 8,
    COLIN    = 9,
    SASHA    = 10,
    // Green Earth (11..14)
    EAGLE    = 11,
    DRAKE    = 12,
    JESS     = 13,
    JAVIER   = 14,
    // Yellow Comet (15..18)
    KANBEI   = 15,
    SONJA    = 16,
    SENSEI   = 17,
    GRIMM    = 18,
    // Black Hole (19..27)
    FLAK     = 19,
    LASH     = 20,
    ADDER    = 21,
    HAWKE    = 22,
    STURM    = 23,
    JUGGER   = 24,
    KOAL     = 25,
    KINDLE   = 26,
    VON_BOLT = 27
};

enum class VictoryReason : uint8_t {
    NONE             = 0,
    ROUT             = 1, // Opponent has 0 units left
    HQ_CAPTURE       = 2, // Captured any enemy HQ
    LAB_LOSS         = 3, // No-HQ map: opponent lost all pre-owned Labs
    CAPTURE_LIMIT    = 4, // Reached capture_limit (HQ/City/Base/Airport/Port only)
    DAYS_LIMIT_PROPS = 5, // Day limit reached: strictly more total properties
    DAYS_LIMIT_DRAW  = 6, // Day limit reached: tied total properties
    RESIGN           = 7, // Manual resign (CLI/eval only)
    MUTUAL_DRAW      = 8  // Mutual Set Draw (CLI/eval only)
};

// Unit classification bitflags
namespace UnitFlag {
    constexpr uint32_t FOOTSOLDIER = 1u << 0;
    constexpr uint32_t VEHICLE     = 1u << 1; // Ground non-footsoldier (Jess/Jake)
    constexpr uint32_t AIR         = 1u << 2;
    constexpr uint32_t NAVAL       = 1u << 3;
    constexpr uint32_t DIRECT      = 1u << 4; // Can attack at range 1
    constexpr uint32_t INDIRECT    = 1u << 5; // Range >= 2, cannot move and fire
    constexpr uint32_t TRANSPORT   = 1u << 6;
    constexpr uint32_t CAN_CAPTURE = 1u << 7;
    constexpr uint32_t COPTER      = 1u << 8; // Sensei bonus / Cruiser cargo
    constexpr uint32_t CAN_SUBMERGE= 1u << 9; // Sub dive/surface
    constexpr uint32_t CAN_SUPPLY  = 1u << 10;// APC resupply adjacent
    constexpr uint32_t CAN_REPAIR  = 1u << 11;// Black Boat repair adjacent
}

// Which unit categories a transport can load
enum class CargoClass : uint8_t {
    NONE        = 0,
    FOOTSOLDIER = 1, // APC, T-Copter, Black Boat
    LAND        = 2, // Lander
    COPTER      = 3, // Cruiser
    AIR         = 4  // Carrier
};

struct UnitSpec {
    std::string_view name;
    int cost;
    uint8_t move;
    uint8_t max_ammo;
    uint8_t max_fuel;
    uint8_t fuel_per_day;     // Daily upkeep (Sub uses 5 when submerged)
    uint8_t vision;
    uint8_t min_range;        // 0 if non-combat
    uint8_t max_range;        // 0 if non-combat
    MoveType move_type;
    TerrainType build_facility; // BASE, AIRPORT, or PORT
    uint8_t transport_cap;
    CargoClass cargo_class;
    uint32_t flags;
};

namespace UF = UnitFlag;
constexpr std::array<UnitSpec, NUM_UNITS> UNIT_SPECS = {{
    // Land (0..11)
    {"Infantry",   1000, 3, 0, 99, 0, 2, 1, 1, MoveType::FOOT,   TerrainType::BASE,    0, CargoClass::NONE,        UF::FOOTSOLDIER | UF::DIRECT | UF::CAN_CAPTURE},
    {"Mech",       3000, 2, 3, 70, 0, 2, 1, 1, MoveType::BOOTS,  TerrainType::BASE,    0, CargoClass::NONE,        UF::FOOTSOLDIER | UF::DIRECT | UF::CAN_CAPTURE},
    {"Recon",      4000, 8, 0, 80, 0, 5, 1, 1, MoveType::TIRES,  TerrainType::BASE,    0, CargoClass::NONE,        UF::VEHICLE | UF::DIRECT},
    {"Tank",       7000, 6, 9, 70, 0, 3, 1, 1, MoveType::TREADS, TerrainType::BASE,    0, CargoClass::NONE,        UF::VEHICLE | UF::DIRECT},
    {"Md.Tank",   16000, 5, 8, 50, 0, 1, 1, 1, MoveType::TREADS, TerrainType::BASE,    0, CargoClass::NONE,        UF::VEHICLE | UF::DIRECT},
    {"Neotank",   22000, 6, 9, 99, 0, 1, 1, 1, MoveType::TREADS, TerrainType::BASE,    0, CargoClass::NONE,        UF::VEHICLE | UF::DIRECT},
    {"MegaTank",  28000, 4, 3, 50, 0, 1, 1, 1, MoveType::TREADS, TerrainType::BASE,    0, CargoClass::NONE,        UF::VEHICLE | UF::DIRECT},
    {"APC",        5000, 6, 0, 60, 0, 1, 0, 0, MoveType::TREADS, TerrainType::BASE,    1, CargoClass::FOOTSOLDIER, UF::VEHICLE | UF::TRANSPORT | UF::CAN_SUPPLY},
    {"Artillery",  6000, 5, 9, 50, 0, 1, 2, 3, MoveType::TREADS, TerrainType::BASE,    0, CargoClass::NONE,        UF::VEHICLE | UF::INDIRECT},
    {"Rocket",    15000, 5, 6, 50, 0, 1, 3, 5, MoveType::TIRES,  TerrainType::BASE,    0, CargoClass::NONE,        UF::VEHICLE | UF::INDIRECT},
    {"Anti-Air",   8000, 6, 9, 60, 0, 2, 1, 1, MoveType::TREADS, TerrainType::BASE,    0, CargoClass::NONE,        UF::VEHICLE | UF::DIRECT},
    {"Missile",   12000, 4, 6, 50, 0, 5, 3, 5, MoveType::TIRES,  TerrainType::BASE,    0, CargoClass::NONE,        UF::VEHICLE | UF::INDIRECT},
    // Air (12..15)
    {"Fighter",   20000, 9, 9, 99, 5, 2, 1, 1, MoveType::AIR,    TerrainType::AIRPORT, 0, CargoClass::NONE,        UF::AIR | UF::DIRECT},
    {"Bomber",    22000, 7, 9, 99, 5, 2, 1, 1, MoveType::AIR,    TerrainType::AIRPORT, 0, CargoClass::NONE,        UF::AIR | UF::DIRECT},
    {"B-Copter",   9000, 6, 6, 99, 2, 3, 1, 1, MoveType::AIR,    TerrainType::AIRPORT, 0, CargoClass::NONE,        UF::AIR | UF::DIRECT | UF::COPTER},
    {"T-Copter",   5000, 6, 0, 99, 2, 2, 0, 0, MoveType::AIR,    TerrainType::AIRPORT, 1, CargoClass::FOOTSOLDIER, UF::AIR | UF::TRANSPORT | UF::COPTER},
    // Sea (16..21)
    {"Battleship",28000, 5, 9, 99, 1, 2, 2, 6, MoveType::SEA,    TerrainType::PORT,    0, CargoClass::NONE,        UF::NAVAL | UF::INDIRECT},
    {"Cruiser",   18000, 6, 9, 99, 1, 3, 1, 1, MoveType::SEA,    TerrainType::PORT,    2, CargoClass::COPTER,      UF::NAVAL | UF::DIRECT | UF::TRANSPORT},
    {"Lander",    12000, 6, 0, 99, 1, 1, 0, 0, MoveType::LANDER, TerrainType::PORT,    2, CargoClass::LAND,        UF::NAVAL | UF::TRANSPORT},
    {"Sub",       20000, 5, 6, 60, 1, 5, 1, 1, MoveType::SEA,    TerrainType::PORT,    0, CargoClass::NONE,        UF::NAVAL | UF::DIRECT | UF::CAN_SUBMERGE},
    {"BlackBoat",  7500, 7, 0, 50, 1, 1, 0, 0, MoveType::LANDER, TerrainType::PORT,    2, CargoClass::FOOTSOLDIER, UF::NAVAL | UF::TRANSPORT | UF::CAN_REPAIR},
    {"Carrier",   30000, 5, 9, 99, 1, 4, 3, 8, MoveType::SEA,    TerrainType::PORT,    2, CargoClass::AIR,         UF::NAVAL | UF::INDIRECT | UF::TRANSPORT}
}};

struct TerrainSpec {
    std::string_view name;
    uint8_t defense_stars;
    bool is_property;        // Counts toward Days Limit tiebreaker & capturable
    bool is_urban;           // Kindle bonus (HQ, City, Base, Airport, Port, CommTower, Lab)
    bool is_cap_limit_prop;  // Counts toward Capture Limit (excludes CommTower & Lab)
    bool generates_income;   // HQ, City, Base, Airport, Port
    // move_cost[weather][move_type] where move_type = FOOT,BOOTS,TREADS,TIRES,AIR,SEA,LANDER
    std::array<std::array<uint8_t, NUM_MOVE_TYPES>, NUM_WEATHERS> move_cost;
};

constexpr uint8_t X = IMPASSABLE;
constexpr std::array<TerrainSpec, NUM_TERRAINS> TERRAIN_SPECS = {{
    // 0: PLAIN
    {"Plain", 1, false, false, false, false, {{
        {1, 1, 1, 2, 1, X, X}, // Clear
        {1, 1, 2, 3, 1, X, X}, // Rain
        {2, 1, 2, 3, 2, X, X}  // Snow
    }}},
    // 1: WOOD
    {"Wood", 2, false, false, false, false, {{
        {1, 1, 2, 3, 1, X, X},
        {1, 1, 3, 4, 1, X, X},
        {2, 1, 3, 4, 2, X, X}
    }}},
    // 2: MOUNTAIN
    {"Mountain", 4, false, false, false, false, {{
        {2, 1, X, X, 1, X, X},
        {2, 1, X, X, 1, X, X},
        {4, 2, X, X, 2, X, X}
    }}},
    // 3: ROAD
    {"Road", 0, false, false, false, false, {{
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 2, X, X}
    }}},
    // 4: RIVER
    {"River", 0, false, false, false, false, {{
        {2, 1, X, X, 1, X, X},
        {2, 1, X, X, 1, X, X},
        {2, 1, X, X, 2, X, X}
    }}},
    // 5: BRIDGE
    {"Bridge", 0, false, false, false, false, {{
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 2, X, X}
    }}},
    // 6: SEA
    {"Sea", 0, false, false, false, false, {{
        {X, X, X, X, 1, 1, 1},
        {X, X, X, X, 1, 1, 1},
        {X, X, X, X, 2, 2, 2}
    }}},
    // 7: REEF
    {"Reef", 1, false, false, false, false, {{
        {X, X, X, X, 1, 2, 2},
        {X, X, X, X, 1, 2, 2},
        {X, X, X, X, 2, 2, 2}
    }}},
    // 8: SHOAL
    {"Shoal", 0, false, false, false, false, {{
        {1, 1, 1, 1, 1, X, 1},
        {1, 1, 1, 1, 1, X, 1},
        {1, 1, 1, 1, 2, X, 1}
    }}},
    // 9: HQ
    {"HQ", 4, true, true, true, true, {{
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 2, X, X}
    }}},
    // 10: CITY
    {"City", 3, true, true, true, true, {{
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 2, X, X}
    }}},
    // 11: BASE (Factory)
    {"Base", 3, true, true, true, true, {{
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 2, X, X}
    }}},
    // 12: AIRPORT
    {"Airport", 3, true, true, true, true, {{
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 2, X, X}
    }}},
    // 13: PORT
    {"Port", 3, true, true, true, true, {{
        {1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 2, 2, 2}
    }}},
    // 14: COMM_TOWER (+10% attack, NOT counted in capture limit)
    {"CommTower", 3, true, true, false, false, {{
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 2, X, X}
    }}},
    // 15: LAB (acts as HQ if map has no HQs; NOT counted in capture limit)
    {"Lab", 3, true, true, false, false, {{
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 2, X, X}
    }}},
    // 16: SILO (launchable by Infantry/Mech, NOT urban, NOT capturable property)
    {"Silo", 3, false, false, false, false, {{
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 1, X, X},
        {1, 1, 1, 1, 2, X, X}
    }}},
    // 17: PIPE (impassable obstacle)
    {"Pipe", 0, false, false, false, false, {{
        {X, X, X, X, X, X, X},
        {X, X, X, X, X, X, X},
        {X, X, X, X, X, X, X}
    }}}
}};

constexpr int visual_hp(int internal_hp) {
    return (internal_hp <= 0) ? 0 : (internal_hp + 9) / 10;
}

constexpr bool has_flag(UnitType u, uint32_t flag) {
    return (UNIT_SPECS[static_cast<size_t>(u)].flags & flag) != 0;
}

constexpr bool can_load_cargo(UnitType transport, UnitType passenger) {
    const auto& ts = UNIT_SPECS[static_cast<size_t>(transport)];
    const auto& ps = UNIT_SPECS[static_cast<size_t>(passenger)];
    switch (ts.cargo_class) {
        case CargoClass::FOOTSOLDIER: return (ps.flags & UF::FOOTSOLDIER) != 0;
        case CargoClass::LAND:        return (ps.flags & (UF::FOOTSOLDIER | UF::VEHICLE)) != 0;
        case CargoClass::COPTER:      return (ps.flags & UF::COPTER) != 0;
        case CargoClass::AIR:         return (ps.flags & UF::AIR) != 0;
        default:                      return false;
    }
}

} // namespace aw
