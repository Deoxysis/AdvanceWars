from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import aw_sim

# Exact enum indices matching cpp/include/aw/constants.hpp
TERRAIN: Dict[str, int] = {
    "PLAIN": 0,
    "WOOD": 1,
    "MOUNTAIN": 2,
    "ROAD": 3,
    "RIVER": 4,
    "BRIDGE": 5,
    "SEA": 6,
    "REEF": 7,
    "SHOAL": 8,
    "HQ": 9,
    "CITY": 10,
    "BASE": 11,
    "AIRPORT": 12,
    "PORT": 13,
    "COMM_TOWER": 14,
    "LAB": 15,
    "SILO": 16,
    "PIPE": 17,
}

UNIT: Dict[str, int] = {
    "INFANTRY": 0,
    "MECH": 1,
    "RECON": 2,
    "TANK": 3,
    "MD_TANK": 4,
    "NEOTANK": 5,
    "MEGA_TANK": 6,
    "APC": 7,
    "ARTILLERY": 8,
    "ROCKET": 9,
    "ANTI_AIR": 10,
    "MISSILE": 11,
    "FIGHTER": 12,
    "BOMBER": 13,
    "B_COPTER": 14,
    "T_COPTER": 15,
    "BATTLESHIP": 16,
    "CRUISER": 17,
    "LANDER": 18,
    "SUB": 19,
    "BLACK_BOAT": 20,
    "CARRIER": 21,
}

# Canonical AWBW country turn order (prevents top-left scan order from swapping P1/P2 & FTA counters)
_AWBW_COUNTRY_ORDER: List[str] = [
    "os", "bm", "ge", "yc", "bh", "rf", "gs", "bd", "ab", "js",
    "ci", "pc", "tg", "pl", "ar", "wn", "aa", "ne", "sc", "uw",
]
_AWBW_COUNTRY_RANK: Dict[str, int] = {c: i for i, c in enumerate(_AWBW_COUNTRY_ORDER)}

# Normalize AWBW unit names / sprite stems -> UNIT enum keys
_AWBW_UNIT_ALIASES: Dict[str, str] = {
    "infantry": "INFANTRY",
    "mech": "MECH",
    "recon": "RECON",
    "tank": "TANK",
    "mdtank": "MD_TANK",
    "md_tank": "MD_TANK",
    "md.tank": "MD_TANK",
    "mediumtank": "MD_TANK",
    "neotank": "NEOTANK",
    "megatank": "MEGA_TANK",
    "mega_tank": "MEGA_TANK",
    "apc": "APC",
    "artillery": "ARTILLERY",
    "rocket": "ROCKET",
    "antiair": "ANTI_AIR",
    "anti_air": "ANTI_AIR",
    "anti-air": "ANTI_AIR",
    "missile": "MISSILE",
    "fighter": "FIGHTER",
    "bomber": "BOMBER",
    "bcopter": "B_COPTER",
    "b_copter": "B_COPTER",
    "b-copter": "B_COPTER",
    "battlecopter": "B_COPTER",
    "tcopter": "T_COPTER",
    "t_copter": "T_COPTER",
    "t-copter": "T_COPTER",
    "transportcopter": "T_COPTER",
    "battleship": "BATTLESHIP",
    "cruiser": "CRUISER",
    "lander": "LANDER",
    "sub": "SUB",
    "submarine": "SUB",
    "blackboat": "BLACK_BOAT",
    "black_boat": "BLACK_BOAT",
    "bboat": "BLACK_BOAT",
    "carrier": "CARRIER",
}

OWNER_NEUTRAL = aw_sim.OWNER_NEUTRAL  # 2

# Two-character ASCII token -> (terrain_id, owner)
_TOKENS: Dict[str, Tuple[int, int]] = {
    "..": (TERRAIN["PLAIN"], OWNER_NEUTRAL),
    "WW": (TERRAIN["WOOD"], OWNER_NEUTRAL),
    "MM": (TERRAIN["MOUNTAIN"], OWNER_NEUTRAL),
    "==": (TERRAIN["ROAD"], OWNER_NEUTRAL),
    "~~": (TERRAIN["RIVER"], OWNER_NEUTRAL),
    "BR": (TERRAIN["BRIDGE"], OWNER_NEUTRAL),
    "SS": (TERRAIN["SEA"], OWNER_NEUTRAL),
    "RF": (TERRAIN["REEF"], OWNER_NEUTRAL),
    "SH": (TERRAIN["SHOAL"], OWNER_NEUTRAL),
    "SL": (TERRAIN["SILO"], OWNER_NEUTRAL),
    "PP": (TERRAIN["PIPE"], OWNER_NEUTRAL),
    "H0": (TERRAIN["HQ"], 0),
    "H1": (TERRAIN["HQ"], 1),
    "C.": (TERRAIN["CITY"], OWNER_NEUTRAL),
    "C0": (TERRAIN["CITY"], 0),
    "C1": (TERRAIN["CITY"], 1),
    "F.": (TERRAIN["BASE"], OWNER_NEUTRAL),
    "F0": (TERRAIN["BASE"], 0),
    "F1": (TERRAIN["BASE"], 1),
    "A.": (TERRAIN["AIRPORT"], OWNER_NEUTRAL),
    "A0": (TERRAIN["AIRPORT"], 0),
    "A1": (TERRAIN["AIRPORT"], 1),
    "P.": (TERRAIN["PORT"], OWNER_NEUTRAL),
    "P0": (TERRAIN["PORT"], 0),
    "P1": (TERRAIN["PORT"], 1),
    "T.": (TERRAIN["COMM_TOWER"], OWNER_NEUTRAL),
    "T0": (TERRAIN["COMM_TOWER"], 0),
    "T1": (TERRAIN["COMM_TOWER"], 1),
    "L.": (TERRAIN["LAB"], OWNER_NEUTRAL),
    "L0": (TERRAIN["LAB"], 0),
    "L1": (TERRAIN["LAB"], 1),
}


def _build_default_awbw_property_table() -> Dict[int, Tuple[str, Optional[str]]]:
    """Verified AWBW terrain_map.php mapping for owned/neutral properties across all armies."""
    tbl: Dict[int, Tuple[str, Optional[str]]] = {}

    # Classic 5-tile country blocks: (CITY, BASE, AIRPORT, PORT, HQ)
    classic_props = ("CITY", "BASE", "AIRPORT", "PORT", "HQ")
    classic_blocks = (
        ("os", 38),  # Orange Star
        ("bm", 43),  # Blue Moon
        ("ge", 48),  # Green Earth
        ("yc", 53),  # Yellow Comet
        ("rf", 81),  # Red Fire
        ("gs", 86),  # Grey Sky
        ("bh", 91),  # Black Hole
        ("bd", 96),  # Brown Desert
        ("ab", 117), # Amber Blossom
        ("js", 122), # Jade Sun
    )
    for code, start in classic_blocks:
        for offset, ptype in enumerate(classic_props):
            tbl[start + offset] = (ptype, code)

    # Comm Towers (verified against awbw.amarriner.com/terrain_map.php)
    comm_towers: Dict[int, Optional[str]] = {
        127: "ab",
        128: "bh",
        129: "bm",
        130: "bd",
        131: "ge",
        132: "js",
        133: None,  # Neutral Com Tower
        134: "os",
        135: "rf",
        136: "yc",
        137: "gs",
    }
    for tid, code in comm_towers.items():
        tbl[tid] = ("COMM_TOWER", code)

    # Labs (verified against awbw.amarriner.com/terrain_map.php)
    labs: Dict[int, Optional[str]] = {
        138: "ab",
        139: "bh",
        140: "bm",
        141: "bd",
        142: "ge",
        143: "gs",
        144: "js",
        145: None,  # Neutral Lab
        146: "os",
        147: "rf",
        148: "yc",
    }
    for tid, code in labs.items():
        tbl[tid] = ("LAB", code)

    # Modern 7-tile country blocks: (AIRPORT, BASE, CITY, COMM_TOWER, HQ, LAB, PORT)
    modern_props = ("AIRPORT", "BASE", "CITY", "COMM_TOWER", "HQ", "LAB", "PORT")
    modern_blocks = (
        ("ci", 149),  # Cobalt Ice (149..155)
        ("pc", 156),  # Pink Cosmos (156..162)
        ("tg", 163),  # Teal Galaxy (163..169)
        ("pl", 170),  # Purple Lightning (170..176)
        ("ar", 181),  # Acid Rain (181..187)
        ("wn", 188),  # White Nova (188..194)
        ("aa", 196),  # Azure Asteroid (196..202)
        ("ne", 203),  # Noir Eclipse (203..209)
        ("sc", 210),  # Silver Claw (210..216)
        ("uw", 217),  # Umber Wilds (217..223)
    )
    for code, start in modern_blocks:
        for offset, ptype in enumerate(modern_props):
            tbl[start + offset] = (ptype, code)

    return tbl


_AWBW_PROP_TABLE: Dict[int, Tuple[str, Optional[str]]] = _build_default_awbw_property_table()
# 113, 114 = live destructible 99HP Pipe Seams; 195 = Teleport Tile (not supported in aw_sim)
_AWBW_UNSUPPORTED_TILES = {113, 114, 195}


@dataclass
class MapSpec:
    name: str
    stage: int  # 1 = micro bootcamp, 2 = standard ground/air, 3 = full pool (silo/naval/lab/AWBW)
    height: int
    width: int
    tiles: List[List[Tuple[int, int]]]  # [y][x] = (terrain_id, owner)
    units: List[Tuple[int, int, int, int, int]] = field(default_factory=list)  # (y, x, owner, unit_id, hp)
    initial_funds: int = 1000
    silo_used: List[Tuple[int, int]] = field(default_factory=list)  # Empty silos (AWBW tile 112)
    capture_limit: int = 0  # Optional recommended AWBW capture limit (0 = disabled)

    def to_cpp(self) -> aw_sim.MapData:
        md = aw_sim.MapData()
        md.name = self.name
        md.height = self.height
        md.width = self.width
        md.initial_funds = self.initial_funds
        for y in range(self.height):
            for x in range(self.width):
                t, o = self.tiles[y][x]
                md.set_tile(y, x, t, o)
        for y, x in self.silo_used:
            if hasattr(md, "set_silo_used"):
                md.set_silo_used(y, x, True)
        for y, x, o, u, hp in self.units:
            md.add_unit(y, x, o, u, hp)
        return md

    def count_cap_limit_props(self) -> int:
        """Counts total capturable properties eligible for AWBW Capture Limit (HQ/City/Base/Airport/Port)."""
        cap_terrains = {
            TERRAIN["HQ"], TERRAIN["CITY"], TERRAIN["BASE"], TERRAIN["AIRPORT"], TERRAIN["PORT"]
        }
        return sum(1 for row in self.tiles for t, _ in row if t in cap_terrains)


def _swap_owner(owner: int) -> int:
    if owner == 0:
        return 1
    if owner == 1:
        return 0
    return OWNER_NEUTRAL


def rotate_map_180(spec: MapSpec, swap_owners: bool = False) -> MapSpec:
    """Rotates map coordinates 180 degrees.
    With swap_owners=False, P0 spawns in the opposite corner (prevents spatial bias).
    """
    h, w = spec.height, spec.width
    new_tiles = [[(0, OWNER_NEUTRAL) for _ in range(w)] for _ in range(h)]
    for y in range(h):
        for x in range(w):
            t, o = spec.tiles[y][x]
            new_tiles[h - 1 - y][w - 1 - x] = (t, _swap_owner(o) if swap_owners else o)
    new_units = [
        (h - 1 - y, w - 1 - x, _swap_owner(o) if swap_owners else o, u, hp)
        for (y, x, o, u, hp) in spec.units
    ]
    new_silo_used = [(h - 1 - y, w - 1 - x) for (y, x) in spec.silo_used]
    suffix = "_rot180_swapped" if swap_owners else "_rot180"
    return MapSpec(
        name=spec.name + suffix,
        stage=spec.stage,
        height=h,
        width=w,
        tiles=new_tiles,
        units=new_units,
        initial_funds=spec.initial_funds,
        silo_used=new_silo_used,
        capture_limit=spec.capture_limit,
    )


def _from_ascii(
    name: str,
    stage: int,
    grid_str: str,
    units: List[Tuple[int, int, int, str, int]],
    initial_funds: int = 1000,
) -> MapSpec:
    rows = [r.strip().split() for r in grid_str.strip().splitlines() if r.strip()]
    h = len(rows)
    w = len(rows[0])
    tiles = []
    for r in rows:
        if len(r) != w:
            raise ValueError(f"Map {name}: inconsistent row length {len(r)} != {w}")
        tiles.append([_TOKENS[tok] for tok in r])
    parsed_units = [(y, x, o, UNIT[uname], hp) for (y, x, o, uname, hp) in units]
    return MapSpec(name, stage, h, w, tiles, parsed_units, initial_funds)


def _build_sym_180(
    name: str,
    stage: int,
    h: int,
    w: int,
    p0_features: List[Tuple[int, int, str]],
    p0_units: List[Tuple[int, int, str, int]],
    initial_funds: int = 1000,
) -> MapSpec:
    """Places P0-side features and mirrors every tile/unit 180 degrees for P1."""
    tiles = [[(TERRAIN["PLAIN"], OWNER_NEUTRAL) for _ in range(w)] for _ in range(h)]
    for y, x, tok in p0_features:
        t, o = _TOKENS[tok]
        tiles[y][x] = (t, o)
        my, mx = h - 1 - y, w - 1 - x
        if not (my == y and mx == x):
            tiles[my][mx] = (t, _swap_owner(o))

    units: List[Tuple[int, int, int, int, int]] = []
    seen = set()
    for y, x, uname, hp in p0_units:
        uid = UNIT[uname]
        units.append((y, x, 0, uid, hp))
        seen.add((y, x))
        my, mx = h - 1 - y, w - 1 - x
        if (my, mx) not in seen:
            units.append((my, mx, 1, uid, hp))
            seen.add((my, mx))
    return MapSpec(name, stage, h, w, tiles, units, initial_funds)


def _build_builtin_maps() -> Dict[str, MapSpec]:
    maps: Dict[str, MapSpec] = {}

    # 1. Stage 1: 8x8 Micro Bootcamp (fast combat + capture drills)
    maps["micro_8x8"] = _from_ascii(
        "micro_8x8",
        stage=1,
        grid_str="""
        H0 F0 == == C. .. WW ..
        F0 C0 .. WW .. .. .. C.
        == .. WW .. .. C. MM ..
        == WW .. C. .. .. .. ==
        == .. .. .. C. .. WW ==
        .. MM C. .. .. WW .. ==
        C. .. .. .. WW .. C1 F1
        .. WW .. C. == == F1 H1
        """,
        units=[
            (1, 2, 0, "INFANTRY", 100),
            (2, 1, 0, "TANK", 100),
            (6, 5, 1, "INFANTRY", 100),
            (5, 6, 1, "TANK", 100),
        ],
        initial_funds=1000,
    )

    # 2. Stage 1: 10x10 Twin Roads (2 Bases, 1 Airport, 2 Comm Towers)
    maps["twin_roads_10x10"] = _build_sym_180(
        "twin_roads_10x10",
        stage=1,
        h=10,
        w=10,
        p0_features=[
            (1, 1, "H0"), (0, 1, "F0"), (1, 0, "F0"), (2, 2, "C0"), (0, 3, "A0"),
            (1, 2, "=="), (1, 3, "=="), (1, 4, "=="), (1, 5, "=="), (2, 5, "=="), (3, 5, "=="), (4, 5, "=="),
            (2, 1, "=="), (3, 1, "=="), (4, 1, "=="), (4, 2, "=="), (4, 3, "=="), (4, 4, "=="),
            (0, 5, "C."), (2, 4, "C."), (3, 0, "C."), (4, 0, "WW"), (3, 3, "WW"), (2, 6, "WW"),
            (3, 2, "MM"), (2, 7, "MM"), (4, 3, "C."), (1, 7, "C."), (3, 6, "T."),
        ],
        p0_units=[
            (1, 2, "INFANTRY", 100),
            (2, 1, "INFANTRY", 100),
            (2, 3, "TANK", 100),
        ],
        initial_funds=1000,
    )

    # 3. Stage 2: 12x12 Competitive Ground/Air Skirmish
    maps["spann_lite_12x12"] = _build_sym_180(
        "spann_lite_12x12",
        stage=2,
        h=12,
        w=12,
        p0_features=[
            (1, 1, "H0"), (0, 1, "F0"), (1, 0, "F0"), (2, 1, "F0"), (0, 3, "A0"),
            (1, 2, "C0"), (2, 0, "C0"),
            *[(1, x, "==") for x in range(3, 8)],
            *[(y, 2, "==") for y in range(2, 6)],
            *[(5, x, "==") for x in range(2, 7)],
            (0, 5, "C."), (2, 4, "C."), (3, 1, "C."), (4, 3, "C."), (4, 5, "C."),
            (2, 7, "C."), (5, 0, "C."), (3, 6, "T."),
            (2, 3, "WW"), (3, 4, "WW"), (4, 1, "WW"), (4, 6, "WW"), (1, 8, "WW"),
            (3, 3, "MM"), (4, 4, "MM"), (2, 6, "MM"), (5, 4, "~~"), (5, 5, "BR"),
        ],
        p0_units=[
            (1, 3, "INFANTRY", 100),
            (2, 2, "INFANTRY", 100),
        ],
        initial_funds=1000,
    )

    # 4. Stage 2: 14x14 Silo Valley (River, 3 Bridges, 2 Neutral Silos)
    maps["silo_valley_14x14"] = _build_sym_180(
        "silo_valley_14x14",
        stage=2,
        h=14,
        w=14,
        p0_features=[
            (1, 1, "H0"), (0, 1, "F0"), (1, 0, "F0"), (2, 0, "F0"), (0, 3, "A0"),
            (1, 2, "C0"), (2, 2, "C0"),
            (6, 0, "~~"), (6, 1, "~~"), (6, 2, "BR"), (6, 3, "~~"), (6, 4, "~~"),
            (6, 5, "~~"), (6, 6, "BR"), (6, 7, "~~"), (6, 8, "~~"), (6, 9, "~~"),
            (6, 10, "~~"), (6, 11, "BR"), (6, 12, "~~"), (6, 13, "~~"),
            *[(y, 2, "==") for y in range(3, 6)],
            *[(1, x, "==") for x in range(3, 12)],
            *[(y, 6, "==") for y in range(2, 6)],
            *[(y, 11, "==") for y in range(2, 6)],
            (5, 4, "SL"), (3, 9, "T."),
            (0, 6, "C."), (2, 5, "C."), (3, 1, "C."), (4, 3, "C."),
            (4, 7, "C."), (5, 9, "C."), (2, 10, "C."), (4, 12, "C."),
            (3, 3, "WW"), (4, 5, "WW"), (5, 7, "WW"), (2, 8, "WW"), (5, 1, "WW"),
            (3, 5, "MM"), (4, 8, "MM"), (2, 12, "MM"),
        ],
        p0_units=[
            (2, 1, "INFANTRY", 100),
            (1, 3, "INFANTRY", 100),
            (3, 2, "RECON", 100),
        ],
        initial_funds=1000,
    )

    # 5. Stage 3: 15x15 Coastal Front (Combined Ground + Air + Naval)
    maps["coastal_front_15x15"] = _build_sym_180(
        "coastal_front_15x15",
        stage=3,
        h=15,
        w=15,
        p0_features=[
            (1, 1, "H0"), (0, 1, "F0"), (1, 0, "F0"), (0, 3, "A0"), (2, 0, "C0"), (1, 2, "C0"),
            *[(y, x, "SS") for y in range(0, 7) for x in range(10, 15)],
            (1, 10, "P0"), (3, 10, "SH"), (5, 10, "SH"),
            (2, 12, "RF"), (4, 13, "RF"), (6, 11, "RF"),
            (7, 7, "T."), (6, 7, "C."), (5, 6, "C."), (4, 4, "C."), (2, 5, "C."),
            (0, 6, "C."), (3, 2, "C."), (5, 1, "C."), (3, 8, "C."),
            *[(1, x, "==") for x in range(3, 10)],
            *[(y, 3, "==") for y in range(2, 7)],
            *[(6, x, "==") for x in range(3, 7)],
            (2, 4, "WW"), (4, 2, "WW"), (5, 5, "WW"), (3, 7, "WW"), (6, 8, "WW"),
            (3, 5, "MM"), (4, 7, "MM"), (2, 8, "MM"),
        ],
        p0_units=[
            (1, 3, "INFANTRY", 100),
            (2, 2, "INFANTRY", 100),
        ],
        initial_funds=2000,
    )

    # 6. Stage 3: 12x12 Lab Rush (NO HQs -> AWBW Lab-as-HQ Victory Rule!)
    maps["lab_rush_12x12"] = _build_sym_180(
        "lab_rush_12x12",
        stage=3,
        h=12,
        w=12,
        p0_features=[
            (0, 0, "L0"), (2, 2, "L0"),
            (0, 1, "F0"), (1, 0, "F0"), (1, 2, "F0"), (0, 3, "A0"),
            (1, 1, "C0"), (2, 0, "C0"),
            *[(1, x, "==") for x in range(3, 8)],
            *[(y, 3, "==") for y in range(2, 6)],
            (0, 5, "C."), (2, 5, "C."), (3, 1, "C."), (4, 2, "C."), (4, 5, "C."),
            (5, 4, "C."), (2, 7, "C."), (5, 0, "C."),
            (3, 4, "WW"), (4, 1, "WW"), (2, 6, "WW"), (5, 2, "WW"),
            (3, 2, "MM"), (4, 4, "MM"), (1, 8, "MM"),
        ],
        p0_units=[
            (1, 3, "INFANTRY", 100),
            (2, 1, "INFANTRY", 100),
        ],
        initial_funds=1000,
    )

    # 7. Stage 3: 16x16 Grand Plains (Full Macro Economy & CO Power Pacing)
    maps["grand_plains_16x16"] = _build_sym_180(
        "grand_plains_16x16",
        stage=3,
        h=16,
        w=16,
        p0_features=[
            (1, 1, "H0"), (0, 1, "F0"), (1, 0, "F0"), (2, 1, "F0"), (1, 2, "F0"), (0, 4, "A0"),
            (2, 0, "C0"), (0, 2, "C0"),
            *[(1, x, "==") for x in range(3, 13)],
            *[(y, 3, "==") for y in range(2, 8)],
            *[(y, 8, "==") for y in range(2, 8)],
            *[(7, x, "==") for x in range(3, 12)],
            (0, 6, "C."), (0, 10, "C."), (2, 5, "C."), (2, 10, "C."),
            (3, 1, "C."), (4, 5, "C."), (4, 9, "C."), (4, 13, "C."),
            (6, 1, "C."), (6, 4, "C."), (6, 7, "C."), (6, 11, "C."),
            (5, 7, "T."), (3, 12, "T."),
            (2, 4, "WW"), (3, 6, "WW"), (4, 2, "WW"), (5, 5, "WW"),
            (5, 10, "WW"), (6, 9, "WW"), (2, 12, "WW"), (7, 1, "WW"),
            (3, 4, "MM"), (4, 7, "MM"), (3, 11, "MM"), (6, 6, "MM"), (5, 13, "MM"),
        ],
        p0_units=[
            (1, 3, "INFANTRY", 100),
            (2, 2, "INFANTRY", 100),
        ],
        initial_funds=1000,
    )

    return maps


BUILTIN_MAPS: Dict[str, MapSpec] = _build_builtin_maps()

# ---------------------------------------------------------------------------
# AWBW CSV & JSON decoding (all 20+ AWBW countries, canonical turn order,
# empty silos, broken seams, and pre-deployed units including locked HQ units)
# ---------------------------------------------------------------------------

def _normalize_unit_name(raw_name: str) -> int:
    if raw_name.strip().upper() in UNIT:
        return UNIT[raw_name.strip().upper()]
    key = re.sub(r"[\s]+", "", raw_name.strip().lower())
    if key in _AWBW_UNIT_ALIASES:
        return UNIT[_AWBW_UNIT_ALIASES[key]]
    key_clean = re.sub(r"[^a-z]", "", raw_name.strip().lower())
    if key_clean in _AWBW_UNIT_ALIASES:
        return UNIT[_AWBW_UNIT_ALIASES[key_clean]]
    raise ValueError(f"Unsupported AWBW unit for aw_sim: {raw_name!r}")


def _infer_stage(tiles: List[List[Tuple[int, int]]]) -> int:
    """Assigns curriculum stage automatically for imported AWBW maps."""
    h = len(tiles)
    w = len(tiles[0]) if h else 0
    has_advanced = any(
        t in (TERRAIN["PORT"], TERRAIN["SEA"], TERRAIN["LAB"], TERRAIN["SILO"])
        for row in tiles
        for t, _ in row
    )
    if has_advanced or max(h, w) > 16:
        return 3
    if max(h, w) > 10:
        return 2
    return 1


def _decode_awbw_grid(
    rows: List[List[int]],
    extra_prop_table: Optional[Dict[int, Tuple[str, Optional[str]]]] = None,
    country_order: Optional[List[str]] = None,
) -> Tuple[List[List[Tuple[int, int]]], Dict[str, int], List[Tuple[int, int]]]:
    if not rows or not rows[0]:
        raise ValueError("Empty AWBW terrain grid")
    h = len(rows)
    w = len(rows[0])
    if any(len(r) != w for r in rows):
        raise ValueError(f"Inconsistent AWBW row widths in {h}x{w} grid")
    if h > aw_sim.MAX_MAP_H or w > aw_sim.MAX_MAP_W:
        raise ValueError(f"AWBW map {h}x{w} exceeds MAX_MAP ({aw_sim.MAX_MAP_H}x{aw_sim.MAX_MAP_W})")

    prop_table = _AWBW_PROP_TABLE
    if extra_prop_table:
        prop_table = {**_AWBW_PROP_TABLE, **extra_prop_table}

    # Pass 1: Discover countries & validate every tile ID
    found_countries_set: set[str] = set()
    for r in rows:
        for tid in r:
            if tid in _AWBW_UNSUPPORTED_TILES:
                raise ValueError(f"Unsupported AWBW tile ID {tid} (live Pipe Seam or Teleporter)")
            if tid in prop_table:
                _, country = prop_table[tid]
                if country is not None:
                    found_countries_set.add(country.lower())

    if len(found_countries_set) != 2:
        raise ValueError(f"Only 1v1 (2-player) AWBW maps are supported (found {len(found_countries_set)}: {sorted(found_countries_set)})")

    # Assign Player 0 / Player 1 by explicit country_order if valid, else canonical AWBW turn order!
    if country_order and len(country_order) == 2:
        co_low = [str(c).lower() for c in country_order]
        if set(co_low) == found_countries_set:
            ordered_countries = co_low
        else:
            ordered_countries = sorted(found_countries_set, key=lambda c: (_AWBW_COUNTRY_RANK.get(c, 999), c))
    else:
        ordered_countries = sorted(found_countries_set, key=lambda c: (_AWBW_COUNTRY_RANK.get(c, 999), c))

    faction_map: Dict[str, int] = {ordered_countries[0]: 0, ordered_countries[1]: 1}
    silo_used: List[Tuple[int, int]] = []

    def decode_tid(y: int, x: int, tid: int) -> Tuple[int, int]:
        if tid == 1:
            return TERRAIN["PLAIN"], OWNER_NEUTRAL
        if tid == 2:
            return TERRAIN["MOUNTAIN"], OWNER_NEUTRAL
        if tid == 3:
            return TERRAIN["WOOD"], OWNER_NEUTRAL
        if 4 <= tid <= 14:
            return TERRAIN["RIVER"], OWNER_NEUTRAL
        if 15 <= tid <= 25:
            return TERRAIN["ROAD"], OWNER_NEUTRAL
        if tid in (26, 27):
            return TERRAIN["BRIDGE"], OWNER_NEUTRAL
        if tid == 28:
            return TERRAIN["SEA"], OWNER_NEUTRAL
        if 29 <= tid <= 32:
            return TERRAIN["SHOAL"], OWNER_NEUTRAL
        if tid == 33:
            return TERRAIN["REEF"], OWNER_NEUTRAL
        if tid == 34:
            return TERRAIN["CITY"], OWNER_NEUTRAL
        if tid == 35:
            return TERRAIN["BASE"], OWNER_NEUTRAL
        if tid == 36:
            return TERRAIN["AIRPORT"], OWNER_NEUTRAL
        if tid == 37:
            return TERRAIN["PORT"], OWNER_NEUTRAL
        if 101 <= tid <= 110:
            return TERRAIN["PIPE"], OWNER_NEUTRAL
        if tid == 111:
            return TERRAIN["SILO"], OWNER_NEUTRAL
        if tid == 112:
            # AWBW Empty Silo: 3-star defense terrain, already fired (silo_used=1)
            silo_used.append((y, x))
            return TERRAIN["SILO"], OWNER_NEUTRAL
        if tid in (115, 116):
            # AWBW Broken Pipe Seam: passable Plains
            return TERRAIN["PLAIN"], OWNER_NEUTRAL
        if tid in prop_table:
            ptype, country = prop_table[tid]
            owner = OWNER_NEUTRAL if country is None else faction_map[country.lower()]
            return TERRAIN[ptype], owner
        raise ValueError(f"Unknown AWBW terrain tile ID: {tid}")

    tiles = [[decode_tid(y, x, tid) for x, tid in enumerate(r)] for y, r in enumerate(rows)]
    return tiles, faction_map, silo_used


def load_awbw_csv(
    csv_text: str,
    name: str = "awbw_custom",
    stage: Optional[int] = None,
    initial_funds: int = 0,
    extra_prop_table: Optional[Dict[int, Tuple[str, Optional[str]]]] = None,
    country_order: Optional[List[str]] = None,
) -> MapSpec:
    rows = [
        [int(tok.strip()) for tok in line.split(",") if tok.strip()]
        for line in csv_text.strip().splitlines()
        if line.strip()
    ]
    tiles, _, silo_used = _decode_awbw_grid(rows, extra_prop_table=extra_prop_table, country_order=country_order)
    h, w = len(tiles), len(tiles[0])
    resolved_stage = _infer_stage(tiles) if stage is None else stage
    return MapSpec(
        name=name,
        stage=resolved_stage,
        height=h,
        width=w,
        tiles=tiles,
        units=[],
        initial_funds=initial_funds,
        silo_used=silo_used,
    )


def load_awbw_json(
    data: dict,
    extra_prop_table: Optional[Dict[int, Tuple[str, Optional[str]]]] = None,
) -> MapSpec:
    """Loads an AWBW map dict (terrain + optional pre-deployed units + empty silos) saved by fetch_awbw_maps.py."""
    name = str(data.get("name") or f"awbw_{data.get('maps_id', 'custom')}")
    initial_funds = int(data.get("initial_funds", 0))
    capture_limit = int(data.get("capture_limit", 0))
    country_order = data.get("country_order") if isinstance(data.get("country_order"), list) else None

    raw_terrain = data.get("terrain")
    if isinstance(raw_terrain, str):
        rows = [
            [int(tok.strip()) for tok in line.split(",") if tok.strip()]
            for line in raw_terrain.strip().splitlines()
            if line.strip()
        ]
    elif isinstance(raw_terrain, list):
        rows = [[int(v) for v in row] for row in raw_terrain]
    else:
        raise ValueError(f"Map {name}: missing 'terrain' field")

    tiles, faction_map, silo_used = _decode_awbw_grid(
        rows, extra_prop_table=extra_prop_table, country_order=country_order
    )
    h, w = len(tiles), len(tiles[0])

    parsed_units: List[Tuple[int, int, int, int, int]] = []
    for u in data.get("units", []):
        if isinstance(u, dict):
            y = int(u["y"])
            x = int(u["x"])
            if not (0 <= y < h and 0 <= x < w):
                raise ValueError(f"Map {name}: unit out of bounds ({y}, {x}) for {h}x{w}")
            if "country" in u and u["country"] is not None:
                c = str(u["country"]).lower()
                if c not in faction_map:
                    raise ValueError(f"Map {name}: unit country {c!r} not in map factions {list(faction_map)}")
                owner = faction_map[c]
            else:
                owner = int(u["owner"])
            uid = _normalize_unit_name(str(u["unit"])) if isinstance(u["unit"], str) else int(u["unit"])
            hp_raw = int(u.get("hp", 100))
            hp = hp_raw * 10 if 1 <= hp_raw <= 10 else hp_raw
            parsed_units.append((y, x, owner, uid, hp))
        elif isinstance(u, (list, tuple)) and len(u) == 5:
            y, x, owner, uval, hp_raw = u
            uid = _normalize_unit_name(uval) if isinstance(uval, str) else int(uval)
            hp = int(hp_raw) * 10 if 1 <= int(hp_raw) <= 10 else int(hp_raw)
            parsed_units.append((int(y), int(x), int(owner), uid, hp))

    stage = int(data["stage"]) if data.get("stage") is not None else _infer_stage(tiles)
    return MapSpec(
        name=name,
        stage=stage,
        height=h,
        width=w,
        tiles=tiles,
        units=parsed_units,
        initial_funds=initial_funds,
        silo_used=silo_used,
        capture_limit=capture_limit,
    )


# ---------------------------------------------------------------------------
# External AWBW map directory loader (maps/live_league/ and maps/live_league_eval/)
# ---------------------------------------------------------------------------

def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_live_league_dir() -> Path:
    env_dir = os.environ.get("AW_EXTRA_MAPS_DIR")
    if env_dir:
        return Path(env_dir)
    return _default_repo_root() / "maps" / "live_league"


def _default_eval_maps_dir() -> Path:
    env_dir = os.environ.get("AW_EVAL_MAPS_DIR")
    if env_dir:
        return Path(env_dir)
    return _default_repo_root() / "maps" / "live_league_eval"


def _load_terrain_table_override(folder: Path) -> Optional[Dict[int, Tuple[str, Optional[str]]]]:
    for candidate in (folder / "terrain_table.json", folder.parent / "terrain_table.json"):
        if candidate.exists():
            raw = json.loads(candidate.read_text(encoding="utf-8"))
            out: Dict[int, Tuple[str, Optional[str]]] = {}
            for k, v in raw.items():
                if isinstance(v, list) and len(v) == 2 and v[0] in TERRAIN:
                    out[int(k)] = (str(v[0]), None if v[1] is None else str(v[1]).lower())
            return out
    return None


def load_maps_from_dir(folder: str | Path) -> Dict[str, MapSpec]:
    """Loads all valid AWBW JSON bundles / JSON files / CSV files from a directory."""
    path = Path(folder)
    if not path.exists():
        return {}

    extra_table = _load_terrain_table_override(path)
    loaded: Dict[str, MapSpec] = {}

    for fpath in sorted(path.glob("*.json")):
        if fpath.name == "terrain_table.json":
            continue
        try:
            payload = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        entries: Iterable[dict]
        if isinstance(payload, dict) and isinstance(payload.get("maps"), list):
            entries = payload["maps"]
        elif isinstance(payload, list):
            entries = payload
        elif isinstance(payload, dict):
            entries = [payload]
        else:
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            try:
                spec = load_awbw_json(entry, extra_prop_table=extra_table)
                loaded[spec.name] = spec
            except Exception:
                continue

    for fpath in sorted(path.glob("*.csv")):
        try:
            spec = load_awbw_csv(
                fpath.read_text(encoding="utf-8"),
                name=fpath.stem,
                extra_prop_table=extra_table,
            )
            loaded[spec.name] = spec
        except Exception:
            continue

    return loaded


_EXTERNAL_MAPS_CACHE: Optional[Dict[str, MapSpec]] = None
_EVAL_MAPS_CACHE: Optional[Dict[str, MapSpec]] = None


def get_external_maps(force_reload: bool = False) -> Dict[str, MapSpec]:
    global _EXTERNAL_MAPS_CACHE
    if _EXTERNAL_MAPS_CACHE is None or force_reload:
        _EXTERNAL_MAPS_CACHE = load_maps_from_dir(_default_live_league_dir())
    return _EXTERNAL_MAPS_CACHE


def get_eval_maps(force_reload: bool = False) -> List[MapSpec]:
    """Returns held-out AWBW evaluation maps (maps/live_league_eval/), if present."""
    global _EVAL_MAPS_CACHE
    if _EVAL_MAPS_CACHE is None or force_reload:
        _EVAL_MAPS_CACHE = load_maps_from_dir(_default_eval_maps_dir())
    return list(_EVAL_MAPS_CACHE.values())


def get_map(name: str) -> MapSpec:
    if name in BUILTIN_MAPS:
        return BUILTIN_MAPS[name]
    ext = get_external_maps()
    if name in ext:
        return ext[name]
    ev = {m.name: m for m in get_eval_maps()}
    if name in ev:
        return ev[name]
    raise KeyError(f"Unknown map: {name!r}")


def get_curriculum_maps(
    max_stage: int = 3,
    include_rot180: bool = True,
    include_external: bool = True,
) -> List[MapSpec]:
    pool: Dict[str, MapSpec] = dict(BUILTIN_MAPS)
    if include_external:
        pool.update(get_external_maps())
    specs = [m for m in pool.values() if m.stage <= max_stage]
    if include_rot180:
        specs = specs + [rotate_map_180(m, swap_owners=False) for m in specs]
    return specs
