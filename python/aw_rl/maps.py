from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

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


@dataclass
class MapSpec:
    name: str
    stage: int  # 1 = micro bootcamp, 2 = standard ground/air, 3 = full pool (silo/naval/lab)
    height: int
    width: int
    tiles: List[List[Tuple[int, int]]]  # [y][x] = (terrain_id, owner)
    units: List[Tuple[int, int, int, int, int]] = field(default_factory=list)  # (y, x, owner, unit_id, hp)
    initial_funds: int = 1000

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
        for y, x, o, u, hp in self.units:
            md.add_unit(y, x, o, u, hp)
        return md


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
    suffix = "_rot180_swapped" if swap_owners else "_rot180"
    return MapSpec(
        name=spec.name + suffix,
        stage=spec.stage,
        height=h,
        width=w,
        tiles=new_tiles,
        units=new_units,
        initial_funds=spec.initial_funds,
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
            # Roads
            *[(1, x, "==") for x in range(3, 8)],
            *[(y, 2, "==") for y in range(2, 6)],
            *[(5, x, "==") for x in range(2, 7)],
            # Neutral economy & contestable front
            (0, 5, "C."), (2, 4, "C."), (3, 1, "C."), (4, 3, "C."), (4, 5, "C."),
            (2, 7, "C."), (5, 0, "C."), (3, 6, "T."),
            # Cover & chokepoints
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
            # River dividing map along row 6 / row 7 with bridges
            (6, 0, "~~"), (6, 1, "~~"), (6, 2, "BR"), (6, 3, "~~"), (6, 4, "~~"),
            (6, 5, "~~"), (6, 6, "BR"), (6, 7, "~~"), (6, 8, "~~"), (6, 9, "~~"),
            (6, 10, "~~"), (6, 11, "BR"), (6, 12, "~~"), (6, 13, "~~"),
            # Roads to bridges
            *[(y, 2, "==") for y in range(3, 6)],
            *[(1, x, "==") for x in range(3, 12)],
            *[(y, 6, "==") for y in range(2, 6)],
            *[(y, 11, "==") for y in range(2, 6)],
            # Silos + neutral cities + cover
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
            # East sea corridor (columns 10..14 on top half -> mirrors to cols 0..4 on bottom half)
            *[(y, x, "SS") for y in range(0, 7) for x in range(10, 15)],
            (1, 10, "P0"), (3, 10, "SH"), (5, 10, "SH"),
            (2, 12, "RF"), (4, 13, "RF"), (6, 11, "RF"),
            # Central island & neutral cities
            (7, 7, "T."), (6, 7, "C."), (5, 6, "C."), (4, 4, "C."), (2, 5, "C."),
            (0, 6, "C."), (3, 2, "C."), (5, 1, "C."), (3, 8, "C."),
            # Roads & cover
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
            (0, 0, "L0"), (2, 2, "L0"),  # Two pre-owned Labs, zero HQs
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
            # Road grid
            *[(1, x, "==") for x in range(3, 13)],
            *[(y, 3, "==") for y in range(2, 8)],
            *[(y, 8, "==") for y in range(2, 8)],
            *[(7, x, "==") for x in range(3, 12)],
            # Neutral cities & Comm Towers
            (0, 6, "C."), (0, 10, "C."), (2, 5, "C."), (2, 10, "C."),
            (3, 1, "C."), (4, 5, "C."), (4, 9, "C."), (4, 13, "C."),
            (6, 1, "C."), (6, 4, "C."), (6, 7, "C."), (6, 11, "C."),
            (5, 7, "T."), (3, 12, "T."),
            # Cover & mountain anchors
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


def get_map(name: str) -> MapSpec:
    return BUILTIN_MAPS[name]


def get_curriculum_maps(max_stage: int = 3, include_rot180: bool = True) -> List[MapSpec]:
    specs = [m for m in BUILTIN_MAPS.values() if m.stage <= max_stage]
    if include_rot180:
        specs = specs + [rotate_map_180(m, swap_owners=False) for m in specs]
    return specs


# Standard AWBW CSV tile ID mapper (maps first two armies found to Player 0 and Player 1)
def load_awbw_csv(csv_text: str, name: str = "awbw_custom", stage: int = 3, initial_funds: int = 1000) -> MapSpec:
    rows = [[int(tok.strip()) for tok in line.split(",") if tok.strip()]
            for line in csv_text.strip().splitlines() if line.strip()]
    h = len(rows)
    w = len(rows[0])
    if h > aw_sim.MAX_MAP_H or w > aw_sim.MAX_MAP_W:
        raise ValueError(f"AWBW map {h}x{w} exceeds MAX_MAP ({aw_sim.MAX_MAP_H}x{aw_sim.MAX_MAP_W})")

    faction_map: Dict[int, int] = {}

    def map_faction(f_id: int) -> int:
        if f_id not in faction_map:
            if len(faction_map) >= 2:
                raise ValueError("Only 1v1 (2-player) AWBW maps are supported")
            faction_map[f_id] = len(faction_map)
        return faction_map[f_id]

    def decode_tid(tid: int) -> Tuple[int, int]:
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
        if 101 <= tid <= 110 or 113 <= tid <= 116:
            return TERRAIN["PIPE"], OWNER_NEUTRAL
        if tid in (111, 112):
            return TERRAIN["SILO"], OWNER_NEUTRAL
        # Standard owned property blocks: OS(38..42), BM(43..47), GE(48..52), YC(53..57), BH(91..95)
        prop_types = [TERRAIN["CITY"], TERRAIN["BASE"], TERRAIN["AIRPORT"], TERRAIN["PORT"], TERRAIN["HQ"]]
        for f_idx, start in enumerate((38, 43, 48, 53, 91)):
            if start <= tid <= start + 4:
                return prop_types[tid - start], map_faction(f_idx)
        # Comm Towers: 133=Neutral, 134=OS, 135=BM, 136=GE, 137=YC, 129=BH
        if tid == 133:
            return TERRAIN["COMM_TOWER"], OWNER_NEUTRAL
        comm_map = {134: 0, 135: 1, 136: 2, 137: 3, 129: 4}
        if tid in comm_map:
            return TERRAIN["COMM_TOWER"], map_faction(comm_map[tid])
        # Labs: 145=Neutral, 146=OS, 140=BM, 142=GE, 148=YC, 139=BH
        if tid == 145:
            return TERRAIN["LAB"], OWNER_NEUTRAL
        lab_map = {146: 0, 140: 1, 142: 2, 148: 3, 139: 4}
        if tid in lab_map:
            return TERRAIN["LAB"], map_faction(lab_map[tid])
        return TERRAIN["PLAIN"], OWNER_NEUTRAL

    tiles = [[decode_tid(tid) for tid in r] for r in rows]
    return MapSpec(name=name, stage=stage, height=h, width=w, tiles=tiles, units=[], initial_funds=initial_funds)