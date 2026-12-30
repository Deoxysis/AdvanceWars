from __future__ import annotations

import numpy as np
import aw_sim

from .maps import TERRAIN, UNIT

_MAX_TILES = aw_sim.MAX_MAP_H * aw_sim.MAX_MAP_W
_OFF_COP          = getattr(aw_sim, "OFF_COP",          aw_sim.ACT_COP          - _MAX_TILES)
_OFF_SCOP         = getattr(aw_sim, "OFF_SCOP",         aw_sim.ACT_SCOP         - _MAX_TILES)
_OFF_END_TURN     = getattr(aw_sim, "OFF_END_TURN",     aw_sim.ACT_END_TURN     - _MAX_TILES)
_OFF_UNLOAD0_BASE = getattr(aw_sim, "OFF_UNLOAD0_BASE", aw_sim.ORD_UNLOAD0_BASE - _MAX_TILES)
_OFF_WAIT         = getattr(aw_sim, "OFF_WAIT",         aw_sim.ORD_WAIT         - _MAX_TILES)
_OFF_CAPTURE      = getattr(aw_sim, "OFF_CAPTURE",      aw_sim.ORD_CAPTURE      - _MAX_TILES)
_OFF_SUPPLY       = getattr(aw_sim, "OFF_SUPPLY",       aw_sim.ORD_SUPPLY       - _MAX_TILES)
_OFF_LAUNCH_SILO  = getattr(aw_sim, "OFF_LAUNCH_SILO",  aw_sim.ORD_LAUNCH_SILO  - _MAX_TILES)

_UNIT_VAL = np.array([
    1.0, 3.0, 4.0, 7.0, 16.0, 22.0, 28.0, 5.0, 6.0, 15.0, 8.0, 12.0,
    20.0, 22.0, 9.0, 5.0, 28.0, 18.0, 12.0, 20.0, 7.5, 30.0
], dtype=np.float32)

_DEF_STARS = np.array([
    1, 2, 4, 0, 0, 0, 0, 1, 0, 4, 3, 3, 3, 3, 3, 3, 3, 0
], dtype=np.float32)

_FOOT_TYPES = {UNIT["INFANTRY"], UNIT["MECH"]}
_INDIRECT_TYPES = {UNIT["ARTILLERY"], UNIT["ROCKET"], UNIT["MISSILE"], UNIT["BATTLESHIP"], UNIT["CARRIER"]}
_AIR_TYPES = {UNIT["FIGHTER"], UNIT["BOMBER"], UNIT["B_COPTER"], UNIT["T_COPTER"]}
_PROP_PRIORITY = {
    TERRAIN["HQ"]: 12.0,
    TERRAIN["LAB"]: 10.0,
    TERRAIN["BASE"]: 7.0,
    TERRAIN["AIRPORT"]: 6.5,
    TERRAIN["COMM_TOWER"]: 6.0,
    TERRAIN["PORT"]: 4.5,
    TERRAIN["CITY"]: 4.0,
}


class GreedyBot:
    """Fast deterministic heuristic bot operating purely on ego-centric observations.
    Size-agnostic: adapts automatically to any runtime (H, W) observation canvas.
    """

    def __init__(self, seed: int = 0, noise: float = 0.05):
        self.rng = np.random.default_rng(seed)
        self.noise = noise

    def act(
        self,
        obs: np.ndarray,       # (62, H, W)
        gfeat: np.ndarray,     # (58,)
        co_ids: np.ndarray,    # (2,)
        phase: int,
        mask: np.ndarray,      # (H*W + 17,)
    ) -> int:
        legal = np.flatnonzero(mask)
        if len(legal) == 1:
            return int(legal[0])

        if phase == 0:
            return self._phase_select_actor(obs, gfeat, mask, legal)
        if phase == 1:
            return self._phase_build_unit(obs, legal)
        if phase == 2:
            return self._phase_select_dest(obs, legal)
        if phase == 3:
            return self._phase_select_order(obs, mask, legal)
        return self._phase_silo_target(obs, legal)

    def act_batch(
        self,
        obs_b: np.ndarray,
        gfeat_b: np.ndarray,
        co_ids_b: np.ndarray,
        phases_b: np.ndarray,
        masks_b: np.ndarray,
        indices: np.ndarray | None = None,
    ) -> np.ndarray:
        idx_iter = range(len(phases_b)) if indices is None else indices
        out = np.zeros(len(phases_b), dtype=np.int32)
        for i in idx_iter:
            out[i] = self.act(obs_b[i], gfeat_b[i], co_ids_b[i], int(phases_b[i]), masks_b[i])
        return out

    def _unit_type_at(self, obs: np.ndarray, y: int, x: int) -> int:
        col = obs[24:46, y, x]
        return int(np.argmax(col)) if col.max() > 0.5 else -1

    def _terrain_at(self, obs: np.ndarray, y: int, x: int) -> int:
        return int(np.argmax(obs[1:19, y, x]))

    def _phase_select_actor(self, obs: np.ndarray, gfeat: np.ndarray, mask: np.ndarray, legal: np.ndarray) -> int:
        h, w = obs.shape[1], obs.shape[2]
        num_tiles = h * w
        act_cop = num_tiles + _OFF_COP
        act_scop = num_tiles + _OFF_SCOP
        act_end_turn = num_tiles + _OFF_END_TURN

        if mask[act_scop]:
            return int(act_scop)
        if mask[act_cop] and gfeat[1] < 0.75:
            return int(act_cop)

        tile_acts = legal[legal < num_tiles]
        if len(tile_acts) == 0:
            return int(act_end_turn)

        enemy_ys, enemy_xs = np.where(obs[47] > 0.5)
        has_enemies = len(enemy_ys) > 0

        best_act = int(tile_acts[0])
        best_score = -1e9
        for a in tile_acts:
            y, x = divmod(int(a), w)
            is_unit = obs[46, y, x] > 0.5
            if is_unit:
                ut = self._unit_type_at(obs, y, x)
                score = 5.0
                if ut in _FOOT_TYPES and (obs[19, y, x] > 0.5 or obs[21, y, x] > 0.5):
                    score += 12.0 + 10.0 * float(obs[22, y, x])
                elif ut not in _FOOT_TYPES:
                    score += 4.0 + 0.1 * float(_UNIT_VAL[ut])
                    if has_enemies:
                        dmin = int(np.min(np.abs(enemy_ys - y) + np.abs(enemy_xs - x)))
                        score += max(0.0, 6.0 - 0.5 * dmin)
            else:
                score = 1.0
            score += float(self.rng.uniform(0.0, self.noise))
            if score > best_score:
                best_score = score
                best_act = int(a)
        return best_act

    def _phase_build_unit(self, obs: np.ndarray, legal: np.ndarray) -> int:
        my_mask = obs[46] > 0.5
        opp_mask = obs[47] > 0.5
        my_counts = np.array([(obs[24 + u] * my_mask).sum() for u in range(aw_sim.NUM_UNITS)])
        opp_counts = np.array([(obs[24 + u] * opp_mask).sum() for u in range(aw_sim.NUM_UNITS)])

        total_my = float(my_counts.sum())
        my_foot = float(my_counts[UNIT["INFANTRY"]] + my_counts[UNIT["MECH"]])
        my_bases = float(((obs[1 + TERRAIN["BASE"]] > 0.5) & (obs[20] > 0.5)).sum())
        opp_air = float(sum(opp_counts[u] for u in _AIR_TYPES))
        opp_armor = float(
            opp_counts[UNIT["TANK"]] + opp_counts[UNIT["MD_TANK"]]
            + opp_counts[UNIT["NEOTANK"]] + opp_counts[UNIT["MEGA_TANK"]]
        )

        want_inf = my_foot < max(3.0, my_bases * 1.8) or (total_my >= 4 and my_foot / max(1.0, total_my) < 0.35)
        legal_set = set(int(u) for u in legal)

        if want_inf and UNIT["INFANTRY"] in legal_set:
            return UNIT["INFANTRY"]

        weights = {
            UNIT["MD_TANK"]: 9.5 if opp_armor >= 2 else 7.5,
            UNIT["NEOTANK"]: 9.2,
            UNIT["TANK"]: 9.0,
            UNIT["B_COPTER"]: 8.8,
            UNIT["ANTI_AIR"]: 9.3 if (opp_air >= 1 and my_counts[UNIT["ANTI_AIR"]] < 2) else 5.5,
            UNIT["ARTILLERY"]: 7.8 if my_counts[UNIT["ARTILLERY"]] < 2 else 5.0,
            UNIT["BOMBER"]: 8.4 if opp_armor >= 2 else 6.0,
            UNIT["FIGHTER"]: 8.5 if opp_air >= 2 else 4.0,
            UNIT["MECH"]: 5.2,
            UNIT["RECON"]: 4.5 if total_my < 6 else 2.5,
            UNIT["ROCKET"]: 6.5,
            UNIT["INFANTRY"]: 4.0,
            UNIT["BATTLESHIP"]: 7.0,
            UNIT["CRUISER"]: 6.0,
            UNIT["SUB"]: 5.8,
            UNIT["LANDER"]: 3.0,
            UNIT["APC"]: 2.0,
        }
        best_u = int(legal[0])
        best_s = -1e9
        for u in legal:
            s = weights.get(int(u), 1.0) + float(self.rng.uniform(0.0, 0.8))
            if s > best_s:
                best_s = s
                best_u = int(u)
        return best_u

    def _phase_select_dest(self, obs: np.ndarray, legal: np.ndarray) -> int:
        _, w = obs.shape[1], obs.shape[2]
        sel_ys, sel_xs = np.where(obs[54] > 0.5)
        sy, sx = int(sel_ys[0]), int(sel_xs[0])
        src_idx = sy * w + sx
        ut = self._unit_type_at(obs, sy, sx)
        my_hp = float(obs[48, sy, sx])

        enemy_ys, enemy_xs = np.where(obs[47] > 0.5)
        unowned_mask = (obs[19] > 0.5) | (obs[21] > 0.5)
        prop_ys, prop_xs = np.where(unowned_mask)

        ehq_mask = (obs[21] > 0.5) & ((obs[1 + TERRAIN["HQ"]] > 0.5) | (obs[1 + TERRAIN["LAB"]] > 0.5))
        ehq_ys, ehq_xs = np.where(ehq_mask)

        my_prod_mask = (obs[20] > 0.5) & (
            (obs[1 + TERRAIN["BASE"]] > 0.5)
            | (obs[1 + TERRAIN["AIRPORT"]] > 0.5)
            | (obs[1 + TERRAIN["PORT"]] > 0.5)
        )

        is_foot = ut in _FOOT_TYPES
        is_ind = ut in _INDIRECT_TYPES

        best_dst = int(legal[0])
        best_score = -1e9

        for d in legal:
            y, x = divmod(int(d), w)
            score = 0.0

            if d != src_idx and obs[46, y, x] > 0.5:
                # Encourage join-capping when target unit is actively capturing and hurt!
                if is_foot and obs[22, y, x] > 0.0 and obs[48, y, x] < 0.75:
                    score += 10.0
                else:
                    score -= 15.0 if my_hp > 0.45 else -2.0
                score += float(self.rng.uniform(0.0, self.noise))
                if score > best_score:
                    best_score, best_dst = score, int(d)
                continue

            terr = self._terrain_at(obs, y, x)
            if ut not in _AIR_TYPES:
                score += 0.35 * float(_DEF_STARS[terr])

            if my_prod_mask[y, x] and my_hp > 0.6:
                score -= 4.5

            if is_foot:
                if unowned_mask[y, x]:
                    score += 18.0 + _PROP_PRIORITY.get(terr, 4.0)
                    if d == src_idx and obs[22, y, x] > 0.0:
                        score += 12.0
                elif len(prop_ys) > 0:
                    dists = np.abs(prop_ys - y) + np.abs(prop_xs - x)
                    score -= 1.6 * float(np.min(dists))
                elif len(ehq_ys) > 0:
                    dists = np.abs(ehq_ys - y) + np.abs(ehq_xs - x)
                    score -= 1.2 * float(np.min(dists))
            else:
                if len(enemy_ys) > 0:
                    dists = np.abs(enemy_ys - y) + np.abs(enemy_xs - x)
                    dmin = int(np.min(dists))
                    if is_ind:
                        if d == src_idx and 2 <= dmin <= 5:
                            score += 16.0
                        else:
                            score -= 1.2 * abs(dmin - 3)
                    else:
                        if dmin == 1:
                            adj_idx = np.where(dists == 1)[0]
                            best_t = 0.0
                            for k in adj_idx:
                                ey, ex = int(enemy_ys[k]), int(enemy_xs[k])
                                eut = self._unit_type_at(obs, ey, ex)
                                ehp = float(obs[48, ey, ex])
                                ratio = (_UNIT_VAL[eut] + 2.0) / (_UNIT_VAL[ut] + 2.0)
                                val = 5.0 * my_hp * (1.2 - 0.4 * ehp) * min(2.0, ratio)
                                if obs[22, ey, ex] > 0.0:
                                    val += 6.0
                                best_t = max(best_t, val)
                            score += 4.0 + best_t
                        else:
                            score -= 1.1 * dmin
                if len(ehq_ys) > 0:
                    hd = float(np.min(np.abs(ehq_ys - y) + np.abs(ehq_xs - x)))
                    score -= 0.35 * hd

            score += float(self.rng.uniform(0.0, self.noise))
            if score > best_score:
                best_score = score
                best_dst = int(d)

        return best_dst

    def _phase_select_order(self, obs: np.ndarray, mask: np.ndarray, legal: np.ndarray) -> int:
        h, w = obs.shape[1], obs.shape[2]
        num_tiles = h * w
        ord_unload0 = num_tiles + _OFF_UNLOAD0_BASE
        ord_wait = num_tiles + _OFF_WAIT
        ord_capture = num_tiles + _OFF_CAPTURE
        ord_supply = num_tiles + _OFF_SUPPLY
        ord_launch_silo = num_tiles + _OFF_LAUNCH_SILO

        if mask[ord_capture]:
            return int(ord_capture)

        if mask[ord_launch_silo] and (obs[47] > 0.5).any():
            return int(ord_launch_silo)

        atk_acts = legal[legal < num_tiles]
        if len(atk_acts) > 0:
            best_a = int(atk_acts[0])
            best_s = -1e9
            for a in atk_acts:
                ty, tx = divmod(int(a), w)
                eut = self._unit_type_at(obs, ty, tx)
                ehp = float(obs[48, ty, tx])
                s = float(_UNIT_VAL[eut]) * (1.4 - 0.5 * ehp)
                if obs[22, ty, tx] > 0.0:
                    s += 15.0
                if ehp <= 0.4:
                    s += 5.0
                s += float(self.rng.uniform(0.0, self.noise))
                if s > best_s:
                    best_s = s
                    best_a = int(a)
            return best_a

        for a in legal:
            ai = int(a)
            if ord_unload0 <= ai < ord_wait:
                return ai
        if mask[ord_supply]:
            return int(ord_supply)
        if mask[ord_wait]:
            return int(ord_wait)
        return int(legal[0])

    def _phase_silo_target(self, obs: np.ndarray, legal: np.ndarray) -> int:
        h, w = obs.shape[1], obs.shape[2]
        enemy_val = np.zeros((h, w), dtype=np.float32)
        my_val = np.zeros((h, w), dtype=np.float32)
        for u in range(aw_sim.NUM_UNITS):
            enemy_val += obs[24 + u] * obs[47] * _UNIT_VAL[u]
            my_val += obs[24 + u] * obs[46] * _UNIT_VAL[u]

        best_a = int(legal[0])
        best_s = -1e9
        for a in legal:
            cy, cx = divmod(int(a), w)
            s = 0.0
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    if abs(dy) + abs(dx) > 2:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        s += float(enemy_val[ny, nx]) - 1.2 * float(my_val[ny, nx])
            if s > best_s:
                best_s = s
                best_a = int(a)
        return best_a
