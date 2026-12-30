#pragma once

#include "state.hpp"
#include <algorithm>
#include <array>
#include <cstdint>

namespace aw {

inline bool can_join_units(const Unit& mover, const Unit& target) {
    if (mover.empty() || target.empty()) return false;
    if (mover.owner != target.owner) return false;
    if (mover.type != target.type) return false;
    if (mover.cargo_count > 0 || target.cargo_count > 0) return false;
    // Allows join-capping into an already-acted damaged unit as long as visual HP < 10
    return visual_hp(target.hp) < 10;
}

inline bool can_load_into(const Unit& mover, const Unit& target) {
    if (mover.empty() || target.empty()) return false;
    if (mover.owner != target.owner) return false;
    if (mover.cargo_count > 0) return false; // Prevent nested transports (e.g. loaded APC into Lander)
    const auto& ts = UNIT_SPECS[static_cast<size_t>(target.type)];
    if ((ts.flags & UF::TRANSPORT) == 0) return false;
    if (target.cargo_count >= ts.transport_cap) return false;
    return can_load_cargo(target.type, mover.type);
}

// Computes exact reachable STOP tiles (out_stop[idx] == 1) and cost-to-reach (out_cost[idx])
// for the unit standing at src_idx. Works dynamically for any map <= MAX_MAP_H x MAX_MAP_W.
inline void compute_reachable_tiles(
    const GameState& st,
    int src_idx,
    std::array<uint8_t, MAX_TILES>& out_stop,
    std::array<uint8_t, MAX_TILES>& out_cost
) {
    out_stop.fill(0);
    out_cost.fill(IMPASSABLE);

    const Unit& u = st.units[src_idx];
    if (u.empty()) return;

    const auto& ps = st.players[u.owner];
    const auto& us = UNIT_SPECS[static_cast<size_t>(u.type)];
    const int max_mv = std::min(effective_move(u.type, ps.co, ps.power), static_cast<int>(u.fuel));

    // Overflow-proof circular queue with in_queue guard (bounded by MAX_TILES)
    std::array<uint16_t, MAX_TILES> queue{};
    std::array<uint8_t, MAX_TILES> in_queue{};
    int q_head = 0, q_tail = 0;

    out_cost[src_idx] = 0;
    queue[q_tail] = static_cast<uint16_t>(src_idx);
    q_tail = (q_tail + 1) % MAX_TILES;
    in_queue[src_idx] = 1;

    while (q_head != q_tail) {
        const int cur = queue[q_head];
        q_head = (q_head + 1) % MAX_TILES;
        in_queue[cur] = 0;

        const int cy = tile_y(cur);
        const int cx = tile_x(cur);
        const int cur_cost = out_cost[cur];

        for (int d = 0; d < 4; ++d) {
            const int ny = cy + DIR_DY[d];
            const int nx = cx + DIR_DX[d];
            if (!st.in_bounds(ny, nx)) continue;

            const int nxt = tile_idx(ny, nx);
            const Unit& occ = st.units[nxt];
            // Visible enemy units block movement/traversal
            if (!occ.empty() && occ.owner != u.owner) continue;

            const uint8_t step_cost = effective_terrain_cost(
                st.terrain[nxt], us.move_type, st.weather, ps.co, ps.power
            );
            if (step_cost == IMPASSABLE) continue;

            const int next_cost = cur_cost + step_cost;
            if (next_cost <= max_mv && next_cost < out_cost[nxt]) {
                out_cost[nxt] = static_cast<uint8_t>(next_cost);
                if (!in_queue[nxt]) {
                    queue[q_tail] = static_cast<uint16_t>(nxt);
                    q_tail = (q_tail + 1) % MAX_TILES;
                    in_queue[nxt] = 1;
                }
            }
        }
    }

    // Filter valid stopping tiles: empty, self (incl. locked HQ Black Boats), or valid LOAD / JOIN
    for (int y = 0; y < st.height; ++y) {
        for (int x = 0; x < st.width; ++x) {
            const int idx = tile_idx(y, x);
            if (out_cost[idx] == IMPASSABLE) continue;
            if (idx == src_idx) {
                out_stop[idx] = 1;
                continue;
            }
            const Unit& occ = st.units[idx];
            if (occ.empty()) {
                out_stop[idx] = 1;
            } else if (can_load_into(u, occ) || can_join_units(u, occ)) {
                out_stop[idx] = 1;
            }
        }
    }
}

inline int manhattan(int idx_a, int idx_b) {
    const int dy = tile_y(idx_a) - tile_y(idx_b);
    const int dx = tile_x(idx_a) - tile_x(idx_b);
    return (dy < 0 ? -dy : dy) + (dx < 0 ? -dx : dx);
}

} // namespace aw
