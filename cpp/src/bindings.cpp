#include "aw/env.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace aw;

PYBIND11_MODULE(aw_sim, m) {
    m.doc() = "Headless C++20 Advance Wars RL Simulator (22 units, 28 COs, dynamic canvas & match rules)";

    m.attr("NUM_UNITS")       = NUM_UNITS;
    m.attr("NUM_COS")         = NUM_COS;
    m.attr("NUM_TERRAINS")    = NUM_TERRAINS;
    m.attr("MAX_MAP_H")       = MAX_MAP_H;
    m.attr("MAX_MAP_W")       = MAX_MAP_W;
    m.attr("MAX_TILES")       = MAX_TILES;
    m.attr("ACTION_DIM")      = ACTION_DIM;
    m.attr("NON_SPATIAL_DIM") = NON_SPATIAL_DIM;
    m.attr("OBS_CHANNELS")    = OBS_CHANNELS;
    m.attr("RULES_FEAT_DIM")  = RULES_FEAT_DIM;
    m.attr("GLOBAL_FEAT_DIM") = GLOBAL_FEAT_DIM;
    m.attr("OWNER_NEUTRAL")   = OWNER_NEUTRAL;

    m.attr("WEATHER_CLEAR")   = static_cast<int>(Weather::CLEAR);
    m.attr("WEATHER_RAIN")    = static_cast<int>(Weather::RAIN);
    m.attr("WEATHER_SNOW")    = static_cast<int>(Weather::SNOW);

    // Max-canvas action constants (backward compatibility)
    m.attr("ACT_COP")          = ACT_COP;
    m.attr("ACT_SCOP")         = ACT_SCOP;
    m.attr("ACT_END_TURN")     = ACT_END_TURN;
    m.attr("ORD_UNLOAD0_BASE") = ORD_UNLOAD0_BASE;
    m.attr("ORD_UNLOAD1_BASE") = ORD_UNLOAD1_BASE;
    m.attr("ORD_REPAIR_BASE")  = ORD_REPAIR_BASE;
    m.attr("ORD_WAIT")         = ORD_WAIT;
    m.attr("ORD_CAPTURE")      = ORD_CAPTURE;
    m.attr("ORD_SUPPLY")       = ORD_SUPPLY;
    m.attr("ORD_DIVE_TOGGLE")  = ORD_DIVE_TOGGLE;
    m.attr("ORD_LAUNCH_SILO")  = ORD_LAUNCH_SILO;

    // Canvas-relative non-spatial offsets (action = obs_h * obs_w + OFF_*)
    m.attr("OFF_COP")          = OFF_COP;
    m.attr("OFF_SCOP")         = OFF_SCOP;
    m.attr("OFF_END_TURN")     = OFF_END_TURN;
    m.attr("OFF_UNLOAD0_BASE") = OFF_UNLOAD0_BASE;
    m.attr("OFF_UNLOAD1_BASE") = OFF_UNLOAD1_BASE;
    m.attr("OFF_REPAIR_BASE")  = OFF_REPAIR_BASE;
    m.attr("OFF_WAIT")         = OFF_WAIT;
    m.attr("OFF_CAPTURE")      = OFF_CAPTURE;
    m.attr("OFF_SUPPLY")       = OFF_SUPPLY;
    m.attr("OFF_DIVE_TOGGLE")  = OFF_DIVE_TOGGLE;
    m.attr("OFF_LAUNCH_SILO")  = OFF_LAUNCH_SILO;

    py::class_<EnvConfig>(m, "EnvConfig")
        .def(py::init<>())
        .def_readwrite("days_limit",     &EnvConfig::days_limit)
        .def_readwrite("capture_limit",  &EnvConfig::capture_limit)
        .def_readwrite("income_base",    &EnvConfig::income_base)
        .def_readwrite("starting_funds", &EnvConfig::starting_funds)
        .def_readwrite("units_limit",    &EnvConfig::units_limit)
        .def_readwrite("powers_enabled", &EnvConfig::powers_enabled)
        .def_property(
            "base_weather",
            [](const EnvConfig& c) { return static_cast<int>(c.base_weather); },
            [](EnvConfig& c, int w) { c.base_weather = static_cast<Weather>(w); }
        )
        .def_readwrite("w_income",       &EnvConfig::w_income)
        .def_readwrite("w_army",         &EnvConfig::w_army)
        .def_readwrite("w_cap",          &EnvConfig::w_cap)
        .def_readwrite("draw_reward",    &EnvConfig::draw_reward);

    py::class_<MapData>(m, "MapData")
        .def(py::init<>())
        .def_readwrite("name",          &MapData::name)
        .def_readwrite("height",        &MapData::height)
        .def_readwrite("width",         &MapData::width)
        .def_readwrite("initial_funds", &MapData::initial_funds)
        .def("set_tile", [](MapData& md, int y, int x, int t, int own) {
            md.set_tile(y, x, static_cast<TerrainType>(t), static_cast<uint8_t>(own));
        }, py::arg("y"), py::arg("x"), py::arg("terrain"), py::arg("owner") = static_cast<int>(OWNER_NEUTRAL))
        .def("set_silo_used", [](MapData& md, int y, int x, bool used) {
            md.set_silo_used(y, x, used);
        }, py::arg("y"), py::arg("x"), py::arg("used") = true)
        .def("add_unit", [](MapData& md, int y, int x, int own, int u, int hp) {
            md.add_unit(y, x, static_cast<uint8_t>(own), static_cast<UnitType>(u), static_cast<uint8_t>(hp));
        }, py::arg("y"), py::arg("x"), py::arg("owner"), py::arg("unit_type"), py::arg("hp") = 100);

    py::class_<StepResult>(m, "StepResult")
        .def_readonly("reward_p0",     &StepResult::reward_p0)
        .def_readonly("reward_acting", &StepResult::reward_acting)
        .def_readonly("done",          &StepResult::done)
        .def_readonly("acting_player", &StepResult::acting_player)
        .def_property_readonly("reason", [](const StepResult& r) { return static_cast<int>(r.reason); });

    py::class_<AdvanceWarsEnv>(m, "AdvanceWarsEnv")
        .def(py::init<>())
        .def("set_obs_shape", &AdvanceWarsEnv::set_obs_shape, py::arg("obs_h"), py::arg("obs_w"))
        .def("reset", [](AdvanceWarsEnv& e, const MapData& map, int co0, int co1, const EnvConfig& cfg, bool fit_obs) {
            e.reset(map, static_cast<COId>(co0), static_cast<COId>(co1), cfg, fit_obs);
        }, py::arg("map"), py::arg("co0"), py::arg("co1"), py::arg("cfg") = EnvConfig{}, py::arg("fit_obs") = false)
        .def("step", &AdvanceWarsEnv::step)
        .def("resign", &AdvanceWarsEnv::resign)
        .def("set_draw", &AdvanceWarsEnv::set_draw, py::arg("player"), py::arg("offer") = true)
        .def("clone", &AdvanceWarsEnv::clone)
        .def_property_readonly("obs_h",          [](const AdvanceWarsEnv& e) { return e.obs_h; })
        .def_property_readonly("obs_w",          [](const AdvanceWarsEnv& e) { return e.obs_w; })
        .def_property_readonly("obs_tiles",      [](const AdvanceWarsEnv& e) { return e.obs_tiles(); })
        .def_property_readonly("action_dim",     [](const AdvanceWarsEnv& e) { return e.obs_action_dim(); })
        .def_property_readonly("map_height",     [](const AdvanceWarsEnv& e) { return e.st.height; })
        .def_property_readonly("map_width",      [](const AdvanceWarsEnv& e) { return e.st.width; })
        .def_property_readonly("current_player", [](const AdvanceWarsEnv& e) { return static_cast<int>(e.st.current_player); })
        .def_property_readonly("day",            [](const AdvanceWarsEnv& e) { return e.st.day; })
        .def_property_readonly("phase",          [](const AdvanceWarsEnv& e) { return static_cast<int>(e.st.phase); })
        .def_property_readonly("game_over",      [](const AdvanceWarsEnv& e) { return e.st.game_over; })
        .def_property_readonly("winner",         [](const AdvanceWarsEnv& e) { return static_cast<int>(e.st.winner); })
        .def_property_readonly("reason",         [](const AdvanceWarsEnv& e) { return static_cast<int>(e.st.victory_reason); })
        .def("funds", [](const AdvanceWarsEnv& e, int p) { return e.st.players[p].funds; })
        .def("observe", [](const AdvanceWarsEnv& e) {
            auto obs    = py::array_t<float>({OBS_CHANNELS, e.obs_h, e.obs_w});
            auto gfeat  = py::array_t<float>({GLOBAL_FEAT_DIM});
            auto co_ids = py::array_t<int32_t>({2});
            int32_t phase = 0;
            auto mask   = py::array_t<uint8_t>({e.obs_action_dim()});
            e.write_observation(
                obs.mutable_data(), gfeat.mutable_data(), co_ids.mutable_data(), &phase, mask.mutable_data()
            );
            return py::make_tuple(obs, gfeat, co_ids, phase, mask);
        })
        .def("unit_at", [](const AdvanceWarsEnv& e, int y, int x) -> py::dict {
            const Unit& u = e.st.units[tile_idx(y, x)];
            py::dict d;
            d["type"]   = u.empty() ? -1 : static_cast<int>(u.type);
            d["owner"]  = static_cast<int>(u.owner);
            d["hp"]     = static_cast<int>(u.hp);
            d["ammo"]   = static_cast<int>(u.ammo);
            d["fuel"]   = static_cast<int>(u.fuel);
            d["acted"]  = static_cast<bool>(u.already_acted);
            d["sub"]    = static_cast<bool>(u.submerged);
            d["cargo"]  = static_cast<int>(u.cargo_count);
            return d;
        })
        .def("tile_at", [](const AdvanceWarsEnv& e, int y, int x) -> py::dict {
            const int i = tile_idx(y, x);
            py::dict d;
            d["terrain"]   = static_cast<int>(e.st.terrain[i]);
            d["owner"]     = static_cast<int>(e.st.tile_owner[i]);
            d["capture"]   = static_cast<int>(e.st.capture_progress[i]);
            d["silo_used"] = static_cast<bool>(e.st.silo_used[i]);
            return d;
        });

    py::class_<VecEnv>(m, "VecEnv")
        .def(py::init<int, int, int, int>(),
             py::arg("num_envs"),
             py::arg("num_threads") = 4,
             py::arg("obs_h") = MAX_MAP_H,
             py::arg("obs_w") = MAX_MAP_W)
        .def("set_obs_shape", &VecEnv::set_obs_shape, py::arg("obs_h"), py::arg("obs_w"))
        .def_property_readonly("obs_h",      [](const VecEnv& v) { return v.obs_h; })
        .def_property_readonly("obs_w",      [](const VecEnv& v) { return v.obs_w; })
        .def_property_readonly("obs_tiles",  [](const VecEnv& v) { return v.obs_tiles(); })
        .def_property_readonly("action_dim", [](const VecEnv& v) { return v.obs_action_dim(); })
        .def("reset_env", &VecEnv::reset_env,
             py::arg("idx"), py::arg("map"), py::arg("co0"), py::arg("co1"), py::arg("cfg") = EnvConfig{})
        .def("step_batch", [](VecEnv& v, py::array_t<int32_t, py::array::c_style | py::array::forcecast> actions) {
            const int n = v.num_envs;
            if (actions.size() != n) throw std::runtime_error("actions length must match num_envs");
            auto r_p0  = py::array_t<float>({n});
            auto r_act = py::array_t<float>({n});
            auto dones = py::array_t<uint8_t>({n});
            auto actp  = py::array_t<uint8_t>({n});
            auto win   = py::array_t<uint8_t>({n});
            auto rsn   = py::array_t<uint8_t>({n});
            v.step_batch(actions.data(), r_p0.mutable_data(), r_act.mutable_data(),
                         dones.mutable_data(), actp.mutable_data(), win.mutable_data(), rsn.mutable_data());
            return py::make_tuple(r_p0, r_act, dones, actp, win, rsn);
        })
        .def("observe_batch", [](const VecEnv& v) {
            const int n = v.num_envs;
            auto obs   = py::array_t<float>({n, OBS_CHANNELS, v.obs_h, v.obs_w});
            auto gfeat = py::array_t<float>({n, GLOBAL_FEAT_DIM});
            auto co    = py::array_t<int32_t>({n, 2});
            auto ph    = py::array_t<int32_t>({n});
            auto mask  = py::array_t<uint8_t>({n, v.obs_action_dim()});
            auto curp  = py::array_t<uint8_t>({n});
            v.observe_batch(obs.mutable_data(), gfeat.mutable_data(), co.mutable_data(),
                            ph.mutable_data(), mask.mutable_data(), curp.mutable_data());
            return py::make_tuple(obs, gfeat, co, ph, mask, curp);
        });

    m.def("co_name", [](int i) { return std::string(CO_SPECS.at(i).name); });
    m.def("co_tier", [](int i) { return static_cast<int>(CO_SPECS.at(i).tier); });
    m.def("unit_name", [](int i) { return std::string(UNIT_SPECS.at(i).name); });
    m.def("unit_cost", [](int u, int co, int power) {
        return unit_build_cost(static_cast<UnitType>(u), static_cast<COId>(co), static_cast<PowerState>(power));
    });
}
