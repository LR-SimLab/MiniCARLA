"""Generate CARLA 0.9.15 VehicleLightStage for mini_tm_source's Host.

Insert generate() into methods before the Constants.h reference scan. TrafficManagerLocal
captures the entire world's light masks and weather once before the actor loop.
Pass that immutable snapshot to VehicleLightUpdate immediately after each Plan and
before clamping brake. Commit next_masks only after all actors have run.

The offline stage sees a projection of that snapshot and the control batch for
one actor. Host::step rejects duplicate actor IDs, and MotionPlanStage emits a
single ApplyVehicleControl or ApplyTransform per actor. No other actor can
satisfy either ID lookup in Update. No transport or rendering is needed.
"""
from hashlib import sha256
from pathlib import Path


TM = Path(__file__).resolve().parents[1] / ".sources/carla/LibCarla/source/carla/trafficmanager"
HASH = {
    "VehicleLightStage.cpp": "e3e76b1ec6e41c96948d93bfb14fb6680e81fccef5e1387e192bd78de36820e9",
    "VehicleLightStage.h": "dd451f5577832413070792fcc169a7724e728b27e30c307ef7e8e19445702190",
    "TrafficManagerLocal.cpp": "7edb971fcaedb50fe210f409fedf0727f46749e086fa2e183fb6d7150c2d61dd",
    "Parameters.cpp": "6aaa106c566db5dcc5de83e53250a694099ddc22ad6cc9e58f5038b4a076df66",
    "SimpleWaypoint.h": "957803b966c50da6b37466e2220c261d275ffa410aea131ae2e452e35b39efe6",
    "../rpc/VehicleLightState.h": "f196a1f0f28dfd9db0ea768ce3e229284ab75d59fbe9d1a3fe2d6da75895612e",
    "Constants.h": "76324d5af981e19acbf95c2858fef1113879aed3f7276779b15d13a09e92a2d7",
    "MotionPlanStage.cpp": "1eab3ced509971b5faa8507c09ed546e165f68ad5cf37d59c0411e953c9380ed",
}


def _read():
    text = {}
    for name, expected in HASH.items():
        raw = (TM / name).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Unexpected CARLA vehicle lights source " + name)
        text[name] = raw.decode("utf-8-sig").replace("\r\n", "\n")
    return text


def _enum(source, start):
    pos = source.index(start)
    return source[pos:source.index("};", pos) + 2]


def generate():
    text = _read()
    stage = text["VehicleLightStage.cpp"]
    body = stage[stage.index("void VehicleLightStage::UpdateWorldInfo()"):
                 stage.index("void VehicleLightStage::RemoveActor(")]
    # Use the host's actual WP pointers. The cached road_option byte is supplied
    # alongside the packed points. The single control slot is a typed projection
    # of rpc::Command, so no dependency on the full LibCarla/Boost RPC stack.
    for src, replacement, count in (
        ("void VehicleLightStage::", "void ", 2),
        ("waypoint->GetRoadOption()", "GetRoadOption(waypoint)", 1),
        ("boost::variant2::get_if<carla::rpc::Command::ApplyVehicleControl>(&control_frame[cc].command)",
         "control_frame[cc].vehicle_control()", 1),
    ):
        if body.count(src) != count:
            raise ValueError("Unexpected stage access: " + src)
        body = body.replace(src, replacement)
    road = _enum(text["SimpleWaypoint.h"], "enum class RoadOption")
    lights = _enum(text["../rpc/VehicleLightState.h"], "using flag_type = uint32_t;")
    return "\n".join((
        "// CARLA VehicleLightStage.cpp (MIT). Constants extracted by mini_tm_source.",
        "struct DecisionVehicleLights {",
        road, "struct rpc { struct VehicleLightState {", lights, "};",
        _BRIDGE, body, "};", _CALL,
    ))


_BRIDGE = r"""
    struct Command {
        struct ApplyVehicleControl { ActorId actor; struct { float brake; } control; };
        struct SetVehicleLightState {
            ActorId actor;
            uint32_t mask;
            SetVehicleLightState(ActorId id, uint32_t bits):actor(id),mask(bits){}
        };
    };
}; // rpc
using carla = DecisionVehicleLights;
struct Weather { float sun_altitude_angle, precipitation, fog_density; };
struct LightList {
    std::pair<ActorId,uint32_t> one;
    const auto* begin() const { return &one; }
    const auto* end() const { return &one+1; }
};
struct Snapshot {
    LightList lights;
    Weather parameters;
    LightList GetVehiclesLightStates() const {return lights;}
    Weather GetWeather() const {return parameters;}
};
struct Settings {
    ActorId id;
    bool enabled;
    bool GetUpdateVehicleLights(ActorId query) const {return query==id && enabled;}
};
struct Commands {
    rpc::Command::ApplyVehicleControl action;
    bool physics;
    uint32_t result;
    size_t size() const {return 1;}
    Commands& operator[](size_t) {return *this;}
    rpc::Command::ApplyVehicleControl* vehicle_control() {
        return physics ? &action : nullptr;
    }
    void push_back(rpc::Command::SetVehicleLightState update) {
        if(update.actor!=action.actor) throw std::logic_error("TM light actor mismatch");
        result=update.mask;
    }
};
const std::vector<ActorId>& vehicle_id_list;
const std::unordered_map<ActorId,Buffer>& buffer_map;
Settings parameters;
Snapshot world;
Commands control_frame;
const WP* first;
size_t count;
const uint8_t* options;
bool unknown=false;
LightList all_light_states{};
Weather weather{};
RoadOption GetRoadOption(SimpleWaypointPtr wp) {
    // Only Host::points and its contiguous successors are packed into this ABI.
    const auto offset=reinterpret_cast<uintptr_t>(wp)-reinterpret_cast<uintptr_t>(first);
    const auto i=offset/sizeof(WP);
    if(!options || offset%sizeof(WP) || i>=count || options[i]>uint8_t(RoadOption::RoadEnd)) {
        unknown=true;
        return RoadOption::Void; // discard the entire result if this value is read
    }
    return static_cast<RoadOption>(options[i]);
}
"""

_CALL = r"""
void VehicleLightUpdate(unsigned long j, bool physics, float brake, const WP* base,
                        const uint8_t* options, const uint8_t* automatic,
                        const uint32_t* masks, const float* weather, uint32_t* next_masks) {
    if(!next_masks) return;
    constexpr uint32_t missing=uint32_t(-1);
    if(!masks || !automatic || automatic[j]>1 || masks[j]==missing) {
        next_masks[j]=missing;
        return;
    }
    if(!automatic[j]) {
        next_masks[j]=masks[j];
        return;
    }
    if(!weather || !std::isfinite(weather[0]) || !std::isfinite(weather[1]) ||
       !std::isfinite(weather[2]) || base!=points.data()) {
        next_masks[j]=missing;
        return;
    }
    const ActorId id=vehicle_id_list.at(j);
    DecisionVehicleLights stage{
        vehicle_id_list, buffer_map, {id,automatic[j]!=0},
        {{{id,masks[j]}},{weather[0],weather[1],weather[2]}},
        {{id,{brake}},physics,masks[j]},base,points.size(),options
    };
    stage.UpdateWorldInfo();
    stage.Update(j);
    next_masks[j]=stage.unknown ? missing : stage.control_frame.result;
}
"""
