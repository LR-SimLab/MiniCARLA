"""Pack the current BenchWorld frame without ticking a controller or a solver.

All positions are CARLA world metres. Columns are x, y, z, yaw (radians),
vx, vy (world m/s at the actor origin), half-length, half-width, kind and phase.
For measured vehicles xyz is the transformed centre of the CARLA bounding box.
Other objects retain the host's nominal geometry. Collision IDs stay positive.
A light stop line has ID -(anchor_index + 1), kind 6 and phase 0/1/2/3/4 for
Red/Yellow/Green/Off/Unknown. Multiple stops can refer to the same signal.

Use one set of writable NumPy buffers per in-flight frame. For example the
buffers can be views of pinned PyTorch CPU storage. Call after reset or step.
"""
from functools import lru_cache

import numpy as np

from .fleet_models import ROOT, catalog

BRAKE_LIGHT = 1
OPEN_DOOR = 2
SCENARIO = 4
DRIVE4W = 8
PHYSICS_OFF = 16
EMERGENCY = 32
MEASURED_BOX = 64
PROXY_BOX = 128
COOKED_BOX = 256
LIGHT_SHIFT = 9
LIGHT_UNKNOWN = 1 << 20
PARKED = 1 << 21
DOOR_PART = 1 << 22
UNKNOWN = 4
_PHASES = {"Red": 0, "Yellow": 1, "Green": 2, "Off": 3, "Unknown": UNKNOWN}
# LibCarla/source/carla/rpc/VehicleDoor.h. FL is zero, not a closed state.
_DOOR_NAMES = ("FL", "FR", "RL", "RR", "Hood", "Trunk", "All")
# Exact blueprints spawned by Bench2Drive's construction_crash_vehicle.py.
# Keep generic warning signs in the obstacle class. The physics registry is
# not remapped, as its class controls contact handling.
_CONSTRUCTION = {"static.prop.warningconstruction", "static.prop.constructioncone"}


@lru_cache(1)
def _catalog_info():
    if not (ROOT / "runtime.json").is_file():
        return {}, set()
    data = catalog()
    boxes = {}
    for name, model in data["models"].items():
        box = model["bounding_box"]
        if any(box["rotation"]):
            raise ValueError("Expected a vehicle-local axis-aligned CARLA box")
        boxes[name] = (*box["location"], *box["extent"][:2])
    emergency = {r["id"] for r in data["catalog"]["catalog"] if r["special_type"] == "emergency"}
    return boxes, emergency


def observed_frame(host):
    """Current world snapshot. Legacy/externally supplied observations have one frame."""
    frame = host.output
    return frame.get("observed", frame)


def observed_roster(host):
    """Physical slot -> (kind, collision UID, blueprint) for the observed frame."""
    frame = getattr(host, "output", None)
    if frame and "observed" in frame:
        return frame["observed"]["roster"]
    return host.slots.slots


class Observation:
    """Latch native state before BA/TM and proxy state before the scenario tree.

    Slots follow the published collision registry. The next solver input may
    already contain a spawn or omit a just-destroyed actor. It must never be
    used to recover the pose, velocity, doors or history of this snapshot.
    """
    def __init__(self, host, drives, scenario_drives, physics_off, vehicle_lights, scenario_lights):
        world = host.runtime.world
        self.start = host.background_slots
        n = self.start + len(world.actors) - 1
        self.frame = dict(frame=host.frame, actors=np.zeros((n, 10), np.float32),
                          rotations=np.zeros((n, 2), np.float32), vz=np.zeros(n, np.float32),
                          background_slots={}, scenario_slots={}, roster={}, doors={}, walker_capsules={},
                          walker_previous_xyz={}, drives=drives, scenario_drives=scenario_drives,
                          physics_off=physics_off, vehicle_lights=vehicle_lights,
                          scenario_lights=scenario_lights)
        # The BA can remove an actor (and release its slot) in this very tick.
        # Capture the incoming slot mapping before _sync_background changes it.
        for ident, state in drives.items():
            j = host.bg_indices[ident]
            uid = ident if ident <= self.start else 1024 + ident
            self._native(j, host.traffic.actors[ident], uid, state)
            self.frame["background_slots"][ident] = j
        for ident, state in scenario_drives.items():
            actor = world.drives[ident]
            j = self.start + actor.scenario_id - 1
            self._native(j, actor, j + 1, state)
            self.frame["scenario_slots"][ident] = j
        scene = getattr(host,"door_scene",None)
        if scene is not None and scene.measured is not None and scene.slot in self.frame["roster"]:
            self.frame["door_part"] = scene.measured

    def _native(self, j, actor, uid, state):
        # Read in native order: id, x/y/z, yaw (rad), vx/vy, ..., vz,
        # gear, pitch/roll (degrees). Do not use the upcoming hybrid velocity.
        row = self.frame["actors"][j]
        row[:6] = state[1:7]
        row[6:8] = actor.size
        row[8] = actor.kind
        self.frame["roster"][j] = (actor.kind, uid, actor.type_id)
        self.frame["rotations"][j] = np.deg2rad(state[23:25])
        self.frame["vz"][j] = state[21]
        if j >= self.start and actor.door is not None:
            self.frame["doors"][j-self.start] = actor.door

    def before_tree(self, world):
        # Nonnative actors have just advanced the previous tick's commands.
        # A physical vehicle still underground or awaiting its first readout
        # is not a proxy. Admission is determined solely by the native rows.
        frame = self.frame
        for key, actor in world.actors.items():
            if not key or actor.id in world.drives:
                continue
            j = self.start + key - 1
            row = frame["actors"][j]
            actor.write(row)
            if not row[8]:
                continue
            frame["roster"][j] = (int(row[8]), j+1, actor.type_id)
            r = actor.transform.rotation
            frame["rotations"][j] = r.pitch, r.roll
            frame["vz"][j] = actor.v.z
            if actor.door is not None:
                frame["doors"][key-1] = actor.door
            if hasattr(actor, "capsule"):
                frame["walker_capsules"][key-1] = actor.capsule
                if getattr(actor, "ground", None) is not None:
                    frame.setdefault("walker_ground", {})[key-1] = actor.ground.details()
                if actor.previous_xyz is not None:
                    frame["walker_previous_xyz"][key-1] = actor.previous_xyz


def capacity(host):
    """Required rows now. A later spawn can increase the count."""
    parked=getattr(host,"parked",None)
    return (len(observed_roster(host)) + len(host.assets.anchors["lights"])
            + int(bool(getattr(host,"output",None)) and "door_part" in observed_frame(host))
            + (len(parked.visible(host)) if parked is not None else 0))


def light_timing(host):
    """Join the observed controller snapshot to the negative stop-line UIDs.

    Legacy hosts without a six-column pre-command snapshot have no verified
    timing. An absent measurement is distinct from zero seconds or unfrozen.
    """
    refs = getattr(host.assets, "anchors", {}).get("lights", ())
    if not len(refs):
        return {}
    read = getattr(getattr(host, "clock", None), "snapshot_timing", None)
    rows = valid = None
    if getattr(host, "route_timing", False) and read is not None:
        rows, valid = read()
        if rows.shape != (len(refs), 6) or valid.shape != (len(refs),):
            raise ValueError("Signal clock and stop-line references disagree")
    result = {}
    for j in range(len(refs)):
        if rows is not None and valid[j]:
            phase, red, yellow, green, elapsed, frozen = rows[j]
            result[-1-j] = dict(phase=int(phase), red_s=float(red),
                yellow_s=float(yellow), green_s=float(green), elapsed_s=float(elapsed),
                frozen=bool(frozen), valid=True)
        else:
            result[-1-j] = dict(phase=UNKNOWN, red_s=None, yellow_s=None, green_s=None,
                elapsed_s=None, frozen=None, valid=False)
    return result


def _signal_slots(frame):
    """Join only IDs present in the observed solver readout, before slot reuse."""
    yield 0, None
    if "roster" not in frame:
        return
    yield from frame.get("background_slots", {}).items()
    yield from frame.get("scenario_slots", {}).items()


def signal_codes(host, out):
    """Write controller state in packed actor order, with ego at position 0.

    Low three bits hold phase+1, bit three has_traffic_light, upper bits
    the first matching stop-line index+1. Zero means no measured state.
    """
    out.fill(0)
    frame = observed_frame(host)
    states = frame.get("vehicle_signals")
    if not states:
        return
    layout = host._decision_layout
    # The layout is cached on roster equality. Use latched physical slots,
    # not whatever actor currently occupies one of the simulation slots.
    for key, slot in _signal_slots(frame):
        state = states.get(key)
        if state is None:
            continue
        linked, phase, sid = state
        if not 0 <= phase <= UNKNOWN or bool(linked) != (sid is not None):
            raise ValueError("Invalid CARLA vehicle signal dispatch")
        index = 0 if slot is None else layout.row_by_slot[slot]+1
        ref = layout.first_signal_ref.get(str(sid), 0) if linked else 0
        out[index] = (ref << 4) | (int(linked) << 3) | (phase+1)


def vehicle_signals(host):
    """Fresh full actor associations, including multiple lanes for one lamp."""
    frame = observed_frame(host)
    states = frame.get("vehicle_signals", {})
    refs = {}
    for j, row in enumerate(getattr(host.assets, "anchors", {}).get("lights", ())):
        refs.setdefault(str(row["id"]), []).append(-1-j)
    result = {}
    for key, slot in _signal_slots(frame):
        uid = 0 if slot is None else int(frame["roster"][slot][1])
        if uid in result:
            raise ValueError("Duplicate observed vehicle UID")
        linked, phase, sid = states.get(key, (False, UNKNOWN, None))
        sid = None if sid is None else str(sid)
        result[uid] = dict(valid=key in states, at_light=bool(linked), phase=int(phase),
                           signal_id=sid, stop_line_uids=list(refs.get(sid, ())))
    return result


def trigger_contacts(host):
    """Map component overlaps to the latched UIDs used by vehicle_signals."""
    query=getattr(getattr(host,"clock",None),"trigger_contacts",None)
    rows=query() if query else None
    if rows is None:return None
    frame=observed_frame(host)
    uids={key:0 if slot is None else int(frame["roster"][slot][1])
          for key,slot in _signal_slots(frame)}
    result=[]
    for item in rows:
        uid=uids.get(item["vehicle"])
        if uid is None:continue
        pose=item["geometry"]
        result.append(dict(vehicle_uid=uid,component=item["component"],group=item["group"],
                           role=item["role"],signal_id=item["sid"],shape=item["shape"],
                           center_m=pose[:3],half_extent_m=pose[3:6],rotation_pyr_deg=pose[6:]))
    return result


def speed_control(host):
    """The AI controller keeps the last entered speed sign after leaving its box."""
    limits = getattr(host, "speed_limits", None)
    if limits is None:
        return None
    sid = limits.last_sign
    return dict(limit_kmh=float(limits.kmh), signal_id=None if sid is None else str(sid),
                source="default" if sid is None else "entered_sign",
                entered=int(limits.evidence["enter_count"]),
                missing_geometry=limits.evidence["missing_geometry"],
                conflicting_entries=int(limits.evidence["conflicting_entries"]))


def metadata(host):
    """Current collision identities and OpenDRIVE references for diagnostics.

    Open vehicles also expose vehicle_door and vehicle_door_name in details()
    from the observed OpenVehicleDoor command. A separate DOOR_PART row
    carries the measured pose only when its constrained body was observed.
    """
    roster = observed_roster(host)
    result = {uid: dict(type_id=name, slot=j)
              for j, (_, uid, name) in roster.items()}
    if getattr(host, "output", None):
        for slot, door in observed_frame(host).get("doors", {}).items():
            actor = roster.get(host.background_slots + slot)
            if actor is None:
                continue
            code = int(door)
            if code != door or not 0 <= code < len(_DOOR_NAMES):
                raise ValueError(f"Invalid CARLA VehicleDoor value: {door!r}")
            result[actor[1]].update(vehicle_door=code, vehicle_door_name=_DOOR_NAMES[code])
        part=observed_frame(host).get("door_part")
        if part is not None:
            from .decision_doors import UID
            key=UID+part["parent_uid"]
            result[part["parent_uid"]]["door_part_uid"]=key
            result[key]=dict(part,slot=None,component="door")
    for j, r in enumerate(host.assets.anchors["lights"]):
        result[-1-j] = dict(type_id="traffic.traffic_light", slot=j, signal_id=str(r["id"]))
    parked=getattr(host,"parked",None)
    if parked is not None:
        for i in parked.visible(host):
            slot=parked.record.slots[i]
            result[int(parked.record.ids[i])]=dict(type_id="static.prop.mesh",
                slot=parked.first+int(i),slot_id=slot.slot_id,asset=slot.asset)
    return result


class _Layout:
    """Static packing and geometry indices. Rebuild only when the roster changes."""
    def __init__(self, host):
        refs = host.assets.anchors["lights"]
        self.refs = refs
        self.lights = np.asarray([(*r["stop_xyz"], r["stop_yaw"], 0., 0., .2, r["half_width"], 6., UNKNOWN)
                                  for r in refs], dtype=np.float32).reshape(-1, 10)
        self.signals = tuple(str(r["id"]) for r in refs)
        self.first_signal_ref = {}
        for j, sid in enumerate(self.signals):
            self.first_signal_ref.setdefault(sid, j+1)
        self.world = host.runtime.world
        self.roster = observed_roster(host)
        self.slots = np.array(sorted(self.roster), dtype=np.intp)
        self.row_by_slot = {int(slot): i for i, slot in enumerate(self.slots)}
        n = len(self.slots)
        self.ids = np.empty(n + len(refs), dtype=np.int64)
        self.ids[n:] = np.arange(-1, -1-len(refs), -1)
        self.base = np.zeros(len(self.ids), dtype=np.int32)
        bg = {slot: key for key, slot in observed_frame(host)["background_slots"].items()}
        self.background = {}
        self.scenario = {}
        self.doors = {}
        self.lamps = []
        self.construction = []
        boxes, emergency = _catalog_info()
        idx, geometry, vehicles = [], [], []
        for i, j in enumerate(self.slots):
            kind, uid, name = self.roster[j]
            self.ids[i] = uid
            if kind == 4 and name in _CONSTRUCTION:
                self.construction.append(i)
            if j < host.background_slots:
                self.background[bg[j]] = i
                actor = host.traffic.actors[bg[j]]
            else:
                k = int(j)-host.background_slots
                actor = self.world.actors[k+1]
                self.doors[k] = i
                if getattr(actor, "scenario_id", None) == k+1:
                    self.scenario[actor.id] = i
                self.lamps.append((i, actor))
                self.base[i] |= SCENARIO
            if name in emergency or getattr(actor, "special_type", None) == "emergency":
                self.base[i] |= EMERGENCY
            if kind in (3,4) and hasattr(actor,"cooked_geometry"):
                self.base[i] |= COOKED_BOX
                idx.append(i)
                geometry.append(actor.cooked_geometry)
                vehicles.append(actor)
            elif kind == 1 and name in boxes:
                self.base[i] |= COOKED_BOX if name in catalog().get("derived_ids", ()) else MEASURED_BOX
                idx.append(i)
                geometry.append(boxes[name])
                vehicles.append(actor)
            else:
                self.base[i] |= PROXY_BOX
        self.idx = np.asarray(idx, dtype=np.intp)
        self.geometry_slots = self.slots[self.idx]
        self.geometry = np.asarray(geometry, dtype=np.float32).reshape(-1, 5)
        self.vehicles = vehicles

    def correct_centres(self, rows, tilt=None):
        # Same CARLA FRotator axes as b2d_speed_limits._axes. Actor yaw in
        # the payload and transform pitch/roll in b2d_native._pose are radians.
        idx = self.idx
        if not len(idx):
            return
        yaw = rows[idx, 3]
        if tilt is not None:
            pitch, roll = tilt[self.geometry_slots].T
        else:
            rotations = [a.transform.rotation for a in self.vehicles]
            pitch = np.fromiter((r.pitch for r in rotations), np.float32, count=len(idx))
            roll = np.fromiter((r.roll for r in rotations), np.float32, count=len(idx))
        x, y, z = self.geometry[:, :3].T
        c, s = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cr, sr = np.cos(roll), np.sin(roll)
        lateral, height = cr*y + sr*z, cr*z - sr*y
        forward = cp*x - sp*height
        rows[idx, 0] += c*forward - s*lateral
        rows[idx, 1] += s*forward + c*lateral
        rows[idx, 2] += sp*x + cp*height
        rows[idx, 6:8] = self.geometry[:, 3:]

    def phases(self, host, rows):
        rows[:] = self.lights
        # Tick snapshot precedes scenario freezer commands. Never substitute
        # a future controller state for a missing observed ID.
        if getattr(host,"route_timing",False) and host.clock is not None:
            if self.signals:
                host.clock.snapshot_phases(rows[:,9])
            return
        observed = getattr(host, "observed_signals", None)
        if observed is not None:
            for i, sid in enumerate(self.signals):
                value = observed.get(sid)
                if value is not None:
                    rows[i, 9] = value[0] if value[0] in (0, 1, 2, 3) else UNKNOWN
        else:
            # BenchWorld.observe() may receive a partial, ID-keyed phase map.
            for i, sid in enumerate(self.signals):
                light = host.criteria.lights.get(sid)
                if light is not None:
                    rows[i, 9] = _PHASES.get(light.state, UNKNOWN)

    def write_flags(self, frame, flags):
        flags[:] = self.base
        if "vehicle_lights" in frame:
            for key,lights in frame["vehicle_lights"].items():
                i = self.background.get(key)
                if i is not None and lights:
                    flags[i] |= (LIGHT_UNKNOWN if lights<0 else
                                 ((lights & (2047^8)) << LIGHT_SHIFT) | ((lights & 8)>>3))
        else:
            for key in frame["brake_lights"]:
                i = self.background.get(key)
                if i is not None:
                    flags[i] |= BRAKE_LIGHT
        observed=frame.get("scenario_lights")
        for i, actor in self.lamps:
            lights = int(actor.lights) if observed is None else observed.get(actor.id,0)
            if lights<0:
                flags[i] |= LIGHT_UNKNOWN
                continue
            # The existing brake flag is decoded as VehicleLightState.Brake
            # by both kernels. Preserve the other ten CARLA vehicle lamp bits.
            flags[i] |= (lights & (2047^8)) << LIGHT_SHIFT
            if lights & 8:
                flags[i] |= BRAKE_LIGHT
        for slot in frame["doors"]:
            i = self.doors.get(slot)
            if i is not None:
                flags[i] |= OPEN_DOOR
        off = frame["physics_off"]
        for key, table in (("drives", self.background), ("scenario_drives", self.scenario)):
            for drive_id in frame[key]:
                i = table.get(drive_id)
                if i is not None:
                    flags[i] |= DRIVE4W | (PHYSICS_OFF if drive_id in off else 0)


def snapshot(host, out, ids, flags):
    """Write packed actors followed by stop lines. Zero the unused tail.

    flags contains BRAKE_LIGHT, OPEN_DOOR, SCENARIO, DRIVE4W, PHYSICS_OFF,
    EMERGENCY, MEASURED_BOX, PROXY_BOX and COOKED_BOX in increasing bit order. DRIVE4W
    describes a body already present in the solver readout. PHYSICS_OFF is
    its applied hybrid mode. Bits 9..19 hold the other VehicleLightState
    flags and bit 20 denotes an unknown mask. Physical decision frames only
    include native vehicles present in the current solver readout.
    """
    frame = getattr(host, "output", None)
    if not frame:
        raise RuntimeError("Call reset(), step() or observe() before snapshot()")
    frame = observed_frame(host)
    n = capacity(host)
    for value, dtype, shape in ((out, np.float32, (len(out), 10)),
                                (ids, np.int64, (len(out),)),
                                (flags, np.int32, (len(out),))):
        if not (isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype
                and value.flags.c_contiguous and value.flags.writeable):
            raise ValueError(f"Expected writable contiguous {dtype} buffer {shape}")
    if len(out) < n:
        raise ValueError(f"Decision snapshot needs {n} rows, got {len(out)}")
    source = frame["actors"]
    if (any(np.may_share_memory(src, v) for src in (source, host.output["actors"])
            for v in (out, ids, flags)) or np.may_share_memory(ids, flags)
            or np.may_share_memory(out, ids) or np.may_share_memory(out, flags)):
        raise ValueError("Decision buffers must not alias actor data or each other")
    layout = getattr(host, "_decision_layout", None)
    if (layout is None or layout.world is not host.runtime.world
            or layout.refs is not host.assets.anchors["lights"] or layout.roster != observed_roster(host)):
        layout = host._decision_layout = _Layout(host)
    count = len(layout.slots)
    if np.count_nonzero(source[:, 8]) != count:
        raise ValueError("Actor registry and frame disagree")
    np.take(source, layout.slots, axis=0, out=out[:count])
    if layout.construction:
        out[layout.construction, 8] = 5
    layout.correct_centres(out, frame.get("rotations"))
    stop=len(layout.ids)
    if len(layout.signals):
        layout.phases(host, out[count:stop])
    ids[:stop] = layout.ids
    layout.write_flags(frame, flags[:stop])
    part=frame.get("door_part")
    if part is not None:
        from .decision_doors import UID
        out[stop]=part["row"]
        ids[stop]=UID+part["parent_uid"]
        flags[stop]=DOOR_PART | OPEN_DOOR | COOKED_BOX | SCENARIO | LIGHT_UNKNOWN
        stop+=1
    if n>stop:
        p=host.parked
        which=p.visible(host)
        out[stop:n]=p.record.rows[which]
        ids[stop:n]=p.record.ids[which]
        flags[stop:n]=COOKED_BOX | PARKED | LIGHT_UNKNOWN
    out[n:] = 0
    ids[n:] = 0
    flags[n:] = 0
    return n
