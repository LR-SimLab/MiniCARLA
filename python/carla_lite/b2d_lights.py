"""CARLA source clocks, one isolated instance per Bench2Drive world.

Town01 has an independent snapshot. An optional stock registry supplies only
static registration, durations and trigger geometry. The bundled registry also
uses CARLA-generated groups for covered towns. Custom registries stand alone.
"""
import ctypes as ct
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from .decision_freezer import order_commands
from .decision_signal_defaults import generated_status
import weakref

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
LIBRARY = _ROOT / "build-physx-fleet/Release/lite_lights.dll"
if not LIBRARY.is_file():
    LIBRARY = _ROOT / "build-physx-multi/Release/lite_lights.dll"
SIGNALS = _ROOT / "build-mini-signals/lite_signals.dll"


@lru_cache(maxsize=4)
def _load(path):
    manifest = json.loads(path.with_name("runtime.json").read_text(encoding="utf-8-sig"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["traffic_lights"]["dll_sha256"]:
        raise RuntimeError(f"Traffic light DLL hash mismatch: {path}")
    dll = ct.CDLL(str(path))
    ptr, integer, scalar = ct.c_void_p, ct.c_int, ct.c_float
    for name, args, result in (
        ("create", [integer, ptr, integer, ptr], ptr),
        ("destroy", [ptr], None), ("reset", [ptr], None),
        ("tick", [ptr, scalar], None), ("set", [ptr, integer, integer, scalar], integer),
        ("read", [ptr, ptr], None), ("vehicles", [ptr, integer, ptr, ptr, ptr], integer),
    ):
        fn = getattr(dll, "ll_"+name)
        fn.argtypes, fn.restype = args, result
    if hasattr(dll, "ll_seed"):
        dll.ll_seed.argtypes, dll.ll_seed.restype = [ptr, integer], integer
    if hasattr(dll,"ll_add_stop_checks"):
        dll.ll_add_stop_checks.argtypes,dll.ll_add_stop_checks.restype=[ptr,integer,ptr],integer
        dll.ll_stop_occupancy.argtypes,dll.ll_stop_occupancy.restype=[ptr,integer,ptr],integer
    if hasattr(dll,"ll_vehicles_3d"):
        dll.ll_vehicles_3d.argtypes,dll.ll_vehicles_3d.restype=[ptr,integer,ptr,ptr,ptr],integer
    if hasattr(dll,"ll_vehicles_mask"):
        dll.ll_vehicles_mask.argtypes,dll.ll_vehicles_mask.restype=[ptr,integer,ptr,ptr,ptr,integer,ptr],integer
    if hasattr(dll,"ll_tick_physical"):
        dll.ll_tick_physical.argtypes,dll.ll_tick_physical.restype=[ptr,scalar],integer
        dll.ll_stop_timers.argtypes,dll.ll_stop_timers.restype=[ptr,integer,ptr],integer
    return dll


def _registry_entry(assets, registry):
    if not registry:
        return None
    bundled = False
    if not isinstance(registry, dict):
        path = Path(registry)
        bundled = path.resolve() == (_ROOT / "data/b2d-map-assets/stock_signals.json").resolve()
        registry = json.loads(path.read_bytes())
        if not registry:
            return None
    if registry["schema"] != "carla-lite.stock-lights.1":
        raise ValueError("Unknown stock light registry")
    record = registry["towns"].get(assets.town)
    if assets.town in registry["towns"] and not record:
        return None
    if bundled and registry["towns"]:
        from .decision_signal_defaults import merge_registry
        return merge_registry(assets.town, assets.map.meta["xodr_sha256"], record)
    if record is None:
        return None
    if record["town"] != assets.town or record["xodr_sha256"] != assets.map.meta["xodr_sha256"]:
        raise ValueError("Stock light registry town or XODR mismatch")
    return record


def _layout(assets, snapshot=None, registry=None):
    """CARLA MapBuilder uses ordered sets of string controller IDs and numeric junctions."""
    m = assets.map
    nodes = m.nodes
    controllers, junctions = nodes["controllers"], nodes["junctions"]
    groups, owner = defaultdict(set), defaultdict(set)
    for jid, junction in junctions.items():
        for cid in junction["controllers"]:
            groups[cid].add(int(jid))
            for sid in controllers.get(cid, ()):
                owner[str(sid)].add(cid)
    refs = {str(ref["id"]) for ref in assets.anchors["lights"]}
    # SpawnTrafficLights excludes uncontrolled signals inside junctions.
    # Preserve their stop geometry and UID but never fabricate a controller.
    junction_only = refs.intersection((registry or {}).get("junction_only", ()))
    anchors = refs - junction_only
    wanted = {min(groups[min(owner[sid])]) for sid in anchors if owner[sid]}
    # Controllers outside the 45 m route window still consume a slot in the cycle.
    known = getattr(m,"light_ids",None)
    if known is None:
        known = {str(r["id"]) for r in m.controls["lights"]}
        known.update(str(row["id"]) for row in m.cache.signals if row["kind"] == "1000001")
    by_controller = defaultdict(list)
    unresolved = set()
    for sid, options in owner.items():
        if not options:
            continue
        cid = min(options)
        if min(groups[cid]) in wanted:
            if sid in known:
                by_controller[cid].append(sid)
            else:
                unresolved.add(sid)
    layout = []
    for jid in sorted(wanted):
        members = []
        for cid in dict.fromkeys(junctions[str(jid)]["controllers"]):
            signals = by_controller.get(cid)
            if signals and min(groups[cid]) == jid:
                members.append((cid, sorted(signals)))
        if members:
            layout.append((jid, members))
    for sid in sorted(anchors):
        if not owner[sid]:
            # RegisterLightComponentFromOpenDRIVE creates an isolated group.
            layout.append((None, [(None, [sid])]))
    if snapshot:
        # ATrafficLightBase::GetGroupTrafficLights iterates the registered
        # controller array, then the signal components within each controller.
        # Actor IDs are only a join key. Sorting them would reorder junction 26.
        by_actor = {l["actor"]: sid for sid, l in snapshot.items()}
        for _, members in layout:
            signals = [s for _, group in members for s in group]
            orders = {tuple(by_actor[a] for a in snapshot[s]["group"]) for s in signals}
            if len(orders) != 1:
                raise ValueError("Inconsistent observed traffic light group")
            order, = orders
            if len(order) != len(signals) or set(order) != set(signals):
                raise ValueError("Observed and mapped traffic light groups disagree")
            for _, group in members:
                group.sort(key=order.index)
            members.sort(key=lambda pair:order.index(pair[1][0]))
            if tuple(s for _, group in members for s in group) != order:
                raise ValueError("Observed lights split a controller")
    registered, timings = [], {}
    if registry is not None:
        orders = {}
        for group in registry["groups"]:
            if not group or len(group) != len(set(group)):
                raise ValueError("Empty or duplicate registry group")
            for sid in group:
                if sid in orders or not isinstance(sid, str) or not sid:
                    raise ValueError("Ambiguous registry signal ID")
                orders[sid] = group
        cycles = registry["durations"]
        if not set(cycles).issubset(orders):
            raise ValueError("Unregistered signal duration")
        for _, members in layout:
            signals = [s for _, group in members for s in group]
            observed = next((orders[s] for s in signals if s in orders), None)
            if observed is None:
                continue
            if set(observed) != set(signals):
                raise ValueError(f"Stock group differs from mapped signals: {observed}")
            if snapshot and observed != signals:
                raise ValueError("Stock and snapshot registration orders disagree")
            for _, group in members:
                group.sort(key=observed.index)
                known = {tuple(cycles[s]) for s in group if s in cycles}
                if not known:
                    continue
                if len(known) != 1:
                    raise ValueError("Conflicting durations for a shared light controller")
                cycle, = known
                if len(cycle) != 3 or not all(math.isfinite(t) and t >= 0 for t in cycle):
                    raise ValueError("Invalid stock cycle durations")
                timings[group[0]] = cycle
            members.sort(key=lambda pair:observed.index(pair[1][0]))
            if [s for _, group in members for s in group] != observed:
                raise ValueError("Stock registration splits an XODR controller")
            registered.extend(observed)
    ids, spec, controller = [], [], 0
    for group, (_, members) in enumerate(layout):
        for cid, signals in members:
            for sid in signals:
                ids.append(sid)
                spec.append((group, controller, int(cid is None)))
            controller += 1
    if len(set(ids)) != len(ids) or not anchors.issubset(ids):
        raise ValueError("Incomplete or ambiguous signal identity")
    evidence = dict(group_count=len(layout), controller_count=controller, light_count=len(ids),
                    route_light_count=len(anchors), standalone_ids=sorted(i for i in anchors if not owner[i]),
                    multiple_controller_ids={i:sorted(owner[i]) for i in ids if len(owner[i]) > 1},
                    unverified_controller_members=sorted(unresolved),
                    controller_order=("CARLA GetGroupTrafficLights actor order" if snapshot else
                                      "XODR junction declaration, UE registration order unverified"),
                    epoch="CARLA ResetGroup", trigger_geometry="component-derived OBBs",
                    trigger_dispatch="sampled 3D box overlap; no engine sweep",
                    missing_trigger_ids=[], freezer_nodes=0, actor_alias_corrections=0)
    record = registry or {}
    measured = set(record.get("measured_order_ids", registered)).intersection(registered)
    cycles = set(record.get("measured_duration_ids", record.get("durations", {}))).intersection(registered)
    source = generated_status(record)
    fallback = [] if snapshot else sorted(set(ids) - set(registered))
    inferred = sorted(set(registered) - measured)
    registration = record.get("registration_source")
    preplaced = registration == "ue_preplaced"
    inferred_cycles = sorted((set(registered) & set(record.get("durations", {}))) - cycles)
    unverified = sorted(fallback + (inferred if source == "source_candidate_no_stock_capture" else []))
    evidence.update(unverified_order_ids=unverified, registry_order_ids=[i for i in registered if i in measured],
                    registry_duration_ids=sorted(cycles), registry_controller_cycles=timings,
                    registration_source=registration, signal_status=source,
                    generated_order_ids=[] if preplaced else inferred,
                    generated_status=None if preplaced else source,
                    generated_duration_ids=[] if preplaced else inferred_cycles,
                    preplaced_order_ids=inferred if preplaced else [],
                    preplaced_duration_ids=inferred_cycles if preplaced else [],
                    junction_only=sorted(junction_only), xodr_fallback_ids=fallback)
    if registered:
        evidence["controller_order"] = ("CARLA stock GetGroupTrafficLights; XODR fallback for unverified IDs"
                                        if unverified else "CARLA stock GetGroupTrafficLights actor order")
        evidence["registry_binding"] = registry["binding"]
        if inferred:
            label = "UE BP_TrafficLightGroup.TrafficLights" if preplaced else "CARLA generated controllers"
            evidence["controller_order"] = label + " (" + source + ")"
    return ids, np.asarray(spec, np.int32).reshape(-1,3), evidence


class _Lamp:
    """The methods called by the unmodified ScenarioRunner TrafficLightFreezer."""
    def __init__(self, clock, sid):
        self.clock, self.sid = clock, sid

    def get_state(self): return int(self.clock._get(self.sid, 0))
    def get_red_time(self): return self.clock._get(self.sid, 1)
    def get_yellow_time(self): return self.clock._get(self.sid, 2)
    def get_green_time(self): return self.clock._get(self.sid, 3)
    def get_elapsed_time(self): return self.clock._get(self.sid, 4)
    def set_state(self, value): self.clock._set(self.sid, 0, value)
    def set_red_time(self, value): self.clock._set(self.sid, 1, value)
    def set_yellow_time(self, value): self.clock._set(self.sid, 2, value)
    def set_green_time(self, value): self.clock._set(self.sid, 3, value)


class LightClock:
    """One native graph. Call tick before TM, observe the freezer after tree.tick."""
    def __init__(self, assets, *, library=LIBRARY, use_snapshot=True, registry=None,
                 painted_stops=(),physics=None):
        self.route_id = str(assets.id)
        self._freezer_nodes = assets.map.nodes
        entry = _registry_entry(assets, registry)
        snapshot = {}
        if assets.map.meta.get("snapshot") and assets.anchors["lights"]:
            world = json.loads((_ROOT/"data/exports"/assets.town/"world.json").read_text(encoding="utf8"))
            if world["xodr_sha256"] != assets.map.meta["xodr_sha256"]:
                raise ValueError("Mismatched signal snapshot")
            snapshot = {str(l["signal"]):l for l in world["lights"]}
        self.ids, spec, self.evidence = _layout(assets, snapshot, entry)
        self.placed_stops=(entry or {}).get('placed_stops',[])
        self.painted_stops=set((entry or {}).get('painted_stop_ids',[]))
        self.painted_stops.update(painted_stops)
        stop_boxes=[[b] for b in self.placed_stops]
        self.stop_ids={}
        checks=[]
        generated=None
        if not stop_boxes and assets.anchors.get("signs"):
            from .decision_stop_areas import areas
            generated=areas(assets)
        if generated is not None:
            for sid,entry_boxes in sorted(generated.items()):
                if sid in self.painted_stops:
                    raise ValueError("Stop-area pack includes painted stencil "+sid)
                stop_boxes.append(entry_boxes["stop_boxes"])
                index=-len(stop_boxes)
                self.stop_ids[sid]=index
                checks.extend((index,*b["xyz"],b["yaw"],*b["extent"],b["pitch"],b["roll"])
                              for b in entry_boxes["check_boxes"])
        elif self.painted_stops and not stop_boxes:
            sids={str(r['id']) for r in assets.anchors['signs'] if str(r['kind'])=='206'}
            for sid in sorted(sids-self.painted_stops):
                components=assets.map.effects.get('206/'+sid,{}).get('boxes',[])
                if components:stop_boxes.append(components)
        if library==LIBRARY and SIGNALS.is_file() and (stop_boxes or generated is not None or physics is not None):
            library=SIGNALS
        self.evidence['stop_callback_count']=len(stop_boxes) if library==SIGNALS else 0
        self.evidence['stop_effects_available']=len(stop_boxes)
        self.evidence['conflict_check_boxes']=False
        self.evidence['stop_check_count']=0
        self.evidence['stop_effect_volume_count']=sum(map(len,stop_boxes))
        self.evidence['signal_library']=Path(library).name
        self.dll = _load(Path(library).resolve())
        self.tilted_vehicles=hasattr(self.dll,"ll_vehicles_3d")
        self.index = {sid:i for i, sid in enumerate(self.ids)}
        refs = assets.anchors["lights"]
        self._junction_only = set(self.evidence["junction_only"])
        self._route = sorted({str(r["id"]) for r in refs} - self._junction_only)
        self._rows = np.asarray([(*r["stop_xyz"], r["stop_yaw"], 0., 0., .2, r["half_width"], 6., 0.)
                                 for r in refs], dtype=np.float32).reshape(-1, 10)
        self._indices = np.asarray([self.index.get(str(r["id"]), -1) for r in refs], dtype=np.int32)
        self._active_refs = np.flatnonzero(self._indices >= 0) if self._junction_only else None
        self._state = np.empty((len(self.ids), 6), dtype=np.float32)
        self._dirty = True
        self._keys = {}
        self._counter = 0
        self._vehicle_batch = None
        self._dispatched = {}
        self._current = {}
        if not use_snapshot:
            snapshot = {}
        boxes = []
        measured = 0
        light_boxes = {}
        if physics is not None and self.index and (entry or {}).get("registration_source") == "carla_generated":
            from .decision_light_areas import areas
            light_boxes = areas(assets) or {}
        components = 0
        # The agent asks for the actor's aggregate bounds. Vehicle callbacks
        # use components, with a separate registration for every emitted box.
        self.trigger_bounds=entry.get('trigger_bounds',{}) if entry else {}
        for sid, i in self.index.items():
            if sid in light_boxes:
                for b in light_boxes[sid]:
                    pitch,yaw,roll = map(math.radians,b["rotation_deg"])
                    boxes.append((i,*b["xyz"],yaw,*b["extent"],pitch,roll))
                    components+=1
                continue
            if sid in self.trigger_bounds:
                b=self.trigger_bounds[sid]
                boxes.append((i,*b['xyz'],b['yaw'],*b['extent'],b['pitch'],b.get('roll',0.)))
                measured+=1
                continue
            # The world snapshot reports merged actor bounds, not every overlap
            # component. Keep separate source-derived boxes for vehicle callbacks.
            item = assets.map.effects.get("1000001/"+sid)
            if not item or not item["boxes"]:
                self.evidence["missing_trigger_ids"].append(sid)
                continue
            for box in item["boxes"]:
                boxes.append((i, *box["xyz"], box["yaw"], *box["extent"], box["pitch"],box.get("roll",0.)))
        if library==SIGNALS:
            for j,parts in enumerate(stop_boxes,1):
                for b in parts:
                    boxes.append((-j,*b['xyz'],b['yaw'],*b['extent'],b['pitch'],b.get('roll',0.)))
        source_geometry = np.array(boxes, np.float64).reshape(-1,10)
        geometry = np.ascontiguousarray(source_geometry[:,:9])
        if not np.isfinite(geometry).all() or np.any(geometry[:,5:8] <= 0):
            raise ValueError("Invalid light trigger")
        self.evidence["trigger_boxes"] = len(boxes)
        self.evidence['actor_bounds_count']=measured
        self.evidence['generated_light_boxes']=components
        if components:
            self.evidence['trigger_geometry']='UTrafficLightComponent::InitializeSign'
        elif measured:
            self.evidence['trigger_geometry']='stock actor trigger bounds with component fallback'
        self.handle = self.dll.ll_create(len(self.ids), spec.ctypes.data, len(boxes), geometry.ctypes.data)
        if not self.handle:
            raise RuntimeError("CARLA light initialization failed")
        self._destroy = weakref.finalize(self, self.dll.ll_destroy, self.handle)
        self._overlap=None
        self._timer_after_physics=bool(physics is not None and stop_boxes and
                                       hasattr(self.dll,"ll_tick_physical"))
        self.evidence["post_physics_stop_timers"]=self._timer_after_physics
        boxes3=np.empty((0,10),np.float64)
        if generated and library==SIGNALS and hasattr(self.dll,"ll_add_stop_checks"):
            boxes3=np.asarray(checks,dtype=np.float64).reshape(-1,10)
            if self.dll.ll_add_stop_checks(self.handle,len(boxes3),boxes3.ctypes.data):
                self.close()
                raise RuntimeError("Invalid CARLA stop-sign check geometry")
            self.evidence.update(conflict_check_boxes=True,stop_check_count=len(boxes3),
                                 stop_source="UStopSignComponent::InitializeSign",
                                 stop_check_frame="global at origin zero")
        if physics is not None and (len(geometry) or len(boxes3)):
            if not self.tilted_vehicles or not hasattr(self.dll,"ll_vehicles_mask"):
                self.close()
                raise RuntimeError("Rebuild the CARLA signal callback adapter")
            from .decision_trigger import TriggerQuery
            self._overlap=TriggerQuery(physics,source_geometry,boxes3)
            self.evidence.update(trigger_dispatch="PhysX vehicle shapes vs component boxes at end of step",
                                 wheel_bone_models=getattr(physics,"wheel_bone_models",0),
                                 physx_trigger_boxes=len(self._overlap.rows),fallback_vehicle_ticks=0)
        # Changing cycle lengths does not advance the controller or set phase.
        for sid, cycle in self.evidence["registry_controller_cycles"].items():
            for j, duration in enumerate(cycle, start=1):
                self._set(sid, j, duration)
        for sid, i in self.index.items():
            if sid in snapshot and snapshot[sid]["state"] == "Green":
                if not hasattr(self.dll,"ll_seed") or self.dll.ll_seed(self.handle, i):
                    raise RuntimeError("Rebuild lite_lights with snapshot controller selection")
        self._sync()
        initial = self._state.copy()
        measured=0
        for sid, i in self.index.items():
            if sid in snapshot:
                record = snapshot[sid]
                if sid in self.evidence["registry_duration_ids"] and tuple(record["cycle_s"]) != tuple(initial[i,1:4]):
                    raise ValueError("Stock and snapshot controller durations disagree")
                if int(initial[i,0]) != ("Red","Yellow","Green","Off").index(record["state"]):
                    raise ValueError("Cannot seed phase from snapshot with a different active controller")
                for j, duration in enumerate(record["cycle_s"], start=1):
                    self._set(sid, j, duration)
                self._set(sid, 4, record["elapsed"])
                measured += 1
        if measured:
            self.evidence["epoch"] = "world snapshot"
        self.evidence["snapshot_ids"] = measured

    def _sync(self):
        if not self.handle:
            raise RuntimeError("Light clock closed")
        if self._dirty:
            self.dll.ll_read(self.handle, self._state.ctypes.data)
            self._dirty = False

    def _get(self, sid, field):
        # LibCarla TrafficLight::GetState/Get*Time read the immutable actor
        # snapshot. A setter made by a preceding behaviour in this tick is
        # only visible to getters after the next world tick.
        if getattr(self,'_actor_snapshot',None) is not None:
            return float(self._actor_snapshot[self.index[sid],field])
        self._sync()
        return float(self._state[self.index[sid], field])

    def snapshot_actors(self):
        self._sync()
        self._actor_snapshot=self._state.copy()

    def snapshot_phases(self, out):
        """Return the pre-freezer snapshot in route reference order, with duplicates."""
        if getattr(self,'_actor_snapshot',None) is None:
            raise RuntimeError('Capture signal state before advancing the scenario')
        self._copy_phases(self._actor_snapshot, out)

    def snapshot_timing(self):
        """Copy phase, red/yellow/green seconds, elapsed seconds and frozen flag.

        The validity mask distinguishes an unbound stop line from a bound
        controller reporting Unknown. Preserve duplicate route references.
        Read the same pre-command frame as snapshot_phases, never the live DLL.
        """
        state = getattr(self, "_actor_snapshot", None)
        if state is None:
            raise RuntimeError("No signal snapshot")
        valid = self._indices >= 0
        rows = np.zeros((len(valid), 6), dtype=np.float32)
        rows[:, 0] = 4  # Unbound, identical phase to _copy_phases.
        rows[valid] = state[self._indices[valid]]
        return rows, valid

    def _copy_phases(self, state, out):
        if self._active_refs is None:
            np.take(state[:,0], self._indices, out=out)
        else:
            out.fill(4)  # DecisionSnapshot.UNKNOWN, including an all-static route.
            active = self._active_refs
            out[active] = state[self._indices[active], 0]

    def snapshot_readout(self):
        """Materialize the full town snapshot only for explicit diagnostics."""
        if getattr(self,'_actor_snapshot',None) is None:
            raise RuntimeError('No signal snapshot')
        return {sid:(int(r[0]),float(r[4]),float(r[1]),float(r[2]),float(r[3]))
                for sid,r in zip(self.ids,self._actor_snapshot)}

    def _set(self, sid, field, value):
        i = -1 if sid is None else self.index[str(sid)]
        if not self.handle or self.dll.ll_set(self.handle, i, field, float(value)):
            raise ValueError("Invalid light operation")
        self._dirty = True
        if field == 0:
            self._current = None

    def bind(self, runtime):
        """Rebind original freezer keys by signal id before the scenario starts."""
        if str(runtime.route_id) != self.route_id or not runtime.initial:
            raise ValueError("Bind before the first tick of the corresponding route")
        host = runtime.world
        lamps = {key:_Lamp(self, key) for key in self.ids}
        indices = {lamp:i for i, lamp in enumerate(host.lamps)}
        bindings = []
        corrected = 0
        for node in runtime.tree.iterate():
            if type(node).__name__ != "TrafficLightFreezer":
                continue
            refs = node._traffic_lights_dict
            command = {indices[l]:phase for l, phase in refs.items()}
            ego_id = None
            if host._ego_freezer and command == host._ego_freezer:
                ego_id = next(str(l.info["id"]) for l, state in refs.items() if state == 2)
            states = {}
            for ref, value in refs.items():
                sid = str(ref.info["id"])
                if sid in self._junction_only:
                    continue
                if sid == ego_id and value != 2:
                    corrected += 1
                    value = 2
                if sid in states and states[sid] != value:
                    raise ValueError(f"Conflicting phases for signal {sid}")
                states[sid] = value
            states = order_commands(self._freezer_nodes,refs,states,self.evidence)
            bindings.append((node, {lamps[sid]:phase for sid, phase in states.items()}))
        for node, mapping in bindings:
            node._traffic_lights_dict = mapping
        self.evidence.update(freezer_nodes=len(bindings), actor_alias_corrections=corrected)

    def freeze(self, value=True, sid=None):
        """No ID freezes all groups. A single signal ID freezes its group."""
        self._set(sid, 5, bool(value))

    def reset(self):
        if not self.handle:
            raise RuntimeError("Light clock closed")
        self.dll.ll_reset(self.handle)
        self._actor_snapshot=None
        self._dirty = True
        self._vehicle_batch = None
        self._dispatched = self._current = {}
        self._keys = {}
        # ll_reset resets the light groups. Never let a new identity reuse
        # a C++ controller that has yet to deliver its final overlap exits.

    def tick(self, dt):
        if not self.handle or not math.isfinite(dt) or dt < 0:
            raise ValueError("Invalid light clock or timestep")
        if dt:
            if self._timer_after_physics:
                if self.dll.ll_tick_physical(self.handle,dt):
                    raise RuntimeError("UE post-physics timer failure")
            else:
                self.dll.ll_tick(self.handle, dt)
            self._actor_snapshot=None
            self._dirty = True
            self._current = None

    def phases(self):
        self._sync()
        return {sid:int(self._state[self.index[sid], 0]) for sid in self._route}

    def readout(self):
        """All registered signal IDs -> (state, elapsed, red, yellow, green)."""
        self._sync()
        return {sid:(int(r[0]), float(r[4]), float(r[1]), float(r[2]), float(r[3]))
                for sid, r in zip(self.ids, self._state)}

    def rows(self):
        self._sync()
        rows = self._rows.copy()
        self._copy_phases(self._state, rows[:,9])
        return rows

    def stop_occupancy(self):
        """Per sign, last dispatched vehicle counts and reference-counted overlaps."""
        if not self.handle:raise RuntimeError("Light clock closed")
        if not self.evidence["conflict_check_boxes"]:return None
        result={}
        buf=(ct.c_int*3)()
        for sid,index in self.stop_ids.items():
            if self.dll.ll_stop_occupancy(self.handle,index,buf):
                raise RuntimeError("Missing stop callback "+sid)
            result[sid]=dict(waiting=buf[0],checking=buf[1],overlaps=buf[2])
        return result

    def trigger_contacts(self):
        """Per-component effects on the last dispatched vehicle batch, on demand.

        Geometry uses world metres and UE pitch/yaw/roll in degrees. A
        placed sign may have no OpenDRIVE identity. An unregistered car
        with no PhysX geometry is reported by fallback_vehicle_ticks.
        """
        if not self.handle:raise RuntimeError("Light clock closed")
        q=self._overlap
        if q is None or self._vehicle_batch is None:return None
        _,_,mask=self._vehicle_batch
        if mask is None:return None
        keys=tuple(self._keys)
        sources={v:k for k,v in self.stop_ids.items()}
        result=[]
        for vehicle,j in zip(*np.nonzero((mask>0)&(mask<255))):
            group=int(q.groups[j])
            result.append(dict(vehicle=int(keys[vehicle]),component=int(j),group=group,
                           role="light" if group>=0 else "stop" if j<q.n_effect else "check",
                           sid=self.ids[group] if group>=0 else sources.get(group),
                           shape=("none","body","wheel","wheel_bone")[int(mask[vehicle,j])],
                           geometry=q.rows[j].tolist()))
        return result

    def stop_timers(self):
        """UE one-shot timer counts and nearest deadlines, by local sign group."""
        if not self.handle:raise RuntimeError("Light clock closed")
        if not hasattr(self.dll,"ll_stop_timers"):return None
        buf=(ct.c_double*4)()
        result={}
        signs=range(-1,-1-self.evidence["stop_callback_count"],-1)
        for group in signs:
            if self.dll.ll_stop_timers(self.handle,group,buf):
                raise RuntimeError("Invalid stop timer group")
            if buf[1] or buf[2]:
                result[group]=dict(world_s=buf[0],active=int(buf[1]),pending=int(buf[2]),
                                   next_s=buf[3] if buf[3]>=0 else None)
        return result

    def vehicles(self, rows):
        """Full batch (key, x,y,z,yaw, half-length,width,height[, pitch,roll])."""
        rows = list(rows)
        width=len(rows[0])-1 if rows else 7
        if width!=7 and not (width==9 and self.tilted_vehicles):
            raise ValueError("Unsupported vehicle geometry")
        current = {}
        for row in rows:
            key = row[0]
            if key in current or len(row)!=width+1:
                raise ValueError("Expected unique keys with consistent geometry")
            if key not in self._keys:
                self._counter += 1
                if self._counter > 2**31-1:
                    raise OverflowError("Vehicle id range exceeded")
                self._keys[key] = self._counter
            current[key] = self._keys[key]
        ids = np.fromiter(current.values(), np.int32)
        data = np.array([r[1:] for r in rows], np.float64).reshape(-1, width)
        if not np.isfinite(data).all() or np.any(data[:,4:7] < 0):
            raise ValueError("Invalid vehicle geometry")
        overlap=getattr(self,"_overlap",None)
        mask=overlap(current) if overlap is not None else None
        if overlap is not None:
            self.evidence["fallback_vehicle_ticks"]=overlap.missing
        states = self._vehicle_read(current, ids, data, mask)
        self._keys = current
        self._vehicle_batch = (ids, data, mask)
        self._dispatched = self._current = states
        return states.copy()

    def _vehicle_read(self, keys, ids, data, mask=None):
        out = np.empty((len(ids), 2), np.int32)
        if mask is not None:
            if (data.shape[1]!=9 or mask.dtype!=np.uint8 or not mask.flags.c_contiguous
                    or mask.ndim!=2 or len(mask)!=len(ids)):
                raise ValueError("Invalid per-vehicle overlap mask")
            call=self.dll.ll_vehicles_mask
            args=(mask.shape[1],mask.ctypes.data)
        else:
            call=self.dll.ll_vehicles_3d if data.shape[1]==9 else self.dll.ll_vehicles
            args=()
        if not self.handle or call(self.handle,len(ids),ids.ctypes.data,data.ctypes.data,out.ctypes.data,*args):
            raise RuntimeError("Vehicle trigger dispatch failed")
        return {k:(bool(i>=0), int(state), self.ids[i] if i>=0 else None)
                for k, (i, state) in zip(keys, out)}

    def vehicle_states(self, *, at_dispatch=False):
        """Read (at_light, phase, OpenDRIVE sid or None) for the last full batch.

        BenchWorld uses key 0 for ego and positive background actor IDs.
        at_dispatch preserves the observation used by TM before tree updates.
        """
        if not self.handle:
            raise RuntimeError("Light clock closed")
        if at_dispatch or self._vehicle_batch is None:
            return self._dispatched.copy()
        if self._current is None:
            # A freezer may have changed the AI controller after TM ran.
            # Identical IDs and boxes do not generate any enter/leave events.
            # Read controller state rather than inferring it from a pole when
            # multiple trigger volumes overlap.
            self._current = self._vehicle_read(self._keys, *self._vehicle_batch)
        return self._current.copy()

    def close(self):
        if getattr(self,"_overlap",None) is not None:
            self._overlap.close()
        self._destroy()
        self.handle = None
