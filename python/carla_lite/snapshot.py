"""Offline projection of a server export onto a single 1 m environment route."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .maps import load_map

# Only classes with a plausible solid obstruction. Dynamic objects, lane paint, road,
# sidewalks, foliage, pole-mounted signs, road decks and ambiguous classes are excluded.
SOLID = frozenset(("Static","Car","Truck","Bus","GuardRail","Walls","Fences","Poles","Barrier"))


class Snapshot:
    """Load one immutable export for reuse across route projections at setup time."""
    def __init__(self, directory, *, verify_map=True):
        path = Path(directory)
        self.world = json.loads((path/"world.json").read_text(encoding="utf8"))
        self.town = self.world["town"]
        if verify_map and load_map(self.town).meta["xodr_sha256"] != self.world["xodr_sha256"]:
            raise ValueError(f"Snapshot and cached XODR differ for {self.town}")
        self.boxes = np.load(path/"boxes.npy", mmap_mode="r", allow_pickle=False)
        if self.boxes.shape != (self.world["bounding_boxes"],9):
            raise ValueError("Snapshot bounding-box shape mismatch")
        self.objects = []
        with (path/"objects.jsonl").open(encoding="utf8") as f:
            for line in f:
                record = json.loads(line)
                if record["row"] != len(self.objects):
                    raise ValueError("Object rows do not match bounding boxes")
                self.objects.append(record)
        if len(self.objects) != len(self.boxes):
            raise ValueError("Missing object labels")
        self.eligible = np.array([item["label"] in SOLID for item in self.objects],dtype=bool)

    def project(self, route, *, lights=True, obstacles=True, shoulder=.35, max_heading_deg=8.):
        """Return a JSON scenario and an audit. Never infer an actual live signal phase."""
        r = np.asarray(route,dtype=np.float64)
        if r.ndim!=2 or r.shape[1] not in (6,9) or len(r)<2 or not np.isfinite(r).all() or np.any(r[:,4]<=0):
            raise ValueError("Expected finite route [P>=2,6 or 9] with positive widths")
        if not (0<=shoulder<=5. and 0<=max_heading_deg<=30.):
            raise ValueError("Shoulder or heading threshold out of range")
        spacing = np.linalg.norm(np.diff(r[:,:3],axis=0),axis=1)
        if (spacing>1.15).any() or (spacing<1e-5).any():
            raise ValueError("Expected a continuous 1 m route")
        events, accepted = [], []
        rejected = Counter()
        examples = {}
        def reject(reason, ident):
            rejected[reason] += 1
            ids=examples.setdefault(reason,[])
            if len(ids)<5:
                ids.append(ident)

        # Reconstruct exactly the tangent frame used by cuda/world.cu. A full segment
        # projection in a curved lane would introduce an offset from that frame.
        forward = np.column_stack((np.cos(r[:,3]),np.sin(r[:,3])))
        right = np.column_stack((-forward[:,1],forward[:,0]))
        def project_center(pos):
            d = pos-r[:,:3]
            j = int(np.argmin(np.einsum("ij,ij->i",d,d)))
            ds, offset = float(d[j,:2]@forward[j]),float(d[j,:2]@right[j])
            if abs(ds) > .65 or not (0 <= j+ds <= len(r)-1):
                return None
            if abs(ds)>=.5:
                # More than one nearest sample can occur on curves. Check the actual
                # reconstruction rather than silently snapping to another road deck.
                k = int(j+ds+.5)
                p = r[k,:2]+(j+ds-k)*forward[k]+offset*right[k]
                if np.linalg.norm(p-pos[:2])>.12:
                    return None
                j,ds = k,j+ds-k
            z = r[j,2]+(math.sin(r[j,8])*ds if r.shape[1]==9 else 0.)
            return j,j+ds,offset,float(z)

        if lights:
            for light in self.world["lights"]:
                for stop in light["stops"]:
                    left,right_pt = (np.asarray(stop[k],dtype=float) for k in ("left","right"))
                    if left.shape!=(3,) or right_pt.shape!=(3,) or not np.isfinite([left,right_pt]).all():
                        reject("invalid_line",light["actor"])
                        continue
                    center = (left+right_pt)*.5
                    proj = project_center(center)
                    if proj is None:
                        reject("outside_signal",light["actor"])
                        continue
                    j,s,offset,z=proj
                    axis=right_pt[:2]-left[:2]
                    span=float(np.linalg.norm(axis))
                    if not (1.5<=span<=7.) or abs(center[2]-z)>.75:
                        reject("line_height_or_width",light["actor"])
                        continue
                    if axis@right[j] < span*math.cos(math.radians(15)) or abs(offset)>.35*min(span,r[j,4]):
                        reject("other_approach",light["actor"])
                        continue
                    if any(e["kind"]=="light" and abs(e["spawn_s"]-s)<.4 for e in events):
                        reject("duplicate_line",light["actor"])
                        continue
                    events.append(dict(kind="light",spawn_s=s,offset=offset,half_width=span*.5,
                                       half_length=.15,behavior="static"))
                    accepted.append(dict(signal=light["signal"],actor=light["actor"],road=stop["road"],
                                         lane=stop["lane"],snapshot_state=light["state"],
                                         cycle_s=light["cycle_s"],snapshot_elapsed=light["elapsed"]))
        if obstacles:
            max_dist=float(r[:,4].max()*.5+shoulder+6.)
            lo,hi=r[:,:2].min(0)-max_dist,r[:,:2].max(0)+max_dist
            close = ((self.boxes[:,:2]>=lo)&(self.boxes[:,:2]<=hi)).all(axis=1)
            rejected["excluded_label"]=int((~self.eligible).sum())
            rejected["outside_bounds"]=int((self.eligible&~close).sum())
            for row in np.flatnonzero(self.eligible&close):
                obj=self.objects[row]
                box=self.boxes[row].astype(float)
                ident=obj["id"]
                x,y,z,hx,hy,hz,pitch,yaw,roll=box
                if (not np.isfinite(box).all() or min(hx,hy)<.04 or max(hx,hy)>5.5 or
                        hz<.15 or hz>4.5 or max(abs(roll),abs(pitch))>math.radians(8) or
                        min(hx,hy)>1.75):
                    reject("uncertain_box",ident)
                    continue
                # Lamp assemblies span the carriageway overhead. A single box cannot
                # distinguish the pole from its horizontal arm.
                if obj["label"]=="Poles" and max(hx,hy)>.35:
                    reject("lamp_arm_or_wide_pole",ident)
                    continue
                center=box[:3].copy()
                center[2]-=hz
                proj=project_center(center)
                if proj is None:
                    reject("outside_tangent",ident)
                    continue
                j,s,offset,road_z=proj
                if not (-.5<=center[2]-road_z<=.45 and z+hz-road_z>=.45):
                    reject("floating_or_other_deck",ident)
                    continue
                angle=yaw-r[j,3]
                if abs(math.remainder(angle,math.pi/2))>math.radians(max_heading_deg):
                    reject("oblique_box",ident)
                    continue
                c,sn=abs(math.cos(angle)),abs(math.sin(angle))
                half_length,half_width=hx*c+hy*sn,hx*sn+hy*c
                # Reject skinny oblique footprints that would inflate into large blockers.
                if half_length*half_width>1.6*hx*hy:
                    reject("excess_envelope",ident)
                    continue
                if abs(offset)-half_width>r[j,4]*.5+shoulder:
                    reject("outside_lane",ident)
                    continue
                if s<half_length+2.5 and abs(offset)<half_width+1.:
                    reject("overlaps_spawn",ident)
                    continue
                events.append(dict(kind="obstacle",spawn_s=s,offset=offset,half_length=float(half_length),
                                   half_width=float(half_width),behavior="static"))
                accepted.append(dict(row=int(row),id=ident,label=obj["label"],name=obj["name"]))
        audit=dict(town=self.town,frames=self.world["frames"],xodr_sha256=self.world["xodr_sha256"],
                   route_sha256=hashlib.sha256(r.astype("<f4").tobytes()).hexdigest(),accepted=accepted,
                   rejected=dict(rejected),rejected_examples=examples,shoulder_m=shoulder,
                   max_heading_deg=max_heading_deg,phase_model="runtime synthetic cycle, not snapshot phase")
        return {"events":events},audit


def project_snapshot(directory, route, **options):
    return Snapshot(directory).project(route,**options)
