"""Route-local CARLA semantic data shared by all physics instances on a route.

Baking reads original LibCarla samples, XML planner traces and UE collision
streams. No online simulator, image, trajectory, actor command or light phase
is consumed. Missing data is recorded in provenance and validity bits.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np

from .b2d_map_assets import ROOT, load_route_assets
from .atlas import _ranges, _padding
from . import decision_static

# These bits are packed in integer words, not float raster values.
BITS = ("road","sidewalk","bike_lane","shoulder","parking","median","crosswalk",
        "junction","change_left","change_right","marking","solid","broken","yellow","curb",
        "stop","yield","speed_sign","obstacle","vegetation","pole","fence","building",
        "wall","query_only","other_strip","light_reference")
BIT = {label:1<<i for i,label in enumerate(BITS)}
EXTRA = {"Sidewalk":"sidewalk", "Biking":"bike_lane", "Parking":"parking",
         "Shoulder":"shoulder", "Median":"median", "Curb":"curb"}
LABEL = {"Vegetation":"vegetation", "Poles":"pole", "Fences":"fence",
         "Buildings":"building", "Walls":"wall"}
SIGNS = {"206":"stop","205":"yield","274":"speed_sign"}
LANE_FIELDS = ("x","y","z","yaw","width","limit_mps","pitch","change","s","mu","mu_valid",
               "speed_valid","road_id","section_id","lane_id","junction_id",
               "left_type","left_color","left_width","right_type","right_color","right_width",
               "sample","reserved")
ROUTE_FIELDS = ("x","y","z","yaw","width","limit_mps","pitch","command","road_id",
                "section_id","lane_id","junction_id","distance","change","speed_valid","sample")


def _patches(points, before, after, pitch, bits):
    v=np.zeros((len(points),17),np.float32)
    v[:,:3]=points[:,:3]
    v[:,3]=np.cos(points[:,3])
    v[:,4]=np.sin(points[:,3])
    v[:,5]=before
    v[:,6]=after
    v[:,7]=points[:,4]*.5
    v[:,8]=np.tan(pitch)
    v[:,9]=bits
    v[:,10]=-1
    return v


def _lengths(pts,ids,bounds,step):
    prev=np.maximum(ids-1,bounds[:,0])
    nxt=np.minimum(ids+1,bounds[:,1]-1)
    lengths=[]
    for j in (prev,nxt):
        d=np.linalg.norm(pts[j,:3]-pts[ids,:3],axis=1)
        # Terminal samples need to cover the remaining fractional step, but
        # must never stretch to the next, unrelated lane section.
        lengths.append(np.where(ids==j,step*.8,np.minimum(d*.5,step*2))+.10)
    return lengths


def _driving(cache, lo, hi, builder):
    pad=_padding(cache)
    tile=cache.tile_size[:2]
    t=cache.tiles
    take=(((t[:,:2]+1)*tile>=lo-pad)&(t[:,:2]*tile<hi+pad)).all(1)
    runs=t[take,3:5]
    owner,offset=_ranges(runs[:,1]-runs[:,0])
    ids=cache.indices[runs[owner,0]+offset]
    p=cache.points[ids]
    ids=np.sort(ids[(p[:,4]>0)&(p[:,:2]>=lo-pad).all(1)&(p[:,:2]<=hi+pad).all(1)])
    p=cache.points[ids]
    a=cache.attrs[ids]
    sections=cache.sections[np.searchsorted(cache.sections[:,5],ids,side="right")]
    back,front=_lengths(cache.points,ids,sections[:,4:6],cache.meta["step"])
    flags=BIT["road"]+(sections[:,3]>=0)*BIT["junction"]
    change=a[:,1].astype(np.int32)
    flags+=((change&2)!=0)*BIT["change_left"]+((change&1)!=0)*BIT["change_right"]
    patches=_patches(p,back,front,p[:,8],flags)
    patches[:,10]=np.arange(len(ids))
    patches[:,11:]=cache.markings[ids]
    builder.patches(patches)
    lanes=np.zeros((len(ids),len(LANE_FIELDS)),np.float32)
    lanes[:,:5]=p[:,:5]
    lanes[:,5]=np.where(a[:,3]>0,p[:,5],0.)
    lanes[:,6]=p[:,8]
    lanes[:,7:9]=a[:,[1,0]]
    lanes[:,9]=np.nan_to_num(a[:,2])
    lanes[:,10]=np.isfinite(a[:,2])
    lanes[:,11]=a[:,3]
    lanes[:,12:16]=sections[:,:4]
    lanes[:,16:22]=cache.markings[ids]
    lanes[:,22]=ids
    return lanes


def _strips(town,lo,hi,builder):
    points=town.extra
    if not len(points):return 0
    pad=float(points[:,4].max())*.5+5
    ids=np.flatnonzero((points[:,4]>0)&(points[:,:2]>=lo-pad).all(1)&(points[:,:2]<=hi+pad).all(1))
    if not len(ids):return 0
    ranges=sorted((*r["sample_range"],BIT[EXTRA.get(r["kind"],"other_strip")])
                  for r in town.lanes.values() if "sample_range" in r and
                  r["sample_range"][1]>r["sample_range"][0])
    rows=np.asarray(ranges,np.int64)
    own=rows[np.searchsorted(rows[:,1],ids,side="right")]
    if (ids<own[:,0]).any():raise ValueError("Gaps in additional lane metadata")
    back,front=_lengths(points,ids,own[:,:2],2.)
    p=points[ids]
    builder.patches(_patches(p,back,front,p[:,5],own[:,2]))
    return len(ids)


def _crosswalks(points,lo,hi,builder):
    # LibCarla GetAllCrosswalkZones returns a concatenation of closed
    # polygons, including non-rectangular crossings. Triangulate by ears.
    start=count=0
    triangles=[]
    while start<len(points):
        j=start+1
        while j<len(points) and not np.array_equal(points[start],points[j]):
            j+=1
        if j>=len(points) or j-start<3:
            raise ValueError("Open CARLA crosswalk zone")
        poly=points[start:j].astype(np.float64)
        start=j+1
        if (poly[:,:2].max(0)<lo).any() or (poly[:,:2].min(0)>hi).any():continue
        count+=1
        def edge(a,b,p):
            return (b[0]-a[0])*(p[...,1]-a[1])-(b[1]-a[1])*(p[...,0]-a[0])
        if sum(edge(poly[0],s,t) for s,t in zip(poly,poly[1:]))<0: poly=poly[::-1]
        while len(poly)>=3:
            for k in range(len(poly)):
                v=np.roll(poly,-k,axis=0)
                a,b,c=v[:3]
                if edge(a,b,c)<=0:continue
                inner=v[3:]
                if np.any((edge(a,b,inner)>0)&(edge(b,c,inner)>0)&(edge(c,a,inner)>0)):continue
                triangles.append([*a,*b,*c,BIT["crosswalk"]])
                poly=np.delete(v,1,0)
                break
            else:
                # Degenerate collinear remainder has no surface.
                if abs(sum(edge(poly[0],s,t) for s,t in zip(poly,poly[1:])))>1.e-6:
                    raise ValueError("Invalid crosswalk contour")
                break
    if triangles:builder.triangles(np.asarray(triangles,np.float32))
    return count


def _references(town,lo,hi,builder,cell=.25):
    rows=[]
    for layer in ("lights","signs"):
        for r in town.controls[layer]:
            flag="light_reference" if layer=="lights" else SIGNS.get(str(r["kind"]))
            if flag is None:continue
            x,y,z=r["stop_xyz"]
            if not (lo[0]-6<=x<=hi[0]+6 and lo[1]-6<=y<=hi[1]+6):continue
            # Cover at least the cell containing the stop reference even
            # when a coarse grid straddles a narrow stop line.
            rows.append((x,y,z,r["stop_yaw"],2*r["half_width"],max(.3,cell/math.sqrt(2)),BIT[flag]))
    signs=len(rows)
    for obj in town.objects:
        attrs=obj["attrs"]
        if attrs.get("type")!="parking":continue
        x,y,z=obj["xyz"]
        if not (lo[0]-10<=x<=hi[0]+10 and lo[1]-10<=y<=hi[1]+10):continue
        w,l=float(attrs.get("width",0)),float(attrs.get("length",0))
        if w>0 and l>0:rows.append((x,y,z,obj["yaw"],w,l*.5,BIT["parking"]))
    p=np.asarray(rows,np.float32).reshape(-1,7)
    builder.patches(_patches(p,p[:,5],p[:,5],0,p[:,6]))
    return signs,len(rows)-signs


def _solids(assets,lo,hi,builder):
    n=simulation=queries=faces=0
    errors={}
    bound=0.
    for s,xyz,tri in decision_static.geometry(assets):
        n+=1
        if "geometry_error" in s:
            errors[s["index"]]=s["geometry_error"]
            continue
        bound=max(bound,s.get("tessellation_error_m",0.))
        if s["simulation"]:
            simulation+=1
            tag=BIT["obstacle"]|BIT.get(LABEL.get(s["label"]),0)
        else:
            queries+=1
            tag=BIT["query_only"]
        if (xyz[:,:2].max(0)<lo).any() or (xyz[:,:2].min(0)>hi).any():continue
        rows=np.empty((len(tri),10),np.float32)
        rows[:,:9]=xyz[tri].reshape(-1,9)
        rows[:,9]=tag
        builder.triangles(rows)
        faces+=len(tri)
    return dict(overlay_shapes=n,solid_shapes=simulation,query_only_shapes=queries,
                faces_in_crop=faces,overlay_errors=errors,capsule_error_bound_m=bound,
                overlay_present=bool(n and not errors))


def _surfaces(assets,lo,hi,builder):
    """Supplement OpenDRIVE with UE geometry, including multiple levels at one XY."""
    counts = dict(sidewalk=0,curb=0,marking=0,pole=0)
    layers = dict.fromkeys(("base","suspension",*decision_static.SURFACE_LAYERS),0)
    faces = 0
    for layer,name,shape,xyz,tri in decision_static.surface_geometry(assets):
        if tri.ndim!=2 or tri.shape[1]!=3 or not len(tri) or tri.min()<0 or tri.max()>=len(xyz):
            raise ValueError("Invalid cooked surface indices")
        tag = BIT[name]
        if name=="curb":tag |= BIT["sidewalk"]
        if name=="pole":tag |= BIT["obstacle"] if shape.get("simulation",True) else BIT["query_only"]
        # Native tiles can extend kilometres outside our crop. Keep faces
        # that span the crop even when all three vertices lie outside it.
        if (xyz[:,:2].max(0)<lo).any() or (xyz[:,:2].min(0)>hi).any():continue
        before = faces
        for j in range(0,len(tri),32768):
            p = xyz[tri[j:j+32768]]
            mask = np.ones(len(p),bool)
            for axis in (0,1):
                a,b,c = p[:,:,axis].T
                mask &= (np.maximum(np.maximum(a,b),c)>=lo[axis]) & (np.minimum(np.minimum(a,b),c)<=hi[axis])
            n = int(mask.sum())
            if not n:continue
            rows = np.empty((n,10),np.float32)
            rows[:,:9] = p[mask].reshape(n,9)
            rows[:,9] = tag
            builder.triangles(rows)
            faces += n
        if faces>before:
            counts[name] += 1
            layers[layer] += 1
    return dict(surface_shapes=counts,surface_layers=layers,surface_candidate_faces=faces)


def _path(a,town):
    trace=np.zeros((len(a.route),len(ROUTE_FIELDS)),np.float32)
    attr=town.cache.attrs[a.sample]
    trace[:,:5]=a.route[:,:5]
    trace[:,5]=np.where(attr[:,3]>0,a.route[:,5],0.)
    trace[:,6]=a.route[:,8]
    trace[:,7]=a.command
    trace[:,8:12]=a.lanes
    trace[1:,12]=np.cumsum(np.linalg.norm(np.diff(a.route[:,:3],axis=0),axis=1),dtype=np.float64)
    trace[:,13]=attr[:,1]
    trace[:,14]=attr[:,3]
    trace[:,15]=a.sample
    return trace


def _navigation(path,builder):
    """Negative references identify actual GRP segments, including tight turns."""
    d=np.diff(path[:,:3],axis=0)
    lengths=np.linalg.norm(d[:,:2],axis=1)
    nodes=path[:-1,:5].copy()
    nodes[:,3]=np.arctan2(d[:,1],d[:,0])
    nodes[:,4]=1.4
    v=_patches(nodes,.10,lengths+.10,np.arctan2(d[:,2],lengths),0)
    v[:,10]=-2-np.arange(len(nodes))
    builder.patches(v[lengths>1.e-4])


@dataclass(frozen=True)
class RouteMap:
    rid:str
    town:str
    origin:tuple
    size:tuple
    cell:float
    starts:np.ndarray
    spans:np.ndarray
    lanes:np.ndarray
    path:np.ndarray
    evidence:dict

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.starts,self.spans,self.lanes,self.path))

    def layers_at(self,x,y):
        """Inspect every height at this XY. Returns (low,high,names,local lane row)."""
        i,j=math.floor(x/self.cell)-self.origin[0],math.floor(y/self.cell)-self.origin[1]
        w,h=self.size
        if not 0<=i<w or not 0<=j<h:raise LookupError("Point outside route crop")
        start,end=self.starts[j*w+i:j*w+i+2]
        return [(float(s.view(np.float32)[0]),float(s.view(np.float32)[1]),
                 tuple(k for k,b in BIT.items() if s[2]&b),int(s[3])) for s in self.spans[start:end]]


def bake(route_id, *, margin=56., cell=.25):
    """Produce a geometry-only, read-only map with no per-episode state."""
    from ._decision import Atlas
    if not (0<margin<=512 and .05<=cell<=1): raise ValueError("Invalid map margin or cell")
    a=load_route_assets(route_id)
    town=a.map
    begin=np.floor((a.route[:,:2].min(0).astype(float)-margin)/cell).astype(int)
    end=np.ceil((a.route[:,:2].max(0).astype(float)+margin)/cell).astype(int)+1
    w,h=map(int,end-begin)
    lo,hi=begin*cell,end*cell
    builder=Atlas(w,h,*lo,float(cell))
    lanes=_driving(town.cache,lo,hi,builder)
    strips=_strips(town,lo,hi,builder)
    cross=_crosswalks(town.cache.crosswalks,lo,hi,builder)
    # Town01/02 ship named semantic zones in their cooked level. Keep
    # these distinct from lane paint and LibCarla's OpenDRIVE API.
    from .decision_crosswalk_zones import polygons
    zones=polygons(a.town) if not len(town.cache.crosswalks) else ()
    extra_cross=(_crosswalks(np.asarray(zones,np.float64).reshape(-1,3),lo,hi,builder)
                 if zones else 0)
    refs,parking=_references(town,lo,hi,builder,cell)
    overlay=_solids(a,lo,hi,builder)
    overlay["verified_no_tile_props"]=False
    overlay["neighbor_gutter_min_m"]=None
    if not (ROOT/"overlays"/(str(a.id)+".json")).exists() and a.cooked_folder:
        from .decision_overlay_coverage import verified_empty,neighbor_distance
        file=a.cooked_folder/"manifest.json"
        if file.is_file():
            proof=verified_empty(a.id,a.town,hashlib.sha256(file.read_bytes()).hexdigest())
            overlay["verified_no_tile_props"]=proof is not None
            overlay["neighbor_gutter_min_m"]=neighbor_distance(proof)
    surfaces=_surfaces(a,lo,hi,builder)
    path=_path(a,town)
    _navigation(path,builder)
    starts,spans=builder.finalize()
    for v in (starts,spans,lanes,path):v.setflags(write=False)
    info=dict(id=a.id,town=a.town,xodr_sha256=a.summary["xodr_sha256"],
              route_sha256=hashlib.sha256(a.route.tobytes()).hexdigest(),
              route_points=len(path),speed_fallback=int(np.sum(path[:,14]==0)),
              lanes=len(lanes),extra_samples=strips,parking_objects=parking,sign_refs=refs,
              crosswalks=cross+extra_cross,town_crosswalk_data=bool(len(town.cache.crosswalks) or zones),
              xodr_crosswalks=cross,cooked_crosswalk_zones=extra_cross,
              crosswalk_source=("LibCarla" if len(town.cache.crosswalks) else "UE level" if zones else None),
              signals=len(a.anchors["lights"]),tm_graph=(town.path/"tm_graph.npy").is_file(),
              junction_handoff=(ROOT/"junction_handoff"/(a.id+".json.gz")).is_file(),**overlay,**surfaces)
    return RouteMap(a.id,a.town,tuple(map(int,begin)),(w,h),float(cell),starts,spans,lanes,path,info)
