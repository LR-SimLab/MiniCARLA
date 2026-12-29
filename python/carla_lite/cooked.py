"""UE-free cooked corridor loader. Never reads a CARLA trace or ego trajectory."""
from pathlib import Path
import hashlib
import json
import numpy as np

MKZ_FILTER_SHA256="781eb52c7b7d05097f55754017fb627c5e48c9b348df47a1671388fa14699ed5"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def _check_faces(vertices, triangles):
    # Native-only callers do not expand vertices[triangles]. Keep checking
    # the indices even when UE's cooked streams replace the flattened road.
    if (vertices.ndim!=2 or vertices.shape[1]!=3 or
            triangles.ndim!=2 or triangles.shape[1]!=3 or triangles.dtype.kind not in 'iu' or
            (triangles.size and (triangles.min()<0 or triangles.max()>=len(vertices)))):
        raise ValueError("Invalid cooked triangle indices or dimensions")


def load_scene(folder, *, suspension_sweep=False, include_gpu=True):
    """Return (GPU terrain, SDK inputs, metadata). Omit GPU terrain with include_gpu=False."""
    folder=Path(folder)
    meta=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    if meta.get('format')!=1 or set(meta['files'])!={'scene.npz','vehicle.json'}:
        raise ValueError("Unexpected physics bundle")
    for k,v in meta['files'].items():
        if digest(folder/k)!=v:
            raise ValueError("Physics bundle file changed: "+k)
    with np.load(folder/'scene.npz',allow_pickle=False) as archive:
        data={k:archive[k] for k in archive.files}
    body=data['chassis_stream'].tobytes()
    if not body.startswith(b'NXS\x01CVXM') or hashlib.sha256(body).hexdigest()!=meta['chassis']['sha256']:
        raise ValueError("Chassis stream identity mismatch")
    verts=data['vertices']
    tri=data['triangles']
    bounds=data['bounds']
    road_count=len(tri)
    poles=[]
    parts=[]
    # A second sidewalk in the north of the patch uses a convex body
    # rather than BoxElems. Keep its original hull faces as a drivable mesh.
    for j,item in enumerate(meta['hulls']):
        vertices=data['hull_'+str(j)]
        if item['semantic']=='pole':
            poles.append(vertices)
            continue
        if item['semantic']!='sidewalk':
            raise ValueError("Unclassified convex instance")
        parts.append(dict(first_face=len(tri),asset=item['asset'],offset=item['offset']))
        indices=data['hull_faces_'+str(j)]
        tri=np.vstack([tri,indices+len(verts)])
        verts=np.vstack([verts,vertices])
    native=meta.get("b2d",{}).get("scope")=="native_corridor"
    if (not poles and not native) or not road_count or road_count!=sum(r['triangles'] for r in meta['mesh']):
        raise ValueError("Incomplete patch")
    sdk=dict(vertices=verts,triangles=tri,curb_boxes=data['curb_boxes'],static_boxes=data['static_boxes'],
             static_hulls=poles,chassis_stream=body,replace_ground_xy=bounds,wheel_contacts=False,
             use_cooked_mass=True,com_nudge_m=data['com_nudge_m'],wheel_centers_m=data['wheel_centers_m'],ue_settings=True)
    if suspension_sweep:
        stream=data['wheel_stream'].tobytes()
        if hashlib.sha256(stream).hexdigest()!=meta['wheel']['sha256']:
            raise ValueError("Wheel stream identity mismatch")
        sdk['sweep_stream']=stream
    _check_faces(verts,tri)
    terrain_bounds=bounds[[0,2,1,3]]
    gpu=None
    if include_gpu:
        gpu=dict(terrain_triangles=verts[tri],terrain_boxes=data['curb_boxes'],
                 terrain_bounds=terrain_bounds,terrain_wheel_edges=False)
    cfg=dict(asset_manifest=digest(folder/'manifest.json'),sha256=meta['files'],bounds_xyxy=bounds.tolist(),
             counts=dict(road_faces=road_count,drivable_faces=len(tri),curb=len(data['curb_boxes']),
                         planter=len(data['static_boxes']),pole_hulls=len(poles)),
             sdk_rigid_wheels=False,sdk_static_order=['planter'],cuda_disk_edges=False,
             cuda_support_order=['curb','road_faces','sidewalk_hull_faces'],sdk_mesh=parts,
             sdk_wheel_contacts='convex suspension sweep' if suspension_sweep else 'suspension raycasts',physics=meta['physics'])
    if "calibration" in meta:
        if suspension_sweep:
            raise ValueError("Measured MKZ configuration uses suspension raycasts")
        qv,qt=data["query_vertices"],data["query_triangles"]
        if len(qt)!=sum(p["faces"] for p in meta["suspension_queries"]):
            raise ValueError("Incomplete scene query geometry")
        sdk.update(query_mesh=(qv,qt) if len(qt) else None,vehicle_calibration=meta["calibration"],spawn=meta.get("spawn"))
        # The measured bundle includes the actual road beyond the older clip
        # rectangle. A second route plane would catch the roof on landing.
        sdk.update(mesh_only=True,replace_ground_xy=None)
        fp=folder/"filters.json"
        raw=fp.read_text(encoding="utf8")
        if hashlib.sha256(raw.encode("utf8")).hexdigest()!=MKZ_FILTER_SHA256:
            raise ValueError("Measured UE filter package changed")
        filters=json.loads(raw)
        if filters["diagnostic_sha256"]!=meta["diagnostic_sha256"]:
            raise ValueError("Filter and vehicle recordings differ")
        sdk["ue_filters"]=filters["filters"]
        cfg.update(ue_filter_sha256=MKZ_FILTER_SHA256,ue_filter_scope=filters["scope"])
        cfg.update(query_first_face=len(tri),measured_vehicle=True,sdk_auxiliary_plane=False)
        cfg["counts"]["query_only_faces"]=len(qt)
        _check_faces(qv,qt)
        if include_gpu:
            gpu["terrain_triangles"]=np.vstack([gpu["terrain_triangles"],qv[qt]])
    return gpu,sdk,cfg
