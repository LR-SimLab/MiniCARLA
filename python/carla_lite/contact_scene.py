"""Read-only geometry for replay and independent dynamics with a CARLA semantic stream."""
from pathlib import Path
import hashlib
import json
import numpy as np
from .scene_geometry import SceneGeometry, ego_box, select_boxes


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contact_scene(route, export, profile, survey=None, radius=12.):
    """Select a corridor of 3D static solids, with optional surveyed posts and curbs.

    Surveyed lamp shafts replace their approximate pivots, never the whole overhead assembly.
    Returns environment kwargs and source-row metadata, indexed by the collision diagnostics.
    """
    export=Path(export)
    scene=SceneGeometry(export)
    boxes,rows=scene.select(route,radius)
    labels=[dict(row=int(i),id=scene.objects[i]['id'],name=scene.objects[i]['name'],
                 source=str(scene.audit[i])) for i in rows]
    edges=np.empty((0,7),np.float32)
    curb_labels=[]
    if survey is not None:
        survey=Path(survey)
        report=json.loads((survey/'report.json').read_text(encoding='utf-8-sig'))
        if (report['xodr_sha256']!=scene.world['xodr_sha256'] or
            any(_digest(export/file)!=digest for file,digest in report['scene_sha256'].items())):
            raise ValueError("Static objects changed since survey")
        for key in ('solids','curbs'):
            tab=np.load(survey/(key+'.npy'),allow_pickle=False)
            expected=np.asarray([obj['box'] for obj in report[key]],np.float32).reshape(-1,7)
            if not np.array_equal(tab,expected):
                raise ValueError("Survey geometry and metadata disagree")
            ids=select_boxes(route,tab,radius)
            updates=[dict(**report[key][j]['parent'],source="cast_ray") for j in ids]
            if key=='curbs':
                edges,curb_labels=tab[ids],updates
            else:
                keep=~np.isin(rows,[item["row"] for item in updates])
                boxes=np.concatenate((boxes[keep],tab[ids]))
                labels=[label for label,retain in zip(labels,keep) if retain]+updates
    return (dict(static_boxes=boxes,curb_boxes=edges,ego_box=ego_box(profile)),
            dict(static=labels,curb=curb_labels))
