"""Pack a read-only local multilayer lane atlas for one upload before simulation."""
from __future__ import annotations

from functools import lru_cache
import numpy as np

from .maps import load_map

TILE_SIZE = 4.
HEADER = 6
STRIDE = 10
LIMIT = 1 << 24


def _ranges(counts):
    """Expand variable-size runs into owner rows and local offsets, without Python iteration."""
    ends = np.cumsum(counts, dtype=np.int64)
    length = int(ends[-1]) if len(ends) else 0
    if length >= LIMIT:
        raise ValueError("Atlas references exceed float32 index precision. Shorten the route.")
    owners = np.repeat(np.arange(len(counts)), counts)
    offsets = np.arange(length) - np.repeat(ends-counts, counts)
    return owners, offsets


@lru_cache(maxsize=16)
def _padding(m):
    # One reduction per mmap. An outer lane can be wider than the route lane.
    width = float(np.max(m.points[:,4]))
    return width*.5 + 2*m.meta["step"] + .5


def _local_points(m, origin, hi):
    # Inspect XY only: several Z tiles at this location can all contain roads.
    source = m.tiles
    coarse = m.tile_size[:2]
    pad = _padding(m)
    select = ((source[:,:2]+1)*coarse >= origin-pad).all(1) & (source[:,:2]*coarse <= hi+pad).all(1)
    runs = source[select,3:5]
    owner,local = _ranges(runs[:,1]-runs[:,0])
    ids = m.indices[runs[owner,0]+local]
    pt = m.points[ids]
    widths = pt[:,4]
    keep = (widths>0) & (pt[:,:2]>=origin-pad).all(1) & (pt[:,:2]<=hi+pad).all(1)
    ids,pt = ids[keep],pt[keep]
    # Compute coverage along the driving direction from actual spacing. Do not
    # measure the gap across a lane-section break or across unrelated decks.
    ends = m.sections[np.searchsorted(m.sections[:,5],ids,side="right"),4:6]
    prev = np.maximum(ids-1,ends[:,0])
    nxt = np.minimum(ids+1,ends[:,1]-1)
    before = np.linalg.norm(m.points[prev,:3]-pt[:,:3],axis=1)
    after = np.linalg.norm(m.points[nxt,:3]-pt[:,:3],axis=1)
    step = m.meta["step"]
    # Endpoints may omit the remainder of a complete sample before the next section.
    spacing = np.maximum(before,after)
    spacing = np.where((prev==ids)|(nxt==ids),np.maximum(spacing,1.6*step),spacing)
    half_length = .5*np.minimum(spacing,4*step)+.14
    rows = np.empty((len(pt),STRIDE),dtype=np.float32)
    rows[:,:6] = pt[:,:6]
    rows[:,6] = m.attrs[ids,0]
    rows[:,7] = m.markings[ids,0]
    rows[:,8] = m.markings[ids,3]
    rows[:,9] = half_length
    return rows


def build_atlas(town, route, radius):
    """Return [origin_x,origin_y,cols,rows,tile_size,point_start,CSR,indices,points].

    CSR and point_start count float elements; indices count rows in the [P,10]
    point table. Cell (x,y) is stored at y*cols+x. All XY-overlapping decks are
    included; consumers must check height against the current road surface.
    """
    route = np.asarray(route, dtype=np.float64)
    if (route.ndim!=2 or route.shape[0]<1 or route.shape[1]<2 or not np.isfinite(route).all()
            or not np.isfinite(radius) or radius<0):
        raise ValueError("Expected finite route [P,D>=2] and nonnegative radius in metres")
    lo = np.floor((route[:,:2].min(0)-radius)/TILE_SIZE)
    hi = np.floor((route[:,:2].max(0)+radius)/TILE_SIZE)+1
    cols,rows = int(hi[0]-lo[0]),int(hi[1]-lo[1])
    cells=cols*rows
    if min(cols,rows)<1 or cells+HEADER+1>=LIMIT or np.max(abs(lo))>=LIMIT:
        raise ValueError("Atlas dimensions exceed float32 precision. Use a shorter route or radius.")
    origin = lo*TILE_SIZE
    points = _local_points(load_map(town),origin,hi*TILE_SIZE)
    # Project both half axes onto world X/Y. Padding covers tile seams and the
    # subpixel lane-line band at the training default of 0.5 metres/pixel.
    c,s=np.abs(np.cos(points[:,3])),np.abs(np.sin(points[:,3]))
    w,l=points[:,4]*.5+.35,points[:,9]
    ext=np.column_stack((c*l+s*w,s*l+c*w))+.002
    xy=points[:,:2]-origin
    lower=np.maximum(np.floor((xy-ext)/TILE_SIZE).astype(np.int64),0)
    upper=np.minimum(np.floor((xy+ext)/TILE_SIZE).astype(np.int64),[cols-1,rows-1])
    valid=(lower<=upper).all(1)
    points,lower,upper=points[valid],lower[valid],upper[valid]
    span=upper-lower+1
    counts=span[:,0]*span[:,1]
    point_start=HEADER+cells+1+int(counts.sum())
    size=point_start+points.size
    if size>=LIMIT:
        raise ValueError("Atlas exceeds float32 index precision. Shorten the route or radius.")
    owner,local=_ranges(counts)
    nx=span[owner,0]
    keys=(lower[owner,1]+local//nx)*cols+lower[owner,0]+local%nx
    out=np.empty(size,dtype=np.float32)
    out[:HEADER]=(*origin,cols,rows,TILE_SIZE,point_start)
    out[HEADER]=0.
    out[HEADER+1:HEADER+cells+1]=np.cumsum(np.bincount(keys,minlength=cells),dtype=np.int64)
    out[HEADER+cells+1:point_start]=owner[np.argsort(keys,kind="stable")]
    out[point_start:]=points.ravel()
    return out
