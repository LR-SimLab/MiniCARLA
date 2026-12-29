"""Sparse lane topology for vector decision models. No inference from spatial proximity.

Rows refer to DecisionEncoder.lanes. All offsets are half-open. Section keys
are the real (road,section,lane) in each town. A left or right neighbour does
not imply permission to change lanes. See the per-sample CARLA change bits.
"""
import numpy as np

from .b2d_map_assets import load_town_assets

SECTION_FIELDS=("town_section_index","road","section","lane","junction","first_row","end_row",
                "left","right","first_original_sample","end_original_sample")
RANGE_FIELDS=("lane_lo","lane_hi","section_lo","section_hi","link_lo","link_hi","edge_lo","edge_hi")
LINK_FIELDS=("source_section","target_section")
EDGE_FIELDS=("source_row","target_row","crosses_section")


def _chunk(town,lanes,start,section_base):
    """Build one route subgraph, leaving cropped ends disconnected."""
    cache=town.cache
    ids=lanes[:,22].astype(np.int64)
    if (not len(ids) or (np.diff(ids)<=0).any() or (ids!=lanes[:,22]).any()
            or ids[0]<0 or ids[-1]>=len(cache.points)):
        raise ValueError("Expected strictly increasing native lane samples")
    owner=np.searchsorted(cache.sections[:,5],ids,side="right")
    subset,first,local=np.unique(owner,return_index=True,return_inverse=True)
    original=cache.sections[subset]
    if not np.array_equal(original[local,:4],lanes[:,12:16]):
        raise ValueError("Driving section/sample references disagree with the original map")
    end=np.r_[first[1:],len(ids)]
    sections=np.full((len(subset),len(SECTION_FIELDS)),-1,np.int32)
    sections[:,0]=subset
    sections[:,1:5]=original[:,:4]
    sections[:,5],sections[:,6]=start+first,start+end
    sections[:,9:11]=original[:,4:6]
    by_key={tuple(s[:3]):int(i+section_base) for i,s in enumerate(original)}
    for i,s in enumerate(original):
        data=town.lanes[tuple(s[:3])]
        if data.get("cache_section")!=subset[i]:raise ValueError("Wrong section reference")
        for col,side in enumerate(("left","right"),start=7):
            other=data.get(side)
            if other is not None:
                sections[i,col]=by_key.get(tuple(other),-2)
    # -1 no neighbour supplied, -2 neighbour outside this driving subgraph.
    mapping=np.full(len(cache.sections),-1,np.int32)
    mapping[subset]=np.arange(len(subset))
    links=mapping[cache.edges]
    links=links[(links>=0).all(1)]
    src,dst=links.T
    # Include a longitudinal transition only when the terminal sample and
    # the first sample of its successor both survived the crop.
    left=end[src]-1
    right=first[dst]
    keep=(ids[left]==original[src,5]-1)&(ids[right]==original[dst,4])
    k=np.flatnonzero((np.diff(ids)==1)&(np.diff(local)==0))
    edges=np.zeros((len(k)+int(keep.sum()),3),np.int32)
    edges[:len(k),0]=start+k
    edges[:len(k),1]=start+k+1
    edges[len(k):,0]=start+left[keep]
    edges[len(k):,1]=start+right[keep]
    edges[len(k):,2]=1
    return sections,links+section_base,edges,local.astype(np.int32)+section_base


def topology(ids,evidence,layout,lanes,device="cpu"):
    """Pack one disjoint graph per unique route. Replicas reuse the same slices."""
    ranges={}
    pieces=[]
    l=s=q=e=0
    for i,rid in enumerate(ids):
        if rid in ranges:continue
        item=evidence[rid]
        town=load_town_assets(item["town"])
        if town.meta["xodr_sha256"]!=item["xodr_sha256"]:
            raise ValueError("Different OpenDRIVE for topology and route atlas")
        if int(layout[i,5])!=l:raise ValueError("Invalid route lane offset")
        end=l+int(item["lanes"])
        chunk=_chunk(town,lanes[l:end],l,s)
        pieces.append(chunk)
        r=(l,end,s,s+len(chunk[0]),q,q+len(chunk[1]),e,e+len(chunk[2]))
        ranges[rid]=r
        l,s,q,e=r[1::2]
    if l!=len(lanes):raise ValueError("Inconsistent lane graph ranges")
    result=dict(zip(("sections","links","edges","section_of_lane"),
                    [np.concatenate(cols) for cols in zip(*pieces)],strict=True))
    result["ranges"]=np.array([ranges[rid] for rid in ids],np.int32)
    if str(device)!="cpu":
        import torch
        result={k:torch.as_tensor(a,device=device) for k,a in result.items()}
    else:
        for table in result.values():table.setflags(write=False)
    return result
