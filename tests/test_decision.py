"""Observations are direct simulator truth. Exercise history, identity, masks and both targets."""
import os
from pathlib import Path

import numpy as np
import pytest

from carla_lite import decision as dc
from carla_lite.decision_map import BIT
from carla_lite.decision_pool import _arrays, _layout

pytest.importorskip("carla_lite._decision")


def snapshot(n=2,a=8):
    layout,size=_layout(n,a)
    view=_arrays(layout,np.zeros(size,dtype=np.uint8))
    view["changed"][:]=True
    view["reset"][:]=True
    view["limit"][:]=8.
    view["state"][0,4]=2.
    view["state"][1,2]=7.
    view["ids"][:,:4]=[2**50+7,2**49+7,-1,-2]
    view["count"][:]=4
    view["flags"][:,0]=1|2|32
    view["actors"][:,:4]=[[5.,0.,0.,0.,1.5,-2.,2.,1.,1.,0.],
                           [6.,2.,0.,0.,0.,0.,.35,.35,2.,0.],
                           [8.,1.,0.,0.,0.,0.,.2,1.,6.,2.],
                           [9.,-2.,0.,0.,0.,0.,.2,1.,6.,3.]]
    view["actors"][1,:4,2]+=7
    return view


def step(view,mask=(True,True)):
    view["changed"][:]=mask
    view["reset"][:]=False
    view["frame"]+=view["changed"]


@pytest.fixture
def fixture(monkeypatch):
    # Exactly two road levels and one low wall in every cell. Identical XY
    # and yaw. A z-only gate against the wrong deck would fail this test.
    from carla_lite import fleet_models, decision_weather
    monkeypatch.setattr(decision_weather,"weather_for",lambda rid:None)
    box=dict(location=(0,0,.75),extent=(2.,1.,.75))
    monkeypatch.setattr(fleet_models,"catalog",lambda:dict(models={
            "vehicle.lincoln.mkz_2020":dict(bounding_box=box)}))
    def maps(ids,margin,cell,cache_dir):
        assert len(ids)==2 and cell==.25
        side=144
        layout=np.array([[-72,-72,side,side,0,0,j*3,3] for j in range(2)],np.int32)
        low=BIT["road"]|BIT["change_left"]|BIT["junction"]|BIT["marking"]
        high=BIT["road"]|BIT["change_right"]
        wall=BIT["obstacle"]|BIT["wall"]
        cells=side*side
        offsets=np.arange(cells+1,dtype=np.int32)*3
        layers=np.array([[0,0,low,0],[0,0,high,1],[0,0,wall,-1]],np.int32)
        layers.view(np.float32)[:,:2]=[[0,0],[7,7],[.2,1.5]]
        spans=np.tile(layers,(cells,1))
        lane=np.zeros((2,24),np.float32)
        lane[:,22]=[100,205]
        lane[1,2]=7
        lane[0,11]=1
        lane[0,5]=9
        trace=np.zeros((6,16),np.float32)
        trace[3:,2]=7
        trace[:,0]=trace[:,12]=[0,1,2]*2
        trace[:,4]=3.5
        return (layout,offsets,spans,lane,trace),{}
    monkeypatch.setattr(dc,"_maps",maps)
    def new(**kw):
        return dc.DecisionEncoder(["10","11"],capacity=8,size=kw.pop("size",64),
                                  history=3,horizon=3,**kw)
    return new


def test_controller_state_uses_observed_slots_and_masks(fixture):
    enc=fixture(size=0)
    v=snapshot()
    # Red without a lamp, Green with two lane references and missing data.
    v["signal_codes"][:,:3]=[1, (2<<4)|8|3, 0]
    v["actors"][1,0,2]=0.
    obs=enc.encode(v)
    assert obs["ego_signal"].tolist()==[[1,0,0]]*2
    assert obs["vehicle_signals"][:,0].tolist()==[[1,1,2],[0,0,4]]
    assert obs["vehicle_signals"][:,1].tolist()==[[0,0,4]]*2
    assert obs["signal_uids"][:,:3].tolist()==[[0,-2,0],[0,0,0]]
    assert "signal_uids" not in enc.policy and "vehicle_signals" in enc.policy
    step(v,(False,True))
    v["signal_codes"][:,:]=0
    v["signal_codes"][1,0]=8|5
    obs=enc.encode(v)
    assert obs["ego_signal"].tolist()==[[1,0,0],[1,1,4]]
    assert obs["signal_uids"][:,1].tolist()==[-2,0]
    v["reset"][:]=v["changed"][:]=True
    v["frame"][:]=0
    del v["signal_codes"]
    obs=enc.encode(v)
    assert obs["ego_signal"].tolist()==[[0,0,4]]*2 and not obs["signal_uids"].any()
    for code in (8,15,16|2,-1,9<<4|9):
        v["signal_codes"]=np.full((2,9),code,np.int32)
        with pytest.raises(ValueError,match="signals"):
            enc.encode(v)


def test_decks_signals_velocity_and_masks(fixture):
    e=fixture()
    v=snapshot()
    obs=e.encode(v)
    assert len(e.channels)==48 and len(set(e.channels))==48
    assert obs["bev"].shape==(2,48,64,64)
    assert obs["lane_sample"][0].min()==100 and obs["lane_sample"][1].max()==205
    assert obs["map_mask"].all()
    for j in (0,1):
        assert obs["mask"][j].tolist()==[True]*4+[False]*4
        assert obs["route_mask"][j].tolist()==[True,True,False]
        assert obs["actor_history_mask"][j,0].tolist()==[False,False,True]
        assert not obs["actor_history_mask"][j,2:].any()
        assert obs["bev"][j,11].any() and obs["bev"][j,36].any()
        assert not obs["bev"][j,37].any()
        for c in (3,4,5,17,18,19):assert obs["bev"][j,c].any()
    for c in (7,26,27,42,47):
        assert obs["bev"][0,c].all() and not obs["bev"][1,c].any()
    assert obs["bev"][1,28].all() and not obs["bev"][0,28].any()
    assert obs["bev"][0,12,2,2]==36 and not obs["bev"][1,12].any()
    assert obs["bev"][0,13,22,32]==122 and obs["bev"][0,14,22,32]==132
    assert obs["ego"][0,5]==8 and obs["ego"][0,11]==0
    step(v)
    v["actors"][:,2,9]=4
    v["actors"][:,3,9]=1
    obs=e.encode(v)
    assert obs["bev"][:,37].any() and obs["bev"][:,10].any()
    assert not obs["bev"][:,11].any() and not obs["bev"][:,36].any()


@pytest.mark.parametrize("size",[0,64])
def test_observation_masks_previous_deck_and_hides_solver_metadata(fixture,size):
    e=fixture(size=size)
    v=snapshot()
    v["count"][:]=1
    v["actors"][1,0,2]=0.
    v["flags"][:,0]=(1537<<9)|511
    out=e.encode(v)
    assert out["flags"][:,0].tolist()==[35,0]
    assert out["vehicle_lights"][:,0].tolist()==[1545,0]
    assert not out["ids"][1].any() and not out["ids"][:,1:].any()
    assert not out["weather_mask"].any() and out["weather"].shape==(2,14)
    assert e.diagnostics["world_ids"][1,0]==2**50+7
    assert e.diagnostics["world_flags"][1,0]==(1537<<9)|511
    assert not {"ids","state","history"}.intersection(e.policy)
    assert e.policy["actors"] is out["actors"]
    step(v)
    v["actors"][1,0,2]=7.
    v["state"][1,0]=2.
    out=e.encode(v)
    assert out["actor_history_mask"][1,0].tolist()==[False,False,True]
    assert not out["actor_history"][1,0,:2].any()
    assert not out["bev"][1,16].any()
    assert out["ego_history"][1,:,0].tolist()==[-2.,-2.,0.]
    assert not out["ego_history"][1,:,2].any()
    assert out["vehicle_lights"][1,0]==1545
    step(v)
    v["flags"][1,0]=1<<20
    assert e.encode(v)["vehicle_lights"][1,0]==-1


def test_static_vehicle_is_visible_but_does_not_invent_lamps(fixture):
    from carla_lite.decision_snapshot import PARKED,COOKED_BOX,LIGHT_UNKNOWN
    e=fixture()
    v=snapshot()
    v["count"][:]=1
    v["flags"][:,0]=PARKED|COOKED_BOX|LIGHT_UNKNOWN
    v["actors"][:,0,4:6]=0.
    v["actors"][1,0,2]=0.
    z=e.encode(v)
    assert z["flags"][:,0].tolist()==[PARKED,0]
    assert z["vehicle_lights"][:,0].tolist()==[-1,0]
    assert z["bev"][0,4].any() and not z["bev"][1,4].any()
    assert not z["bev"][:,17:20].any()


def test_repack_long_identity_pause_and_local_reset(fixture):
    e=fixture()
    v=snapshot()
    out=e.encode(v)
    first={k:y[1].copy() for k,y in out.items()}
    step(v,(True,False))
    for k in ("actors","flags","ids"):v[k][0,:2]=v[k][0,1::-1].copy()
    v["actors"][0,1,0]+=1.
    v["state"][0,0]+=1.
    v["state"][0,4]+=1.
    out=e.encode(v)
    for k,y in out.items():np.testing.assert_array_equal(first[k],y[1],err_msg=k)
    np.testing.assert_array_equal(out["actor_history_mask"][0,1],[False,True,True])
    np.testing.assert_array_equal(out["actor_history"][0,1,:,0],[0,4,5])
    assert out["bev"][0,16].any() and out["ego"][0,11]==20
    assert out["ids"][0,1]==2**50+7
    step(v)
    v["reset"][0]=True
    v["frame"][0]=0
    v["actors"][1,1,2]=0.
    out=e.encode(v)
    assert not out["mask"][1,1]  # under the overpass
    assert not out["actors"][1,1].any()
    assert out["ego"][0,11]==0
    assert out["actor_history_mask"][0,1].tolist()==[False,False,True]
    assert out["actor_history_mask"][1,0].tolist()==[False,True,True]


@pytest.mark.parametrize("changes",[{"count":9},{"index":3},{"frame":3},{"state":np.nan},
                                     {"reset":False},{"changed":False},{"limit":np.inf}])
def test_invalid_snapshot_cannot_poison_history(fixture,changes):
    e=fixture(size=0)
    v=snapshot()
    for k,value in changes.items():v[k][0]=value
    with pytest.raises(ValueError):e.encode(v)
    assert e.encode(snapshot())["bev"].shape==(2,48,0,0)


@pytest.mark.parametrize("kw",[dict(size=32),dict(channels=1),dict(history=0),
                                dict(cell=0),dict(threads=0),dict(margin=10),dict(mpp=float("nan"))])
def test_invalid_configuration_rejected_before_loading_maps(kw):
    with pytest.raises(ValueError):dc.DecisionEncoder(["24721"],**kw)


def test_rich_planes_follow_observed_age_identity_and_deck(fixture,monkeypatch):
    old=dc._maps
    def maps(*args):
        arrays,meta=old(*args)
        # Add one segment reference on each deck. References are local
        # to each route and retained only on pixels in front of the ego.
        layout,offset,span,lane,trace=arrays
        extra=np.array([[0,0,0,-2],[0,0,0,-2]],np.int32)
        extra.view(np.float32)[1,:2]=[7.,7.]
        trace[:,7]=[1,4,4,2,4,4]
        trace[:,5]=9.
        trace[:,14]=1.
        span=np.tile(np.vstack([span[:3],extra]),(len(offset)-1,1))
        return (layout,np.arange(len(offset),dtype=np.int32)*5,span,lane,trace),meta
    monkeypatch.setattr(dc,"_maps",maps)
    enc=fixture(channels=88)
    assert len(set(enc.channels))==88
    v=snapshot()
    v["flags"][0,0]|=(32|64)<<9
    v["signal_codes"][0,1]=9
    v["actors"][0,2,9]=0
    for frame in range(21):
        if frame:step(v)
        b=enc.encode(v)["bev"]
        for age,idx in ((4,60),(10,64),(20,68)):
            assert b[0,idx:idx+3].any(axis=(1,2)).tolist()==[frame>=age]*3
            assert not b[0,idx+3].any()
    assert b[0,48:51].any(axis=(1,2)).tolist()==[True,False,True]
    assert b[0,56:60].any(axis=(1,2)).tolist()==[True,True,False,False]
    assert np.array_equal(b[0,72],b[0,1]) and not b[0,73].any()
    assert np.array_equal(b[1,73],b[1,1]) and not b[1,72].any()
    assert b[0,81].max()==36 and b[0,84].any()
    assert np.array_equal(b[0,84],b[0,1]&b[0,9])
    v["reset"][:]=True
    v["frame"][:]=0
    assert not enc.encode(v)["bev"][:,60:72].any()


@pytest.mark.parametrize("graph,channels",[(False,16),(True,48),(True,88)])
def test_cpu_cuda_parity_including_partial_resets(fixture,graph,channels):
    if os.getenv("CARLA_LITE_TEST_CUDA")!="1":pytest.skip("Explicit CUDA test only")
    torch=pytest.importorskip("torch")
    cpu=fixture(channels=channels)
    gpu=fixture(channels=channels,device="cuda",graph=graph)
    v=snapshot()
    v["flags"][0,0]=1<<21|1<<20|256
    v["signal_codes"][:,:3]=[[9|16,11|32,0],[1,10|16,0]]
    for i in range(8):
        if i:
            step(v,(True,i%3!=0))
            v["state"][0,0]+=.125
            if i==2:v["actors"][1,0,2]=0.
            if i==4:v["actors"][1,0,2]=7.
            v["flags"][1,0]=((1536+i)<<9)|4|8|32
            if i==5:v["reset"][0]=True;v["frame"][0]=0
            for k in ("actors","ids","flags"):v[k][0,:2]=v[k][0,1::-1].copy()
            v["signal_codes"][0,1:3]=v["signal_codes"][0,2:0:-1].copy()
        a=cpu.encode(v)
        b=gpu.encode(v)
        for key in a:
            assert b[key].is_cuda
            z=b[key].cpu().numpy()
            if np.issubdtype(a[key].dtype,np.floating):
                np.testing.assert_allclose(a[key],z,rtol=1.e-6,atol=1.e-5,err_msg=key)
            else:
                np.testing.assert_array_equal(a[key],z,err_msg=key)
    assert bool(gpu._graphs is not None)==graph


@pytest.mark.parametrize("channels",[16,48,88])
def test_direct_cuda_host_route_and_temporal_parity(channels):
    if os.getenv("CARLA_LITE_TEST_HOST_CUDA")!="1":pytest.skip("Explicit CUDA host test only")
    if not (dc.DEFAULT_CACHE.parent/"fleet-vehicles").is_dir():
        pytest.skip("Original route 24721 requires locally provisioned vehicle and map assets")
    cpu=dc.DecisionEncoder(["24721"],capacity=8,channels=channels)
    gpu=dc.DecisionEncoder(["24721"],capacity=8,channels=channels,device="cuda-host")
    v=snapshot()
    v={k:a[:1] for k,a in v.items()}
    v["state"][0,:4]=cpu._buffers[4][0,:4]
    v["flags"][0,0]=(16<<9)|1
    v["signal_codes"][0,1]=9
    v["actors"][0,:4,:3]+=v["state"][0,:3]
    try:
        for i in range(25):
            if i:step(v,(True,))
            if i==12:
                for key in ("actors","ids","flags"):v[key][0,:2]=v[key][0,1::-1].copy()
            if i==24:v["reset"][0]=True;v["frame"][0]=0
            a=cpu.encode(v)
            b=gpu.encode(v)
            for key in a:
                if np.issubdtype(a[key].dtype,np.floating):
                    np.testing.assert_allclose(a[key],b[key],rtol=1.e-6,atol=1.e-5,err_msg=key)
                else:np.testing.assert_array_equal(a[key],b[key],err_msg=key)
    finally:
        gpu._run.close()
