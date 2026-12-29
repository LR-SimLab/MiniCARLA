"""Live CARLA adapter contract using a tick-frozen world, no carla import."""
import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from carla_lite import b2d_map_assets, decision_snapshot as ds
from carla_lite.decision_live_snapshot import collect_frame, LiveSnapshot


def xyz(x=0.,y=0.,z=0.):
    return NS(x=x,y=y,z=z)


def actor(ident,name="vehicle.test",yaw=0.):
    rotation=NS(pitch=0.,yaw=0.,roll=0.)
    transform=NS(location=xyz(ident,3.,.1),rotation=NS(pitch=0.,yaw=yaw,roll=0.))
    return NS(id=ident,type_id=name,is_alive=True,attributes={},
              bounding_box=NS(location=xyz(.4,.1,.2),extent=xyz(2.,.75,.8),rotation=rotation),
              get_transform=lambda:transform,get_velocity=lambda:xyz(1.5,2.,0.),
              get_angular_velocity=lambda:xyz(z=90.),get_speed_limit=lambda:36.,
              get_control=lambda:NS(steer=-.5,throttle=.4,brake=0.),
              get_light_state=lambda:8|16,is_at_traffic_light=lambda:True,
              get_traffic_light_state=lambda:0,get_traffic_light=lambda:NS(id=70))


@pytest.fixture
def live(monkeypatch):
    refs=[dict(id="367",stop_xyz=[i,4.,0.],stop_yaw=.2,half_width=2.) for i in (1,2)]
    assets=NS(route=np.array([[10.,3.,-2.,0.],[10.,3.,0.,0.]]),anchors={"lights":refs})
    monkeypatch.setattr(b2d_map_assets,"load_route_assets",lambda rid:assets)
    monkeypatch.setattr(ds,"_catalog_info",lambda:({},set()))
    ego=actor(10)
    traffic=actor(11,yaw=90.)
    light=NS(id=70,type_id="traffic.traffic_light",is_alive=True,get_state=lambda:0)
    sleeper=actor(14)
    sleeper.is_dormant=True
    actors={a.id:a for a in (ego,light,sleeper,actor(7,"walker.pedestrian.0001"),
                             actor(8,"sensor.other.collision"),traffic)}
    snap=NS(frame=90,find=actors.get)
    world=NS(get_actors=lambda:list(actors.values()),get_snapshot=lambda:snap)
    def collect():
        f=collect_frame(world,ego,snap,background_ids={11},signal_ids={70:"367"})
        return json.loads(json.dumps(dict(f,i=0,active=False,hits=[],reason=None),allow_nan=False))
    return collect,world,actors


def test_stock_snapshot_and_history_contract(live):
    collect,_,_=live
    f=collect()
    assert f["skipped_ids"]==[14]
    assert [a["id"] for a in f["actors"]]==[11,7]
    assert f["ego"]["q"]==[10,3.,.1,0.,1.5,2.,math.pi/2]
    pack=LiveSnapshot("24721",capacity=5)
    v=pack.pack(f)
    assert pack.view is v and not pack.gaps
    assert v["reset"][0] and v["changed"][0] and not v["done"][0]
    assert v["index"][0]==1 and v["frame"][0]==0 and v["limit"][0]==10
    assert v["ids"].tolist()==[[11,7,-1,-2,0]]
    np.testing.assert_allclose(v["actors"][0,0],[10.9,3.4,.3,math.pi/2,1.5,2.,2.,.75,1.,0.])
    assert v["actors"][0,:,8].tolist()==[1,2,6,6,0]
    assert v["flags"][0,0]==ds.MEASURED_BOX|ds.BRAKE_LIGHT|(16<<ds.LIGHT_SHIFT)
    assert v["signal_codes"].tolist()==[[25,25,0,0,0,0]]
    assert not v["control"].any()
    f.update(i=1,frame=91,active=True,hits=[dict(frame=91)],actors=[])
    pack.pack(f)
    assert not v["reset"][0] and v["active"][0] and v["done"][0] and v["collision"][0]
    assert v["count"][0]==2 and not v["actors"][0,2:].any()
    assert not v["flags"].any() and v["ids"].tolist()==[[-1,-2,0,0,0]]
    np.testing.assert_allclose(v["control"][0],[-.5,.4,0.])


def test_unknown_lights_are_not_green_or_unlit(live):
    collect,_,actors=live
    del actors[11].get_light_state
    del actors[70]
    pack=LiveSnapshot("24721")
    v=pack.pack(collect())
    assert v["flags"][0,0]&ds.LIGHT_UNKNOWN
    assert (v["actors"][0,2:4,9]==4).all()
    assert set(pack.gaps)=={"vehicle_light_state_missing","signal_phase_missing:367"}


def test_nonfinite_npc_control_and_remote_furniture(live):
    collect,_,actors=live
    actors[11].get_control=lambda:NS(steer=.2,throttle=0.,brake=math.nan)
    actors[180]=actor(180,"static.prop.mesh")
    pack=LiveSnapshot("24721",capacity=4)
    frame=collect()
    assert frame["actors"][0]["control"][-1] is None
    assert frame["actors"][0]["invalid_control"]=={"brake":"nan"}
    v=pack.pack(frame)
    assert pack.distant_meshes==1 and v["count"][0]==4
    assert v["flags"][0,0]&ds.BRAKE_LIGHT
    assert pack.gaps==("nonfinite_npc_control",)
    actors[10].get_control=actors[11].get_control
    with pytest.raises(ValueError,match="ego"):
        collect()


def test_no_frame_drop_or_capacity_truncation(live):
    collect,world,_=live
    f=collect()
    with pytest.raises(ValueError,match="needs 4"):
        LiveSnapshot("24721",capacity=3).pack(f)
    pack=LiveSnapshot("24721")
    pack.pack(f)
    with pytest.raises(ValueError,match="consecutive"):
        pack.pack(dict(f,i=1,frame=92))
    with pytest.raises(ValueError,match="duplicate"):
        pack.pack(dict(f,actors=f["actors"]*2))
    world.get_snapshot=lambda:NS(frame=92)
    with pytest.raises(RuntimeError,match="advanced"):
        collect()


def test_observed_mesh_requires_known_asset_and_scale(monkeypatch,live):
    from carla_lite import decision_parked
    bounds=dict(center=[1.,0.,0.],extent=[2.,.8,.5])
    monkeypatch.setattr(decision_parked,"_catalog",
                        lambda:({"assets":{"asset/parked":{"bounds_m":bounds}}},{}))
    collect,_,actors=live
    mesh=actors[12]=actor(12,"static.prop.mesh")
    mesh.attributes=dict(mesh_path="asset/parked",scale="0.9")
    pack=LiveSnapshot("24721")
    v=pack.pack(collect())
    np.testing.assert_allclose(v["actors"][0,2],[12.9,3.,.1,0.,1.5,2.,1.8,.72,1.,0.])
    assert v["flags"][0,2]&ds.PARKED
    mesh.attributes["mesh_path"]="asset/unknown"
    v=pack.pack(collect())
    assert not v["flags"][0,2]&ds.PARKED
    assert "unclassified_static_mesh" in pack.gaps
