"""Stock / Mini dispatch and episode boundaries, without RPC, assets or CUDA."""
from types import SimpleNamespace

import numpy as np
import pytest

import carla_lite as cl
from carla_lite import b2d_map_assets, decision, decision_live as live


ACTION = [[-.25, .5, 0.]]


class Encoder:
    """Expose the frame number in a borrowed BEV, using the real snapshot views."""
    scales = (.5,)

    def __init__(self, route_ids, *, channels, size, **kwargs):
        assert tuple(route_ids) == ("24721",)
        self.channel_ids = decision.resolve_channels(channels)
        self.channels = tuple(decision.CHANNELS[i] for i in self.channel_ids)
        self.size = size
        self.evidence = {"24721": {}}
        self.policy = {"bev": np.zeros((1, len(self.channels), size, size), np.uint8)}

    def encode(self, view, *, validate):
        self.policy["bev"][0, 0, 0, 0] = view["frame"][0]
        return dict(self.policy, state=view["state"])


class Client:
    def __init__(self, route, host, port, tm_port, python, timeout, suggest_pid):
        self.route = route
        self.calls = []
        self.closed = 0
        self.change = lambda frame: None

    def call(self, op, **kw):
        assert not self.closed
        self.calls.append((op, kw))
        frame = {}
        if op == "reset":
            self.i = 0
            assert kw["route_spec"]["id"] == self.route
            frame["meta"] = dict(kw["route_spec"], no_rendering_mode=True, dt=.05,
                                 server="0.9.15", client="0.9.15",
                                 server_xodr_sha256=kw["route_spec"]["xodr"])
        else:
            assert op == "step"
            self.i += 1
        frame.update(i=self.i, frame=100+self.i, active=self.i > 0, actors=[], lights={},
                     hits=[{"frame": 102, "id": 5}] if self.i == 2 else [],
                     reason="contact" if self.i == 2 else None,
                     ego=dict(id=3, q=[self.i, 0., 0., 0., 0., 0., 0.], limit_kmh=36.,
                              control=kw.get("action", [0., 0., 0.])))
        self.change(frame)
        return frame

    def close(self):
        self.closed += 1


@pytest.fixture
def world(monkeypatch):
    assets = SimpleNamespace(town="Town01", scenario="HardBreakRoute",
                             summary={"xodr_sha256": "a"*64}, anchors={"lights": []},
                             route=np.array([[0., 0., 0., 0.], [1., 0., 0., 0.]], "f"))
    monkeypatch.setattr(b2d_map_assets, "load_route_assets", lambda route: assets)
    monkeypatch.setattr(live, "DecisionEncoder", Encoder)
    monkeypatch.setattr(live, "_Client", Client)
    with cl.make_env(backend="carla", route_ids=[24721], seeds=[0]) as sim:
        client = sim.pool.client
        yield sim, client
    sim.close()
    assert client.closed == 1
    for call in (sim.reset, sim.details, lambda: sim.step(ACTION)):
        with pytest.raises(RuntimeError):
            call()


def test_shared_factory_dispatch(monkeypatch):
    monkeypatch.setattr(cl, "make_mini", lambda ids, **kw: (ids, kw))
    ids = ["24721"]
    assert cl.make_decision(ids) == (ids, dict(channels=88, size=128, native_lane_criteria=True))
    assert cl.make_env(route_ids=ids, backend="mini", channels=16, size=64,
                       native_lane_criteria=False) == (
        ids, dict(channels=16, size=64, native_lane_criteria=False))
    with pytest.raises(ValueError):
        cl.make_decision(ids, backend="unknown")


def test_target_vehicle_order_is_a_permutation_not_forced_assignments(monkeypatch):
    from carla_lite import fleet_models as fm,b2d_blueprints as bp
    models=["vehicle.test.a","vehicle.test.b","vehicle.test.c"]
    library=[dict(id=k,colors=[str(j)]) for j,k in enumerate(models)]
    data=dict(catalog=dict(catalog=library,spawn_count=255),models={k:{} for k in models})
    monkeypatch.setattr(fm,"catalog",lambda:data)
    monkeypatch.setattr(bp,"BackgroundBlueprints",lambda **opts:opts)
    a=fm.selector("Town01",set(),vehicle_order=models[::-1])
    b=fm.selector("Town01",set())
    assert a["catalog"]==library[::-1] and b["catalog"]==library
    assert a["available"] is data["models"] and "assignments" not in a
    assert a["spawn_count"]==b["spawn_count"]
    for bad in (models[:1],models*2,models[:2]+models[:1],models[:2]+["vehicle.unknown"]):
        with pytest.raises(ValueError):
            fm.selector("Town01",set(),vehicle_order=bad)


@pytest.mark.parametrize("ids,kw", [
    ("24721", {}), ([], {}), ([1, 2], {}), ([1], {"workers": 2}),
    ([1], {"seeds": [1]}), ([1], {"port": 8000, "tm_port": 8000}),
    ([1], {"timeout": 0}), ([1], {"timeout": float("nan")}),
])
def test_live_configuration_rejected_before_allocation(monkeypatch, ids, kw):
    monkeypatch.setattr(live, "DecisionEncoder", lambda *a, **k: pytest.fail("allocated"))
    monkeypatch.setattr(live, "_Client", lambda *a: pytest.fail("opened RPC"))
    with pytest.raises(ValueError):
        cl.make_decision(ids, backend="carla", **kw)


def test_reset_required_and_unsupported_async_never_calls_server(world):
    sim, client = world
    for call in (lambda: sim.step(ACTION), lambda: sim.step(ACTION, mask=[False]),
                 lambda: sim.reset(mask=[False]), sim.details, sim.asynchronous):
        with pytest.raises(RuntimeError):
            call()
    assert client.calls == []


def test_xodr_mismatch_rejected(world):
    sim,client=world
    client.change=lambda row:row["meta"].update(server_xodr_sha256="wrong")
    with pytest.raises(RuntimeError,match="mismatch"):
        sim.reset()
    assert client.closed==1


def test_invalid_control_or_mask_does_not_consume_a_frame(world):
    sim, client = world
    sim.reset()
    for action in (ACTION[0], ACTION*2, [[1.1, 0, 0]], [[0, -.1, 0]], [[0, 0, 1.1]],
                   [[0, np.nan, 0]], [[np.inf, 0, 0]], [["1", "0", "0"]]):
        with pytest.raises(ValueError):
            sim.step(action)
    for mask in (False, [0], [True, False]):
        with pytest.raises(ValueError):
            sim.step(ACTION, mask=mask)
        with pytest.raises(ValueError):
            sim.reset(mask=mask)
    assert len(client.calls) == 1 and sim.live_frame["i"] == 0
    assert sim.step(ACTION)[2]["frame"][0] == 1


def test_live_common_shapes_mask_terminal_and_second_episode(world):
    sim, client = world
    assert isinstance(sim, decision.MiniCarla) and sim.backend == "carla" and sim.dt == .05
    assert sim.num_envs == 1 and sim.channel_ids == tuple(range(88))
    obs = sim.reset()
    assert obs["bev"].shape == (1, 88, 128, 128)
    assert obs["bev"] is sim.policy_observation["bev"] and "state" not in sim.policy_observation
    timestamps = [0, 0]
    obs, done, info = sim.step(ACTION, mask=[True], timestamps=timestamps)
    assert 0 < timestamps[0] <= timestamps[1]
    assert client.calls[-1] == ("step", {"action": ACTION[0]})
    assert info["frame"].tolist() == [1] and done.tolist() == [False]
    assert info["changed"][0] and not info["reset"][0] and info["limit"][0] == 10
    np.testing.assert_array_equal(info["control"], ACTION)
    with pytest.raises(ValueError):
        info["frame"][0] = 500
    sim.reset(mask=[False])
    assert not info["changed"][0] and not info["reset"][0]
    obs, _, info = sim.step(ACTION, mask=[False])
    assert obs["bev"][0, 0, 0, 0] == 1 and not info["changed"][0]
    assert len(client.calls) == 2
    _, done, info = sim.step(ACTION)
    assert done[0] and info["collision"][0] and info["changed"][0]
    details, = sim.details()
    assert (details["frame"], details["carla_frame"], details["hits"][0]["frame"]) == (2, 102, 102)
    _, done, info = sim.step(ACTION)
    assert len(client.calls) == 3 and done[0] and not info["changed"][0]
    assert sim.reset()["bev"][0, 0, 0, 0] == 0
    assert not done[0] and info["reset"][0] and info["changed"][0]
    assert not sim.details()[0]["hits"] and len(client.calls) == 4


@pytest.mark.parametrize("key,value", [
    ("id", "1"), ("town", "Town02"), ("scenario", "Other"),
    ("route_sha256", "0"*64), ("no_rendering_mode", False), ("dt", .1),
])
def test_reject_foreign_or_incompatible_reset(world, key, value):
    sim, client = world
    client.change = lambda f: f["meta"].update({key: value})
    with pytest.raises(RuntimeError):
        sim.reset()
    assert client.closed == 1
    with pytest.raises(RuntimeError):
        sim.reset()
    assert len(client.calls) == 1


@pytest.mark.parametrize("key,value", [("i", 0), ("i", 2), ("frame", 100), ("frame", 102)])
def test_duplicate_or_skipped_tick_never_published(world, key, value):
    sim, client = world
    obs = sim.reset()
    client.change = lambda f: f.update({key: value})
    with pytest.raises((ValueError, RuntimeError)):
        sim.step(ACTION)
    assert client.closed == 1 and obs["bev"][0, 0, 0, 0] == 0
    with pytest.raises(RuntimeError):
        sim.step(ACTION)
    assert len(client.calls) == 2
