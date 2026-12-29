"""Any-ready MiniCarla observations with deterministic fake workers, no assets or GPU."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import carla_lite
from carla_lite import decision as dc
from carla_lite import decision_pool as dp


class Encoder:
    _cuda = False
    device = "cpu"
    size = 128
    scales = (.5,)
    evidence = {}
    channels = dc.CHANNELS
    channel_ids = tuple(range(88))

    def __init__(self, route_ids, **options):
        self.route_ids = tuple(route_ids)
        self.num_envs = len(self.route_ids)
        self.output = dict(state=np.zeros((self.num_envs, 7), "f"),
                           bev=np.zeros((self.num_envs, 88, 1, 1), "B"))
        self.policy = dict(bev=self.output["bev"])

    def shard(self, rows):
        return Encoder([self.route_ids[i] for i in rows])

    def encode(self, view, *, validate=True):
        # Different channels encode which map and which live state were selected.
        self.output["state"][:] = view["state"]
        self.output["bev"][:, 0, 0, 0] = self.route_ids
        self.output["bev"][:, 1, 0, 0] = view["frame"]
        return self.output


class Pool:
    workers = 2
    worker_rows = ((0, 2), (1, 3))
    _local_host = None
    closed = False

    def __init__(self, route_ids, *, capacity, **options):
        self.num_envs = len(route_ids)
        layout, size = dp._layout(self.num_envs, capacity)
        data = dp._arrays(layout, np.zeros(size, "B"))
        self.view = {k: v for k, v in data.items() if not k.startswith("_")}
        self.view["state"][:, 0] = route_ids
        self.requests = {}
        self.ready = []

    @property
    def pending(self):
        return frozenset(self.requests)

    def reset(self, mask=None):
        assert mask is None and not self.requests
        for key in ("frame", "done", "control"):
            self.view[key].fill(0)
        for key in ("reset", "changed"):
            self.view[key].fill(True)
        return self.view

    def submit(self, worker, actions, mask=None):
        assert worker not in self.requests
        self.requests[worker] = (actions, mask)

    def submit_reset(self, worker, mask=None):
        self.submit(worker, None, mask)

    def recv(self, timeout=None):
        if not self.requests:
            return None
        if not self.ready:
            assert timeout == 0
            return None
        worker = self.ready.pop(0)
        actions, mask = self.requests.pop(worker)
        v = self.view
        for j, i in enumerate(self.worker_rows[worker]):
            v["changed"][i] = mask is None or mask[j]
            v["reset"][i] = v["changed"][i] and actions is None
            if v["reset"][i]:
                v["done"][i] = False
                v["frame"][i] = 0
                v["control"][i] = 0
            elif v["changed"][i]:
                v["control"][i] = actions[j]
                v["frame"][i] += 1
                v["done"][i] = i == 3
        return worker

    def close(self):
        self.closed = True


@pytest.fixture
def sim(monkeypatch):
    monkeypatch.setattr(dc, "DecisionEncoder", Encoder)
    monkeypatch.setattr(dp, "DecisionPool", Pool)
    with dc.MiniCarla(["10", "11", "12", "13"], workers=2, capacity=2, channels=88) as world:
        yield world


ACTIONS = np.array([[.25, .5, 0.], [-.25, 0., 1.]], "f")


def test_worker_can_advance_twice_while_peer_has_no_reply(sim):
    with sim.asynchronous() as session:
        slow, fast = session.reset()
        assert (slow.worker, slow.rows) == (0, (0, 2))
        assert (fast.worker, fast.rows) == (1, (1, 3))
        assert fast.policy["bev"] is fast.obs["bev"]
        assert "state" not in fast.policy
        assert fast.obs["state"][:, 0].tolist() == [11, 13]
        assert fast.obs["bev"][:, 0, 0, 0].tolist() == [11, 13]
        session.submit(slow, ACTIONS)
        session.submit(fast, ACTIONS, mask=[True, False])
        assert session.recv(timeout=0) is None
        sim.pool.ready.extend([1, 1, 0])
        one = session.recv()
        assert one.worker == 1 and one.info["frame"].tolist() == [1, 0]
        assert one.info["changed"].tolist() == [True, False]
        session.submit(one, ACTIONS)
        two = session.recv()
        assert two.worker == 1 and two.info["frame"].tolist() == [2, 1]
        np.testing.assert_array_equal(two.info["control"], ACTIONS)
        assert two.done.tolist() == [False, True]
        assert sim.pool.pending == {0}
        assert session.recv().info["frame"].tolist() == [1, 1]
        assert two.policy["bev"][:, 1, 0, 0].tolist() == [2, 1]
        session.submit_reset(two, mask=two.done)
        sim.pool.ready.append(1)
        fresh = session.recv()
        assert fresh.info["reset"].tolist() == [False, True]
        assert fresh.info["frame"].tolist() == [2, 0] and not fresh.done.any()
        assert sim.pool.view["frame"].tolist() == [1, 2, 1, 0]


def test_reject_inflight_and_superseded_packets_without_losing_latest(sim):
    with sim.asynchronous() as session:
        first, _ = session.reset()
        session.submit(first, ACTIONS)
        with pytest.raises((ValueError, RuntimeError)):
            session.submit(first, ACTIONS)
        sim.pool.ready.append(0)
        latest = session.recv()
        with pytest.raises((ValueError, RuntimeError)):
            session.submit_reset(first)
        assert not sim.pool.pending
        session.submit(latest, ACTIONS)
        sim.pool.ready.append(0)
        assert session.recv().info["frame"].tolist() == [2, 2]


def test_exclusive_session_drains_and_requires_sync_reset(sim):
    actions = np.vstack((ACTIONS, ACTIONS))
    sim.reset()
    with sim.asynchronous() as session:
        packet, _ = session.reset()
        for call in (sim.reset, sim.details, lambda: sim.step(actions),
                     lambda: sim.policy_observation):
            with pytest.raises(RuntimeError):
                call()
        session.submit(packet, ACTIONS)
        sim.pool.ready.append(0)
    assert not sim.pool.pending and not sim.closed
    with pytest.raises(RuntimeError):
        sim.step(actions)
    with pytest.raises(RuntimeError):
        sim.reset(mask=[True, True, False, True])
    assert sim.reset()["state"][:, 0].tolist() == [10, 11, 12, 13]


def test_previous_session_packet_is_invalid_even_on_the_same_frame(sim):
    with sim.asynchronous() as session:
        old, _ = session.reset()
    with sim.asynchronous() as session:
        fresh, _ = session.reset()
        with pytest.raises((ValueError, RuntimeError)):
            session.submit(old, ACTIONS)
        assert not sim.pool.pending
        session.submit(fresh, ACTIONS)
        sim.pool.ready.append(0)
        assert session.recv().worker == 0


def test_cuda_poll_does_not_release_unfinished_observation(monkeypatch, sim):
    """Record two CPU replies while the fake CUDA stream is still busy."""
    events = []

    class Event:
        def __init__(self):
            events.append(self)

        def record(self, stream):
            self.complete = False

        def query(self):
            return self.complete

        def synchronize(self):
            pytest.fail("Zero-timeout receive cannot block on an event")

    def synchronize():
        for event in events:
            event.complete = True

    stream = SimpleNamespace(synchronize=synchronize)
    cuda = SimpleNamespace(current_stream=lambda device: stream, Event=Event)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(Encoder, "_cuda", True)
    with sim.asynchronous() as session:
        first, second = session.reset()
        session.submit(first, ACTIONS)
        session.submit(second, ACTIONS)
        sim.pool.ready.extend([1, 0])
        assert session.recv(timeout=0) is None
        assert session.recv(timeout=0) is None
        assert not sim.pool.pending and session.pending == 2
        with pytest.raises(RuntimeError):
            session.reset()
        synchronize()
        assert session.recv(timeout=0).worker == 1
        assert session.recv(timeout=0).worker == 0
        assert session.recv(timeout=0) is None and session.pending == 0


def test_encoder_shard_reuses_route_offsets_but_owns_its_history(monkeypatch):
    """Use the actual encoder allocation path and stub its assets and native code."""
    from carla_lite import decision_weather, fleet_models

    box = dict(location=(0., 0., .75), extent=(2., 1., .75))
    model = dict(bounding_box=box)
    monkeypatch.setattr(fleet_models, "catalog", lambda: dict(models={"vehicle.lincoln.mkz_2020": model}))
    monkeypatch.setattr(decision_weather, "weather_for", lambda rid: {"cloudiness": float(rid)})
    native = SimpleNamespace(abi=4, max_channels=88, _run=lambda *args: None)
    monkeypatch.setattr(carla_lite, "_decision", native, raising=False)

    def atlas(ids, *args):
        assert ids == ("10", "11", "12", "13")
        layout = np.array([[0, 0, 1, 1, i, i, 2*i, 2] for i in range(4)], "i")
        return (layout, np.arange(5, dtype="i"), np.zeros((4, 4), "i"),
                np.zeros((4, 24), "f"), np.zeros((8, 16), "f")), dict.fromkeys(ids)

    monkeypatch.setattr(dc, "_maps", atlas)
    parent = dc.DecisionEncoder(["10", "11", "12", "13"], size=64, capacity=2, channels=88)
    shard = parent.shard((1, 3))
    assert shard.route_ids == ("11", "13")
    assert shard.output["weather"][:, 0].tolist() == [11, 13]
    assert shard.output["bev"].shape == (2, 88, 64, 64)
    np.testing.assert_array_equal(shard.layout, parent.layout[[1, 3]])
    assert shard.lanes is parent.lanes
    for key in ("history", "actor_history", "state", "bev"):
        assert not np.shares_memory(parent.output[key], shard.output[key])
