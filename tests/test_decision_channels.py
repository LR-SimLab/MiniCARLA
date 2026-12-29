"""A requested BEV layout must equal gathering those planes from an 88-channel run."""
import os

import numpy as np
import pytest

from carla_lite import decision as dc
from carla_lite.decision_map import BIT
from test_decision import fixture, snapshot, step


@pytest.mark.parametrize("selection", [
    [], (), "route", True, 22, [True], [1.0], [-1], [88], ["missing"],
    [1, "route"], ["vehicle", "vehicle"], [2, 2],
])
def test_invalid_selection_before_map_load(monkeypatch, selection):
    monkeypatch.setattr(dc, "_maps", lambda *args: pytest.fail("invalid layout reached map loading"))
    with pytest.raises(ValueError):
        dc.DecisionEncoder(["10"], channels=selection)


@pytest.mark.parametrize("count", [16, 48, 88])
def test_legacy_count_and_reordered_same_width(fixture, count):
    legacy = fixture(channels=count)
    assert legacy.channel_ids == tuple(range(count))
    assert legacy.channels == dc.CHANNELS[:count]
    ids = tuple(reversed(range(88 - count, 88)))
    custom = fixture(channels=ids)
    full = fixture(channels=88)
    v = snapshot()
    expected = full.encode(v)["bev"][:, ids]
    np.testing.assert_array_equal(custom.encode(v)["bev"], expected)
    if count == 48:
        assert fixture().channels == legacy.channels


@pytest.fixture
def route_map(fixture, monkeypatch):
    # Overlay a route on the lower deck with unknown light geometry. Live
    # red/yellow/green and off lamps must suppress the unknown plane locally.
    original = dc._maps

    def maps(ids, margin, cell, cache_dir):
        arrays, meta = original(["10", "11"], margin, cell, cache_dir)
        layout, offsets, spans, lanes, path = arrays
        layers = np.vstack((spans[:3], np.array([[0, 0, 0, -2]], np.int32)))
        layers[0, 2] |= BIT["stop"] | BIT["yield"] | BIT["light_reference"]
        path[:, 7] = 1
        return (layout[:len(ids)], np.arange(len(offsets), dtype=np.int32) * 4,
                np.tile(layers, (len(offsets) - 1, 1)), lanes, path), meta

    monkeypatch.setattr(dc, "_maps", maps)
    return fixture


@pytest.mark.parametrize("plane", [82, 83, 84, 85, 86, 87])
def test_route_plane_with_no_source_planes_requested(route_map, plane):
    full = route_map(channels=88)
    selected = route_map(channels=[dc.CHANNELS[plane]])
    v = snapshot()
    for phase in range(5):
        if phase:
            step(v)
        v["actors"][0, 2, 9] = phase
        expected = full.encode(v)["bev"][:, plane:plane + 1]
        np.testing.assert_array_equal(selected.encode(v)["bev"], expected)
        if plane in (84, 85, 86):
            assert bool(expected.any()) == (phase == plane - 84)
        else:
            assert expected.any()


def test_every_singleton_and_nondefault_history(route_map):
    # In a mixed layout spare requested channels can conceal missing
    # dependencies e.g. history-only tiles, disjoint from current actors.
    v = snapshot()
    v["flags"][0, 0] |= (32 | 64) << 9
    v["signal_codes"][0, 1] = 9
    v["actors"][0, 2, 9] = 0
    full = dc.DecisionEncoder(["10","11"], channels=88, capacity=8, size=64, history=24)
    def snapshots():
        for frame in range(24):
            v["frame"][:] = frame
            v["reset"][:] = frame == 0
            v["actors"][0, 0, 0] = -11. + frame
            v["state"][0, 0] = frame * .1
            yield v
    for frame in snapshots():
        expected = full.encode(frame)["bev"]
    assert expected[0, 69].any()
    for i, name in enumerate(dc.CHANNELS):
        one = dc.DecisionEncoder(["10","11"], channels=[name], capacity=8, size=64, history=24)
        for frame in snapshots():
            actual = one.encode(frame)["bev"]
        np.testing.assert_array_equal(actual, expected[:, i:i+1], err_msg=name)


@pytest.mark.parametrize("device", ["cpu", "cuda-host", "cuda"])
def test_compact_22_planes_history_mask_and_reset(route_map, device):
    if device == "cuda-host" and os.getenv("CARLA_LITE_TEST_HOST_CUDA") != "1":
        pytest.skip("Explicit CUDA host test only")
    if device == "cuda":
        if os.getenv("CARLA_LITE_TEST_CUDA") != "1":
            pytest.skip("Explicit CUDA test only")
        pytest.importorskip("torch")
    ids = (87, 4, 0, 1, 5, 7, 14, 15, 16, 17, 27, 45, 48, 54, 57, 60, 62, 65, 70, 72, 78, 84)
    selection = [dc.CHANNELS[i] if j % 2 else i for j, i in enumerate(ids)]
    v = snapshot()
    v["flags"][0, 0] |= 32 << 9
    v["signal_codes"][0, 1] = 9
    v["actors"][0, 2, 9] = 0
    if device == "cuda-host":
        v = {k: a[:1] for k, a in v.items()}

    def make(channels):
        if device == "cuda-host":
            return dc.DecisionEncoder(["10"], size=64, capacity=8, history=3, horizon=3,
                                      channels=channels, device=device)
        return route_map(channels=channels, device=device)

    def host(a):
        return a.cpu().numpy() if device == "cuda" else a

    full = make(88)
    compact = make(selection)
    try:
        assert compact.channel_ids == ids
        assert compact.channels == tuple(dc.CHANNELS[i] for i in ids)
        for frame in range(22):
            if frame:
                step(v, (True,) if device == "cuda-host" else (True, frame % 2 == 0))
                v["actors"][0, 1, 1] += 0.5
            if frame == 21:
                v["reset"][0] = True
                v["frame"][0] = 0
            ref = full.encode(v)
            obs = compact.encode(v)
            assert compact.policy["bev"] is obs["bev"]
            bev = host(obs["bev"])
            assert bev.flags.c_contiguous and bev.nbytes == len(v["frame"]) * 22 * 64 * 64
            np.testing.assert_array_equal(bev, host(ref["bev"])[:, ids])
            for key in ("mask", "actor_history_mask", "lane_row", "map_bits", "ego_history"):
                np.testing.assert_array_equal(host(obs[key]), host(ref[key]))
            assert bool(bev[0, ids.index(70)].any()) == (frame == 20)
    finally:
        if device == "cuda-host":
            compact._run.close()
            full._run.close()
