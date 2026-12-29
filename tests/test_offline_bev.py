"""CPU integration check for the public synthetic scene."""
import os
from pathlib import Path
import runpy
import struct
import zlib

import numpy as np
import pytest

from carla_lite.decision import CHANNELS, DecisionEncoder


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "offline_bev.py"


def test_synthetic_bev(tmp_path):
    demo = runpy.run_path(str(EXAMPLE))
    bev = demo["encode_demo"]()
    assert bev.shape == (88, 128, 128)
    assert bev.dtype == np.uint8
    planes = dict(zip(CHANNELS, bev))
    for name in ("ego", "vehicle", "pedestrian", "crosswalk", "red", "nav_follow",
                 "route_red", "ego_1000ms", "vehicle_500ms", "pedestrian_200ms"):
        assert planes[name].max() == 255, name
    np.testing.assert_array_equal(planes["route_red"], planes["red"] & planes["route"])
    assert not planes["green"].any()
    assert planes["ego"][64, 64] == 255
    assert planes["ego_1000ms"][76, 64] == 255  # 6 m behind at 0.5 m/px
    assert planes["velocity_forward"][planes["vehicle"] > 0].min() == 134

    target = tmp_path / "preview.png"
    rgb = demo["preview"](bev)
    demo["write_png"](target, rgb)
    png = target.read_bytes()
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert struct.unpack(">II", png[16:24]) == (128, 128)
    size, kind = struct.unpack(">I4s", png[33:41])
    assert kind == b"IDAT"
    raw = zlib.decompress(png[41:41 + size])
    rows = np.frombuffer(raw, np.uint8).reshape(128, 385)
    assert not rows[:, 0].any()
    np.testing.assert_array_equal(rows[:, 1:].reshape(rgb.shape), rgb)


def test_selected_planes_and_independent_shard():
    demo = runpy.run_path(str(EXAMPLE))
    # Deliberately omit red. The selected route_red plane still depends on it.
    names = (
        "route_red", "drivable", "route", "ego", "vehicle", "pedestrian",
        "crosswalk", "sidewalk", "marking", "broken", "speed_limit",
        "velocity_forward", "velocity_right", "actor_heading_cos", "actor_heading_sin",
        "vehicle_500ms", "ego_1000ms", "pedestrian_200ms",
        "nav_follow", "nav_limit", "nav_heading_cos", "nav_ahead",
    )
    selected = [CHANNELS.index(name) for name in names]
    kwargs = dict(size=128, capacity=3, mpp=.5, cell=.5, map_provider=demo["straight_road"],
                  ego_box=dict(location=(0, 0, .75), extent=(2, 1, .75)))
    full = DecisionEncoder(["demo"], channels=88, **kwargs)
    subset = DecisionEncoder(["demo"], channels=names, **kwargs)
    assert subset.channels == names
    assert len(names) == 22
    for frame in range(21):
        view = demo["snapshot"](frame)
        expected = full.encode(view)["bev"][:, selected]
        actual = subset.encode(view)
        np.testing.assert_array_equal(actual["bev"], expected)
    assert actual["weather_mask"].shape == (1, 14)
    assert not actual["weather_mask"].any()
    assert (actual["weather"] == -1).all()

    worker = subset.shard([0])
    assert np.shares_memory(worker.lanes, subset.lanes)
    assert worker.channels == names
    first = worker.encode(demo["snapshot"](0))
    age = names.index("ego_1000ms")
    assert not first["bev"][0, age].any()
    assert actual["bev"][0, age].any()
    for frame in range(1, 21):
        replay = worker.encode(demo["snapshot"](frame))
    np.testing.assert_array_equal(replay["bev"], expected)


@pytest.mark.parametrize("channels", [16, 48, 88])
def test_cuda_host_synthetic_history(channels):
    if os.getenv("CARLA_LITE_TEST_HOST_CUDA") != "1":
        pytest.skip("Set CARLA_LITE_TEST_HOST_CUDA=1 to exercise CUDA to NumPy")
    demo = runpy.run_path(str(EXAMPLE))
    kwargs = dict(size=128, channels=channels, capacity=3, mpp=.5, cell=.5,
                  map_provider=demo["straight_road"],
                  ego_box=dict(location=(0, 0, .75), extent=(2, 1, .75)))
    cpu = DecisionEncoder(["demo"], device="cpu", **kwargs)
    gpu = DecisionEncoder(["demo"], device="cuda-host", **kwargs)
    try:
        for frame in [*range(21), 0]:
            v = demo["snapshot"](frame)
            a, b = cpu.encode(v), gpu.encode(v)
            for key in ("bev", "map_mask", "actor_history_mask", "lane_row", "weather_mask"):
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    finally:
        gpu._run.close()


@pytest.mark.parametrize("bad", ["layout", "offset", "lane", "segment", "dtype"])
def test_custom_atlas_rejects_invalid_references(bad):
    def invalid_map(*args):
        layout = np.array([[0, 0, 1, 1, 0, 0, 0, 1]], np.int32)
        offsets = np.array([0, 1], np.int32)
        spans = np.zeros((1, 4), np.int32)
        lanes = np.zeros((1, 24), np.float32)
        trace = np.zeros((1, 16), np.float32)
        if bad == "layout":
            layout[0, 2] = 2
        elif bad == "offset":
            offsets[1] = 2
        elif bad == "lane":
            spans[0, 3] = 1
        elif bad == "segment":
            spans[0, 3] = -3
        else:
            lanes = lanes.astype(np.float64)
        return (layout, offsets, spans, lanes, trace), {"demo": {}}

    with pytest.raises(ValueError, match="atlas"):
        DecisionEncoder(["demo"], map_provider=invalid_map,
                        ego_box=dict(location=(0, 0, .75), extent=(2, 1, .75)))
