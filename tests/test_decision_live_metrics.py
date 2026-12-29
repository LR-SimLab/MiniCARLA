"""Synthetic paired uint8 planes only. No CARLA client, renderer or CUDA."""
import base64
import csv
import json
from pathlib import Path
import re
import sys
import zlib

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from decision_live_metrics import AREA, Metrics


def planes():
    return np.zeros((88, 128, 128), np.uint8)


def test_union_and_disagreement_are_pixel_weighted_and_safe_for_uint8(tmp_path):
    m = Metrics(tmp_path, title="24721 <test>")
    a, b = planes(), planes()
    a[4, 0, :4] = [255, 0, 1, 4]
    b[4, 0, :4] = [0, 255, 254, 4]
    a[12, 0, 0] = b[12, 0, 0] = 100
    m.add(7, a, b)
    a.fill(0)
    b.fill(0)
    a[4, 1, :6] = b[4, 1, :6] = 1
    m.add(8, a, b)
    metrics = m.finish()
    assert json.loads((tmp_path/"metrics.json").read_bytes()) == metrics
    v = metrics["channels"][4]
    assert (v["name"], v["status"], v["worst_frame"], v["first_diff"]) == ("vehicle", "different", 7, 7)
    assert v["live_only"] == v["mini_only"] == v["value_diff"] == 1
    assert v["different"] == 3 and v["union"] == 10
    assert v["live_nonzero"] == v["mini_nonzero"] == 9
    assert v["union_mismatch"] == 3/10
    assert v["mae"] == 763/(2*AREA)
    assert v["union_mae"] == 763/10
    assert v["different_frames"] == v["equal_active_frames"] == 1
    assert metrics["channels"][12]["status"] == "equal"
    assert metrics["channels"][12]["empty_frames"] == 1
    assert metrics["overall"]["union_mismatch"] == 3/11
    assert metrics["overall"]["mismatch_rate"] == 3/(88*2*AREA)
    assert sum(g["pixels"] for g in metrics["groups"].values()) == 88*2*AREA
    assert sum(g["different"] for g in metrics["groups"].values()) == 3
    for name, expected in (("channels", 88), ("frame_channels", 176), ("frames", 2),
                           ("groups", len(metrics["groups"]))):
        with (tmp_path/f"{name}.csv").open(encoding="utf-8-sig") as f:
            assert len(list(csv.DictReader(f))) == expected
    html = (tmp_path/"performance.html").read_text(encoding="utf8")
    assert "24721 &lt;test&gt;" in html
    # Worst pair must outlive caller's subsequent in-place reset of both planes.
    image = base64.b64decode(re.search(r'data:image/png;base64,([^"]+)', html)[1])
    assert image.startswith(b"\x89PNG\r\n\x1a\n")
    start = image.index(b"IDAT")+4
    pixels = zlib.decompress(image[start:])
    assert len(pixels) == (128*3*3+1)*128
    assert pixels[1+256*3:1+259*3] == bytes((49,216,255,255,176,55,254,87,152))


def test_empty_support_is_not_active_agreement(tmp_path):
    m = Metrics(tmp_path)
    m.add(0, planes(), planes())
    result = m.finish()
    assert not result["examples"]
    assert all(v["status"] == "empty" and v["union_mismatch"] is None
               for v in result["channels"])
    overall = result["overall"]
    assert overall["first_diff"] is None and overall["worst_frame"] is None
    assert overall["mae"] == 0 and overall["union_mae"] is None
    assert overall["equal_active_frames"] == 0


def test_reject_misaligned_and_malformed_inputs(tmp_path):
    m = Metrics(tmp_path)
    a = planes()
    with pytest.raises(ValueError):
        m.finish()
    for i, b in [(-1, a), (1., a), (False, a), (0, a[:22]), (0, a.astype(np.int8))]:
        with pytest.raises(ValueError):
            m.add(i, a, b)
    m.add(0, a, a)
    for bad in (0, 2):
        with pytest.raises(ValueError):
            m.add(bad, a, a)
    m.add(1, a, a)
    assert m.finish()["frames"] == 2
