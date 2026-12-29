"""Encode one second of synthetic snapshots with the native CPU BEV encoder.

The route, actor motion and signal are scripted inputs. This example exercises
the observation interface only. It needs NumPy and the built _decision module.
"""
import argparse
from pathlib import Path
import struct
import zlib

import numpy as np

from carla_lite.decision import CHANNELS, DecisionEncoder


def straight_road(route_ids, margin, cell, cache_dir):
    """Build a flat two-lane atlas with a crossing at x=23 m."""
    if tuple(route_ids) != ("demo",):
        raise ValueError("The example supplies a single route named demo")
    radius = int(np.ceil((40 + margin) / cell))
    side = 2 * radius
    axis = (np.arange(side) - radius + 0.5) * cell
    x, y = np.meshgrid(axis, axis)
    road = (y >= -6) & (y < 2)
    sidewalk = ((y >= -8) & (y < -6)) | ((y >= 2) & (y < 4))
    crossing = road & (abs(x - 23) < 1.5)
    divider = road & (abs(y + 2) <= cell / 2) & (x % 6 < 3)
    on_route = (abs(y) < 2) & (x >= 0) & (x < 40)

    # Native map flags for road, sidewalk, crosswalk, marking and broken line.
    bits = road.astype(np.int32)
    bits[sidewalk] |= 1 << 1
    bits[crossing] |= 1 << 6
    bits[divider] |= (1 << 10) | (1 << 12)
    lanes = np.zeros((2, 24), np.float32)
    lanes[:, 1] = [0, -4]
    lanes[:, 4:6] = [4, 10]  # width and speed limit in SI units
    lanes[:, 11] = 1
    lanes[:, 22] = [0, 1]
    trace = np.zeros((41, 16), np.float32)
    trace[:, 0] = trace[:, 12] = trace[:, 15] = np.arange(41)
    trace[:, 4:6] = [4, 10]
    trace[:, 7] = 4  # lane follow
    trace[:, 14] = 1

    # Each cell has a surface span and optionally a forward route segment.
    # Both z bounds are zero. Negative IDs below -1 encode segment indices.
    offsets = np.zeros(side * side + 1, np.int32)
    np.cumsum(1 + on_route.ravel(), out=offsets[1:])
    spans = np.zeros((offsets[-1], 4), np.int32)
    surface = offsets[:-1].reshape(x.shape)
    spans[surface, 2] = bits
    spans[surface, 3] = np.where(road, y < -2, -1)
    spans[surface[on_route] + 1, 3] = -2 - np.floor(x[on_route]).astype(np.int32)
    layout = np.array([[-radius, -radius, side, side, 0, 0, 0, len(trace)]], np.int32)
    return (layout, offsets, spans, lanes, trace), {"demo": {"synthetic": True}}


def snapshot(frame):
    """One world, x forward and y right. Actor rows use world coordinates."""
    t = frame / 20
    actors = np.array([[
        # x, y, z, yaw, vx, vy, half length, half width, kind, phase
        [15 + 2*t, 0, 0, 0, 2, 0, 2, 1, 1, 0],  # lead car
        [23, 2 - 1.5*t, 0, -np.pi/2, 0, -1.5, .35, .35, 2, 0],
        [20, 0, 0, 0, 0, 0, .3, 2, 6, 0],  # red signal line
    ]], np.float32)
    return dict(
        state=np.array([[6*t, 0, 0, 0, 6, 0, 0]], np.float32),
        control=np.zeros((1, 3), np.float32), actors=actors,
        ids=np.array([[1, 2, -1]], np.int64), flags=np.zeros((1, 3), np.int32),
        frame=np.array([frame], np.int32), index=np.array([int(6*t)], np.int32),
        count=np.array([3], np.int32), limit=np.array([10], np.float32),
        reset=np.array([frame == 0]), changed=np.array([True]),
        active=np.array([True]), collision=np.array([False]), done=np.array([False]),
    )


def make_demo_encoder():
    return DecisionEncoder(
        ["demo"], channels=88, size=128, mpp=.5, cell=.5, capacity=3,
        device="cpu", threads=1, map_provider=straight_road,
        ego_box=dict(location=(0, 0, .75), extent=(2, 1, .75)),
    )


def encode_demo():
    encoder = make_demo_encoder()
    for frame in range(21):
        observation = encoder.encode(snapshot(frame))
    return observation["bev"][0].copy()


def preview(bev):
    """Composite selected masks in drawing order, with forward pointing up."""
    rgb = np.full((*bev.shape[1:], 3), (17, 26, 40), np.uint8)
    palette = {
        "sidewalk": (73, 87, 106), "drivable": (41, 55, 72),
        "route": (19, 108, 105), "marking": (218, 226, 237),
        "crosswalk": (151, 169, 189), "ego_history": (54, 129, 186),
        "actor_history": (183, 114, 65), "red": (252, 69, 87),
        "vehicle": (255, 184, 69), "pedestrian": (246, 100, 224),
        "ego": (95, 219, 255),
    }
    for name, color in palette.items():
        rgb[bev[CHANNELS.index(name)] != 0] = color
    return rgb


def write_png(path, rgb):
    """Write unfiltered 8-bit RGB scanlines using only the standard library."""
    def chunk(name, data):
        return (struct.pack(">I", len(data)) + name + data
                + struct.pack(">I", zlib.crc32(name + data)))

    height, width, _ = rgb.shape
    header = struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)
    rows = b"".join(b"\x00" + row.tobytes() for row in rgb)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", type=Path, default=Path("offline_bev.png"))
    parser.add_argument("--npy", type=Path, help="also save the full C x H x W tensor")
    args = parser.parse_args()
    bev = encode_demo()
    write_png(args.png, preview(bev))
    if args.npy:
        np.save(args.npy, bev, allow_pickle=False)
    print("BEV", bev.shape, bev.dtype, "preview", args.png)
    print("Nonempty channels", ", ".join(k for k, plane in zip(CHANNELS, bev) if plane.any()))
