# Supplying a scene to the BEV encoder

The encoder consumes a static route atlas once and a world snapshot per tick.
The caller owns the clock, the actors and the simulation. Encoding a snapshot
advances observation history only. The example supplies all geometry and motion
in memory and uses the native CPU encoder.

## Inspect a complete observation

After building the CPU extension, run these commands from the repository root
in a POSIX shell.

```sh
export PYTHONPATH=python:tools
python examples/offline_bev.py --png offline_bev.png --npy offline_bev.npy
```

The [example](../examples/offline_bev.py) feeds frames 0 through 20 at
20 Hz. The PNG overlays a few masks. Cyan marks the ego car, amber the lead
car, pink the pedestrian and red the signal line. The NPY file keeps all
88 planes from the last frame in a single `uint8[88,128,128]` array.
An empty channel is expected when its feature is absent.

## Select channels

The following snippet runs from the repository root with the same Python path.
It requests an example subset of 22 channels. Replace the tuple with the names
or integer IDs your consumer needs.

```python
from examples.offline_bev import snapshot, straight_road
from carla_lite.decision import DecisionEncoder

names = (
    "route_red", "drivable", "route", "ego", "vehicle", "pedestrian",
    "crosswalk", "sidewalk", "marking", "broken", "speed_limit",
    "velocity_forward", "velocity_right", "actor_heading_cos", "actor_heading_sin",
    "vehicle_500ms", "ego_1000ms", "pedestrian_200ms",
    "nav_follow", "nav_limit", "nav_heading_cos", "nav_ahead",
)
encoder = DecisionEncoder(
    ["demo"], device="cpu", size=128, mpp=.5, cell=.5, capacity=3,
    channels=names, map_provider=straight_road,
    ego_box=dict(location=(0, 0, .75), extent=(2, 1, .75)),
)
for frame in range(21):
    observation = encoder.encode(snapshot(frame))
bev = observation["bev"].copy()
assert bev.shape == (1, 22, 128, 128)
assert encoder.channels == names
```

Only the integers `16`, `48` and `88` denote presets. For a custom selection
use a nonempty tuple or list of unique IDs or names. Order is preserved.
Selected planes use the 88-channel semantics even if their dependencies are
omitted. For example, `route_red` still works without requesting `red`.

The batch output has shape `[N, C, H, H]`. Pixels point forward toward the top
and right toward increasing columns. At `mpp=.5` each 128-pixel side covers
64 metres. Binary masks use 0 and 255. Speed limits use four counts per m/s.
Velocity components use 128 for zero and three counts per m/s. Heading
components use 128 plus 127 times the sine or cosine. These quantities are
clipped and quantized. Read them under the appropriate occupancy or validity
mask. Zero can mean that the feature is unavailable.

The encoder reuses output buffers. Copy any array you need after the next
call. A CPU worker created with `encoder.shard([0])` shares the static atlas
and owns its observation history. Start the worker at a reset frame.
Unavailable weather fields have value -1 and a false `weather_mask` entry.

## Channel order

IDs are zero-based. Names within each row are in increasing ID order.
The complete machine-readable sequence is `carla_lite.decision.CHANNELS`.

| IDs | Group | Names |
| --- | --- | --- |
| 0–7 | Road and occupancy | `drivable`, `route`, `marking`, `ego`, `vehicle`, `pedestrian`, `bicycle`, `obstacle` |
| 8–14 | Works, lights and speeds | `construction`, `red`, `yellow`, `green`, `speed_limit`, `velocity_right`, `velocity_forward` |
| 15–19 | Trails and vehicle state | `ego_history`, `actor_history`, `brake_lights`, `open_door`, `emergency` |
| 20–28 | Road regions | `sidewalk`, `crosswalk`, `bike_lane`, `shoulder`, `parking`, `median`, `junction`, `change_left`, `change_right` |
| 29–37 | Markings and traffic control | `solid`, `broken`, `yellow_marking`, `curb`, `stop`, `yield`, `speed_sign`, `signal_off`, `signal_unknown` |
| 38–42 | Static geometry | `vegetation`, `pole`, `fence`, `building`, `wall` |
| 43–47 | Lane attributes | `elevation`, `heading_cos`, `heading_sin`, `pitch`, `speed_valid` |
| 48–55 | Vehicle details and actor heading | `left_blinker`, `right_blinker`, `reverse`, `vehicle_lights_unknown`, `parked_mesh`, `door_panel`, `actor_heading_cos`, `actor_heading_sin` |
| 56–59 | Vehicle light association | `vehicle_at_light`, `vehicle_red`, `vehicle_yellow`, `vehicle_green` |
| 60–63 | 4 ticks ago | `ego_200ms`, `vehicle_200ms`, `pedestrian_200ms`, `bicycle_200ms` |
| 64–67 | 10 ticks ago | `ego_500ms`, `vehicle_500ms`, `pedestrian_500ms`, `bicycle_500ms` |
| 68–71 | 20 ticks ago | `ego_1000ms`, `vehicle_1000ms`, `pedestrian_1000ms`, `bicycle_1000ms` |
| 72–77 | Route commands | `nav_left`, `nav_right`, `nav_straight`, `nav_follow`, `nav_change_left`, `nav_change_right` |
| 78–81 | Route geometry and limit | `nav_heading_cos`, `nav_heading_sin`, `nav_ahead`, `nav_limit` |
| 82–87 | Control masks intersecting the route | `route_stop`, `route_yield`, `route_red`, `route_yellow`, `route_green`, `route_signal_unknown` |

The time labels assume a 50 ms simulation step. Route intersections describe
spatial overlap. A decision policy still has to determine priority.

## Per-tick snapshot

Use NumPy arrays. Keep a batch dimension even for one world. Here `N` is
the number of route IDs and `A` is the configured actor capacity. Positions
are in world metres, linear velocities in world m/s and angles in radians.
Positive yaw turns the forward x axis toward positive y. The ego box uses a
vehicle-local centre offset and half extents along x, y and z.

| Key | dtype and shape | Meaning |
| --- | --- | --- |
| `state` | float32 [N,7] | x, y, z, yaw, vx, vy, yaw rate in rad/s |
| `control` | float32 [N,3] | steer, throttle, brake |
| `actors` | float32 [N,A,10] | box centre x, y, z, yaw, vx, vy, half length, half width, kind, phase |
| `ids` | int64 [N,A] | Stable positive actor ID, negative signal-line ID, zero padding |
| `flags` | int32 [N,A] | Per-actor state bits |
| `signal_codes` | int32 [N,A+1], optional | Ego first, then one controller code per actor slot |
| `count` | int32 [N] | Number of occupied leading slots, including signal lines |
| `index` | int32 [N] | Current zero-based sample within the route trace |
| `limit` | float32 [N] | Ego speed limit in m/s |
| `frame` | int32 [N] | Episode tick, starting at zero and below 2²⁴ |
| `changed`, `reset` | bool [N] each | Advance this row, clear this row's history |
| `active`, `done`, `collision` | bool [N] each | Caller-supplied episode diagnostics |

Start every row with `changed=True`, `reset=True`, `frame=0`. Increment the
frame by one on each changed tick and clear reset. Paused rows retain their
frame number. Zero-fill unused slots and supply finite values throughout.
Keep moving actor IDs stable when compacting slots so trails follow identities.

Actor kinds 1 through 6 denote vehicle, pedestrian, bicycle, obstacle,
construction and signal line. Line phases 0 through 4 denote red, yellow,
green, off and unknown. Signal line ID `-(anchor_index + 1)` uses a zero-based
anchor index. A vehicle controller code of zero indicates missing information.
For an observed controller, use `phase + 1` in bits 0–2, set bit 3 if linked
and store the positive anchor reference in bits 4 and above when available.
The reference must fit within capacity. A signal line paints a spatial mask.
Vehicle controller codes separately describe which vehicle is at a light.

Actor flag bit numbers start at zero. Use bit 0 for brake lights, 1 for an
open door, 5 for emergency status, 13 for the right blinker, 14 for the left
blinker, 15 for reverse, 20 for unavailable vehicle lights, 21 for a parked
mesh and 22 for a door panel.

## Static atlas contract

The callable `map_provider(route_ids, margin, cell, cache_dir)` returns
`((layout, offsets, spans, lanes, trace), evidence)`. Supply evidence keyed
by route ID, for example `{"demo": {"synthetic": True}}`. The example ignores
the cache directory. Margin and cell size are in metres. The same atlas can
serve many frames.

These are low-level native inputs. Use C-contiguous arrays with the exact
dtypes below. Validate the sizes, ranges, monotonic offsets and every index
before handing custom data to the native encoder. Keep arrays immutable while
in use. Use only trusted data sources.

| Array | dtype and shape | Contents |
| --- | --- | --- |
| `layout` | int32 [N,8] | origin cell x, origin cell y, width, height, first cell, first lane, first trace row, trace length |
| `offsets` | int32 [total cells + 1] | Cumulative span counts, starting at 0 and ending at the total number of spans |
| `spans` | int32 [total spans,4] | low z and high z as float32 bit patterns, flag word, local lane or route reference |
| `lanes` | float32 [lane rows,24] | Sampled lane attributes |
| `trace` | float32 [route rows,16] | Ordered route samples, at least one per route |

For a world point, compute `ix = floor(x/cell) - origin_x` and similarly
for y. Within the grid, `i = first_cell + iy * width + ix`. Read
`spans[offsets[i]:offsets[i+1]]`. Multiple spans allow overlapping decks.
Write heights through `spans.view(np.float32)[:, :2]` to preserve the binary
layout. The final word selects a local lane for nonnegative values, a plain
feature for -1, or a route segment for `-2 - local_trace_index`. Mark route
cells with a separate segment span so the lane remains available.

The atlas flag word uses the following bit positions. These are independent
of the output plane IDs.

| Bits | Features in ascending order |
| --- | --- |
| 0–6 | road, sidewalk, bike lane, shoulder, parking, median, crosswalk |
| 7–14 | junction, change left, change right, marking, solid, broken, yellow, curb |
| 15–18 | stop, yield, speed sign, obstacle |
| 19–26 | vegetation, pole, fence, building, wall, query only, other strip, light reference |

Lane columns in order are `x, y, z, yaw, width, limit_mps, pitch, change, s,
mu, mu_valid, speed_valid, road_id, section_id, lane_id, junction_id,
left_type, left_color, left_width, right_type, right_color, right_width,
sample, reserved`.

Trace columns in order are `x, y, z, yaw, width, limit_mps, pitch, command,
road_id, section_id, lane_id, junction_id, distance, change, speed_valid,
sample`. Use ascending cumulative distance in metres and approximately
one-metre sample spacing for the reference-deck lookup. Commands 1 through 6
select left, right, straight, lane follow, change left and change right.
Use zero when no command applies. Set `speed_valid` to 1 when a limit is
available. For a minimal working atlas see `straight_road` in the example.
