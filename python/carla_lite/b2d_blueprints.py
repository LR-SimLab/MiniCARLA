"""Offline Bench2Drive background model selection, independent per episode.

Random: BackgroundBlueprints(**build_catalog(world), available=asset_ids).
Call batch(n) for each original request_new_batch_actors, even if n=0, or
begin_batch() then choose(batch=True) per requested slot. Draw before checking
spawn success. Single _spawn_actor uses choose(), _spawn_source_actor uses
choose(source=True). If scenario draws share CDP's stream, use .rng and
.shuffle_spawn_points() for their respective calls, in their original order.

Explicit: BackgroundBlueprints(assignments=[type_id, ...]) consumes only
the caller's pre-aligned model IDs in request order. No state/trajectory input.
"""
import ast
from functools import lru_cache
from fnmatch import fnmatchcase
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[2]/".sources/Bench2Drive/scenario_runner/srunner"
FILES = {
    "scenariomanager/carla_data_provider.py": "672f7ca4d3e919b2432e4ac54093306043f80c04be2a04d1936770d89465f46b",
    "scenarios/background_activity.py": "c21cb9381323fd0ce26ad7afd4b7ea67e0e06d570ad68db63c91a00b8ec2adf6",
}


def _source(name, cls):
    path = ROOT/name
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FILES[name]:
        raise RuntimeError(f"Unexpected Bench2Drive revision: {path}")
    return next(node for node in ast.parse(raw, filename=str(path)).body
                if isinstance(node, ast.ClassDef) and node.name == cls)


@lru_cache(maxsize=1)
def _original():
    name = "scenariomanager/carla_data_provider.py"
    provider = _source(name, "CarlaDataProvider")
    seed = next(ast.literal_eval(n.value) for n in provider.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "_random_seed")
    methods = [n for n in provider.body if isinstance(n, ast.FunctionDef)
               and n.name in ("create_blueprint", "generate_spawn_points")]
    for fn in methods:
        fn.decorator_list = []
    code = compile(ast.Module(body=methods, type_ignores=[]), str(ROOT/name), "exec")
    behavior = _source("scenarios/background_activity.py", "BackgroundBehavior")
    attrs = next(ast.literal_eval(n.value) for n in ast.walk(behavior) if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "attr", None) == "_attribute_filter")
    single = next(ast.literal_eval(n.value) for fn in behavior.body if getattr(fn, "name", "") == "_spawn_actor"
                  for n in ast.walk(fn) if isinstance(n, ast.keyword) and n.arg == "attribute_filter")
    return code, seed, attrs, single


class _Blueprint:
    def __init__(self, row):
        self.id = row["id"]
        self.attrs = {}
        for key in ("base_type", "special_type", "has_lights", "has_dynamic_doors", "generation"):
            if key not in row:
                continue
            value = row[key]
            if key in ("has_lights", "has_dynamic_doors"):
                if type(value) is not bool:
                    raise ValueError(f"{key} must be a boolean")
                self.attrs[key] = NS(type=bool, as_bool=lambda v=value: v)
            elif key == "generation":
                if type(value) is not int:
                    raise ValueError("generation must be an integer")
                self.attrs[key] = NS(type=int, as_int=lambda v=value: v)
            else:
                if not isinstance(value, str):
                    raise ValueError(f"{key} must be a string")
                self.attrs[key] = NS(type=str, as_str=lambda v=value: v)
        if row.get("colors") is not None:
            self.attrs["color"] = NS(recommended_values=list(row["colors"]))
        self.color = None

    def has_attribute(self, key):
        return key in self.attrs

    def get_attribute(self, key):
        return self.attrs[key]

    def set_attribute(self, key, value):
        if key == "color":
            self.color = str(value)


def _model_id(value):
    if not isinstance(value, str) or not value.startswith("vehicle.") or "*" in value:
        raise ValueError(f"Expected an exact vehicle type_id: {value!r}")
    return value


def _provider(models, rng, spawn_count):
    def filtered(pattern):
        # The car catalog contains IDs in CARLA filter order. A second
        # wildcard is legal (BlockedIntersection uses "vehicle.*.*").
        return [bp for bp in models if fnmatchcase(bp.id,pattern)]

    # Location-independent CDP code needs the exact count, not the transforms.
    provider = NS(_rng=rng, _world=None, _blueprint_library=NS(filter=filtered),
                  get_map=lambda world: NS(get_spawn_points=lambda: range(spawn_count)))
    env = dict(CarlaDataProvider=provider,
               carla=NS(ActorAttributeType=NS(Bool=bool, Int=int, Float=float, String=str)))
    exec(_original()[0], env)
    return env["create_blueprint"], env["generate_spawn_points"]


def scenario_creator(catalog, rng):
    """Share the initialized CDP stream, without a second set_world shuffle."""
    return _provider([_Blueprint(row) for row in catalog], rng, 0)[0]


class BackgroundBlueprints:
    """Catalog order is significant. Filtering by available assets changes the RNG stream."""

    def __init__(self, catalog=None, *, spawn_count=None, seed=None, rng=None,
                 available=None, assignments=None):
        if (assignments is None) == (catalog is None):
            raise ValueError("Provide either assignments or catalog")
        if rng is not None and seed is not None:
            raise ValueError("Specify either seed or shared RandomState")
        self.history = []
        self._batch_index = -1
        self._position = 0
        self._assignments = None
        allowed = None if available is None else {_model_id(item) for item in available}
        self.evidence = dict(mode="assigned" if assignments is not None else "random",
                             available=sorted(allowed) if allowed is not None else None,
                             excluded_ids=[], shuffles=0, batches=0, draws=0)
        if assignments is not None:
            self._assignments = tuple(_model_id(v) for v in assignments)
            if allowed is not None and not set(self._assignments) <= allowed:
                raise ValueError("Explicit assignment requires an unavailable vehicle")
            self.rng = rng
            return
        if not isinstance(spawn_count, int) or spawn_count < 0:
            raise ValueError("Random mode needs the original map spawn_count")
        _, default_seed, self._batch_filter, self._single_filter = _original()
        seed = default_seed if seed is None else seed
        self.rng = np.random.RandomState(seed) if rng is None else rng
        if not isinstance(self.rng, np.random.RandomState):
            raise TypeError("Bench2Drive uses numpy.random.RandomState")
        models, seen = [], set()
        for row in catalog:
            key = _model_id(row["id"])
            if key in seen:
                raise ValueError(f"Duplicate blueprint {key}")
            seen.add(key)
            if allowed is not None and key not in allowed:
                self.evidence["excluded_ids"].append(key)
                continue
            models.append(_Blueprint(row))
        if not models:
            raise ValueError("No available vehicle blueprints")
        self.evidence.update(seed=int(seed) if rng is None else None, spawn_count=spawn_count,
                             sources=dict(FILES), catalog_ids=[bp.id for bp in models],
                             batch_filter=dict(self._batch_filter), single_filter=dict(self._single_filter))

        self._create, self._shuffle = _provider(models, self.rng, spawn_count)
        self.shuffle_spawn_points()  # CarlaDataProvider.set_world

    @property
    def remaining(self):
        return None if self._assignments is None else len(self._assignments)-len(self.history)

    def shuffle_spawn_points(self):
        if self._assignments is None:
            self._shuffle()
            self.evidence["shuffles"] += 1

    def begin_batch(self):
        self.shuffle_spawn_points()
        self._batch_index += 1
        self._position = 0
        self.evidence["batches"] += 1

    def choose(self, *, batch=False, source=False):
        if source and batch:
            raise ValueError("Source actor is a single request")
        if batch and self._batch_index < 0:
            raise RuntimeError("Call begin_batch() before selecting batch slots")
        if self._assignments is not None:
            if not self.remaining:
                raise IndexError("Background assignment list exhausted")
            model, color = self._assignments[len(self.history)], None
        else:
            attrs = self._batch_filter if batch or source else self._single_filter
            bp = self._create("vehicle.*", "background", attribute_filter=attrs)
            model, color = bp.id, bp.color
        self.history.append(dict(type_id=model, color=color, source=source,
                                 batch=self._batch_index if batch else None,
                                 slot=self._position if batch else None))
        self.evidence["draws"] += 1
        if batch:
            self._position += 1
        return model

    def batch(self, n):
        if not isinstance(n, int) or n < 0:
            raise ValueError("Invalid number of requested slots")
        if self.remaining is not None and self.remaining < n:
            raise IndexError("Insufficient background assignments for batch")
        self.begin_batch()
        return [self.choose(batch=True) for _ in range(n)]
