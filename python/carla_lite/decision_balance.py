"""Optional static assignment of independent worlds to decision workers."""
from collections.abc import Mapping
import math
from numbers import Integral, Real


def _weights(routes, costs):
    if not isinstance(costs, Mapping):
        raise ValueError("Expected a mapping of route IDs to positive costs")
    ratios = {}
    for key, value in costs.items():
        name = str(key)
        if name in ratios or isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"Expected a unique numeric cost for route {name}")
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError(f"Cost out of range for route {name}") from exc
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"Expected a finite positive cost for route {name}")
        ratios[name] = number.as_integer_ratio()
    required = set(routes)
    missing = required.difference(ratios)
    if missing:
        raise ValueError(f"Missing route costs for {sorted(missing)}")
    # All binary float denominators are powers of two. Exact integer loads
    # make ties stable even after many moves and avoid overflow of finite sums.
    scale = max(ratios[r][1] for r in required)
    return {r: ratios[r][0] * (scale // ratios[r][1]) for r in required}


def _groups(routes, parts):
    bins = [{} for _ in parts]
    for bucket, rows in zip(bins, parts):
        for i in rows:
            bucket.setdefault(routes[i], []).append(i)
    return bins


def _improve(bins, weights, limit, capacity):
    """Move same-route blocks while reducing the sum of squared worker loads."""
    copies = sum(map(len, bins))
    loads = [sum(len(rows) * weights[r] for r, rows in b.items()) for b in bins]
    sizes = [sum(map(len, b.values())) for b in bins]
    # A best-effort constructor, bounded even for highly skewed inputs.
    for _ in range(sum(sizes)):
        best = None
        for src, bucket in enumerate(bins):
            for dst, target in enumerate(bins):
                gap = loads[src] - loads[dst]
                room = min(capacity - sizes[dst], sizes[src] - 1)
                if gap <= 0 or room <= 0:
                    continue
                for r, rows in bucket.items():
                    cost = weights[r]
                    if gap <= cost:
                        continue
                    # Half the load difference is optimal. Also try removing
                    # the entire source copy when the copy budget is tight.
                    end = min(room, len(rows))
                    k = min(end, max(1, gap // (2 * cost)))
                    for take in (k, min(k + 1, end), end):
                        delta = int(r not in target) - int(take == len(rows))
                        work = take * cost
                        if copies + delta > limit or work >= gap:
                            continue
                        gain = work * (gap - work)
                        score = (gain, -delta, -sizes[dst], -src, -dst, r, take)
                        if best is None or score > best[0]:
                            best = score, src, dst, r, take, work, delta
        if best is None:
            break
        _, src, dst, r, take, work, delta = best
        rows = bins[src][r]
        bins[dst].setdefault(r, []).extend(rows[-take:])
        del rows[-take:]
        if not rows:
            del bins[src][r]
        loads[src] -= work
        loads[dst] += work
        sizes[src] -= take
        sizes[dst] += take
        copies += delta
    parts = tuple(tuple(sorted(i for rows in b.values() for i in rows)) for b in bins)
    return (max(loads), copies, max(sizes)), parts


def balanced_rows(route_ids, workers, cost_by_route, *, max_extra_copies=2):
    """Assign rows before world construction using positive per-step costs.

    Count each distinct (worker, route) as one copy. The memory guard also
    caps each worker at ceil(1.25 * mean worlds). Preserve the pool's normal
    partition unless estimated slowest-worker time strictly decreases.
    """
    from .decision_pool import _partition

    if isinstance(route_ids, (str, bytes)):
        raise ValueError("Expected a sequence of route IDs")
    routes = tuple(map(str, route_ids))
    n = len(routes)
    if isinstance(workers, bool) or not isinstance(workers, Integral) or not 1 <= workers <= n:
        raise ValueError("Expected 1 to N workers for N nonempty routes")
    if (isinstance(max_extra_copies, bool) or not isinstance(max_extra_copies, Integral)
            or max_extra_copies < 0):
        raise ValueError("Expected a nonnegative integer copy budget")
    workers = int(workers)
    weights = _weights(routes, cost_by_route)
    default = _partition(routes, workers)
    if workers in (1, n) or len(set(weights.values())) == 1:
        return default
    capacity = (5 * n + 4 * workers - 1) // (4 * workers)
    baseline = _groups(routes, default)
    limit = sum(map(len, baseline)) + int(max_extra_copies)
    peak = max(sum(weights[routes[i]] for i in rows) for rows in default)
    if peak * workers == sum(weights[r] for r in routes):
        return default
    candidates = [_improve(baseline, weights, limit, capacity)]
    # Without a local town index the default can scatter every route across
    # every worker. Also try compact blocks so repeated maps stay together.
    order = sorted(range(n), key=lambda i: (-weights[routes[i]], routes[i]))
    compact = tuple(tuple(sorted(order[n*j//workers:n*(j+1)//workers])) for j in range(workers))
    if compact != default:
        groups = _groups(routes, compact)
        if sum(map(len, groups)) <= limit:
            candidates.append(_improve(groups, weights, limit, capacity))
    score, rows = min(candidates)
    return rows if score[0] < peak else default
