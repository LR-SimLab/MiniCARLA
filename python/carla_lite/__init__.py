"""MiniCARLA decision interface. Importing it does not start a simulator."""
__version__ = "0.1.0"


def make_env(**kwargs):
    if "route_ids" not in kwargs:
        raise TypeError("Provide route_ids, a sequence of Bench2Drive route IDs")
    return make_decision(**kwargs)


def make_decision(route_ids, *, backend="mini", channels=88, size=128, **kwargs):
    """Common decision-only API. A live CARLA server owns one world."""
    if backend=="mini":
        kwargs.setdefault("native_lane_criteria",True)
        return make_mini(route_ids,channels=channels,size=size,**kwargs)
    if backend=="carla":
        from .decision_live import LiveCarla
        return LiveCarla(route_ids,channels=channels,size=size,**kwargs)
    raise ValueError("Expected decision backend 'mini' or 'carla'")


def make_mini(route_ids, **kwargs):
    """Decision-only Mini CARLA with independent original PhysX worlds."""
    from .decision import MiniCarla
    return MiniCarla(route_ids, **kwargs)
