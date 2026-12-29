"""Small read-only CARLA snapshot. No server or client initialization on import."""


def build_catalog(world):
    """Return JSON-safe kwargs for BackgroundBlueprints in original filter order.

    Filtering the library constructs a new unordered map in LibCarla. Iterating
    that result directly, without sorting, preserves CDP's choice indices.
    """
    catalog = []
    for bp in world.get_blueprint_library().filter("vehicle.*"):
        row = {"id": bp.id}
        for name in ("base_type", "special_type", "has_lights"):
            if bp.has_attribute(name):
                attr = bp.get_attribute(name)
                row[name] = attr.as_bool() if name == "has_lights" else attr.as_str()
        if bp.has_attribute("color"):
            row["colors"] = list(bp.get_attribute("color").recommended_values)
        catalog.append(row)
    return {"catalog": catalog, "spawn_count": len(world.get_map().get_spawn_points())}
