"""Restore LibCarla junction iteration order at the ScenarioRunner API boundary.

World.cpp::GetTrafficLightsInJunction traverses Junction::GetControllers
and Controller::GetSignals. Both are std::set of std::string (RoadTypes.h).
This determines Python dict insertion and RPC submission order only. Group
cycling, stop waypoint order and async RPC completion order are separate.
"""


def order_commands(nodes, refs, states, evidence=None):
    """Order validated, actor-deduplicated commands for one freezer at bind time.

    Preserve the original mapping if the waypoint cache cannot establish the
    full junction. Never create a command for an unobserved signal.
    """
    anchors = [lamp.info for lamp in refs]
    junctions = {str(row.get("junction_id")) for row in anchors}
    jid = next(iter(junctions)) if len(junctions) == 1 else None
    junction = nodes["junctions"].get(jid)
    controllers = nodes["controllers"]

    def record(result, reason=None):
        if evidence is not None:
            evidence.setdefault("freezer_orders", []).append({
                "junction": jid, "input": list(states), "submitted": list(result),
                "verified": reason is None, "reason": reason,
            })
        return result

    if junction is None:
        return record(states, "missing_or_ambiguous_junction")
    if {str(row["id"]) for row in anchors} != states.keys():
        return record(states, "commands_differ_from_anchors")
    ordered = []
    for cid in sorted(set(junction["controllers"])):
        if cid not in controllers:
            return record(states, "missing_controller")
        ordered.extend(sorted(set(map(str, controllers[cid]))))
    if len(ordered) != len(set(ordered)):
        return record(states, "multiple_controllers_for_signal")
    if set(ordered) != states.keys():
        return record(states, "commands_differ_from_junction")
    return record({sid: states[sid] for sid in ordered})
