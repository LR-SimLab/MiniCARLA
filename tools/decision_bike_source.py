"""Recognise only verified bicycle blueprints built with the UE PhysX 4W component."""

BIKES = ("vehicle.bh.crossbike", "vehicle.diamondback.century", "vehicle.gazelle.omafiets")


def is_bike_4w(v):
    if v.get("blueprint") not in BIKES:
        return False
    factory = v["factory"]
    component = v["packages"][v["package"]]["exports"]["MovementComp"]
    return (factory["NumberOfWheels"] == 2 and factory["BaseType"] == "bicycle"
            and factory["Class"] == v["package"]
            and component["class_name"] == "WheeledVehicleMovementComponent4W"
            and component["template_path"] == [
                "/Game/Carla/Blueprints/Vehicles/2Wheeled/BP_Base2wheeledNew",
                "Default__BP_Base2wheeledNew_C", "MovementComp"]
            and v["chassis"]["BoneName"] == "Bike_Rig"
            and len(v["wheel_defaults"]) == len(v["wheel_positions"]) == 4
            and [s["BoneName"] for s in v["movement"]["WheelSetups"]] ==
                [s["bone"] for s in v["wheel_positions"]] ==
                ["Wheel_F_L", "Wheel_F_R", "Wheel_R_R", "Wheel_R_L"])
