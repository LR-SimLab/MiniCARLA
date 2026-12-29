"""Extract audited CARLA 0.9.15 group/controller/component bodies with native float clocks."""
from pathlib import Path
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / ".sources/carla/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Traffic"
HASH = {
    "TrafficLightState.h": "e2cd6878304d483a634154341a492d05cfc63d5a014fb85dac8c6e9c6939ba32",
    "TrafficLightController.h": "be4c33e89a7c5e1878168580fe1ce0404ade57ed88a303e3beb86343335dea69",
    "TrafficLightController.cpp": "3566961e18e957b1d22ccf9d675895d62fd814d39642a6f2527b5bd08a332f98",
    "TrafficLightGroup.h": "ee7947c1309d1c81d16e9450bce6f241c5c03ddc27879d28cec19820b74bd592",
    "TrafficLightGroup.cpp": "dd2aa0af7eaf0e7a59b4d639d74b50bc593431a6d6905f991c61112842ac2a06",
    "TrafficLightManager.cpp": "3dfa41701dc4b210d10dafadcf2fc45eadf4e4557ed94893942c990bab0740fb",
    "TrafficLightComponent.cpp": "42e113c95b417e53a7a7781a734a0cc7d4f74a63ae58a22ca5eabf20bdc69a80",
    "../Vehicle/WheeledVehicleAIController.h": "1bf60b82d2a0cfdfccd423110deb312a4e2e782c4efddbf510b9a19c8061a25b",
}


def build(out):
    src = {}
    for name, digest in HASH.items():
        s = (SRC / name).read_text(encoding="utf8")
        if hashlib.sha256(s.encode()).hexdigest() != digest:
            raise ValueError("Review changed original CARLA source: " + name)
        src[name] = s

    def section(file, start, end):
        text = src[file]
        i = text.index(start)
        return text[i:text.index(end, i)]

    def method(file, name):
        s = src[file]
        i = s.index(name)
        return s[i:s.index("\n  }", i)+4]

    def clean(file):
        return re.sub(r"^#.*$", "", src[file], flags=re.M)

    manager = "TrafficLightManager.cpp"
    vehicle = "../Vehicle/WheeledVehicleAIController.h"
    standalone = section(manager, "NewTrafficLightController->SetRedTime(", ";") + ";"
    out.parent.mkdir(parents=True, exist_ok=True)
    blocks = [
        clean("TrafficLightState.h"),
        'struct AWheeledVehicleAIController {',
        method(vehicle, "void SetTrafficLightState("), method(vehicle, "void SetTrafficLight("),
        section(vehicle, "ETrafficLightState TrafficLightState = ", ";")+";",
        'ATrafficLightBase * TrafficLight=nullptr; };',
        '#include "mini_lights_host.h"',
        clean("TrafficLightController.h"),
        clean("TrafficLightGroup.h").replace("protected:", "public:"),
        # Only the scene constructor needs replacing. Keep Tick's replay guard.
        'ATrafficLightGroup::ATrafficLightGroup() = default;',
        src["TrafficLightGroup.cpp"][src["TrafficLightGroup.cpp"].index("void ATrafficLightGroup::SetFrozenGroup"):],
        clean("TrafficLightController.cpp"),
        src["TrafficLightComponent.cpp"][src["TrafficLightComponent.cpp"].index("void UTrafficLightComponent::SetLightState"):],
        section(manager, "void ATrafficLightManager::SetFrozen(", "ATrafficLightGroup* ATrafficLightManager::GetTrafficGroup("),
        "void configure_standalone(UTrafficLightController* NewTrafficLightController) {"+standalone+"}",
    ]
    data = "\n".join(blocks).encode()
    if not out.exists() or out.read_bytes() != data:
        out.write_bytes(data)
    out.with_suffix(".json").write_text(json.dumps(dict(sources=HASH, normalization="UTF-8 LF",
        extracted_sha256=hashlib.sha256(data).hexdigest()), indent=2), encoding="utf8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
