// Included between the original state declaration and original controllers.
// No UE object registry, Blueprint callbacks, renderer or replayer.
struct ACarlaWheeledVehicle : AActor {
    AWheeledVehicleAIController controller;
    AWheeledVehicleAIController *GetController() { return &controller; }
};
struct ATrafficLightBase : AActor {
    int index=-1;
    void LightChangedCompatibility(ETrafficLightState) {}
};
struct UTrafficLightInterface {};
struct ITrafficLightInterface { static void Execute_LightChanged(AActor*, ETrafficLightState) {} };
struct FCarlaActor { void SetTrafficLightState(ETrafficLightState) {} };
class ATrafficLightGroup;
class UTrafficLightController;
struct UTrafficLightComponent {
    ATrafficLightBase owner;
    AActor *GetOwner() {return &owner;}
    struct { void Broadcast() {} } LightChangeDispatcher;
    ETrafficLightState LightState=ETrafficLightState::Off;
    UTrafficLightController *TrafficLightController=nullptr;
    TArray<AWheeledVehicleAIController*> Vehicles;
    void SetLightState(ETrafficLightState);
    ETrafficLightState GetLightState() const;
    void SetFrozenGroup(bool);
    ATrafficLightGroup *GetGroup();
    const ATrafficLightGroup *GetGroup() const;
    UTrafficLightController *GetController();
    const UTrafficLightController *GetController() const;
    void SetController(UTrafficLightController*);
    void OnBeginOverlapTriggerBox(UPrimitiveComponent*,AActor*,UPrimitiveComponent*,int32,bool,const FHitResult&);
    void OnEndOverlapTriggerBox(UPrimitiveComponent*,AActor*,UPrimitiveComponent*,int32);
};
struct ATrafficLightManager {
    bool SelectController(UTrafficLightController *controller);
    bool bTrafficLightsFrozen=false;
    struct Pair { ATrafficLightGroup* Value; };
    std::vector<Pair> TrafficGroups;
    void SetFrozen(bool);
    bool GetFrozen();
};
