// Small engine adapters for the stock UStopSignComponent callbacks.
// Unlike a traffic light this component sets only the AI state, never a pole.
template<class T> struct StopSet:std::vector<T>{
    int Num() const {return static_cast<int>(this->size());}
    bool Contains(T t) const {return std::find(this->begin(),this->end(),t)!=this->end();}
    void Add(T t){if(!Contains(t)) this->push_back(t);}
    void Remove(T t){this->erase(std::remove(this->begin(),this->end(),t),this->end());}
};
template<class T,class V> struct StopMap:std::unordered_map<T,V>{
    int Num() const {return static_cast<int>(this->size());}
    bool Contains(T t) const {return this->count(t)!=0;}
    void Add(T t,V v){this->emplace(t,v);}
    void Remove(T t){this->erase(t);}
};
struct FTimerHandle {};
struct UStopSignComponent;
struct StopTimers {
    using Callback=void (UStopSignComponent::*)();
    struct Timer {UStopSignComponent* owner;Callback callback;double ExpireTime;};
    struct Earlier {
        bool operator()(const Timer& a,const Timer& b)const{return a.ExpireTime>b.ExpireTime;}
    };
    double InternalTime=0.;
    bool beforeTick=false;
    float deferred=0.f;
    std::vector<Timer> active,pending;
    bool HasBeenTickedThisFrame()const{return !beforeTick;}
    void add(const Timer& t) {
        active.push_back(t);
        std::push_heap(active.begin(),active.end(),Earlier{});
    }
    void SetTimer(FTimerHandle&,UStopSignComponent*,Callback,float);
    void advance(float);
    // LevelTick runs the timer manager after EndPhysics and before the
    // observer. A second read with the same mask must not advance time.
    void finish() {
        if(beforeTick) advance(deferred);
    }
    void begin(float dt) {
        finish(); // a setup tick without a vehicle snapshot
        beforeTick=true;
        deferred=dt;
    }
};
struct UStopSignComponent {
    StopTimers* clock=nullptr;
    StopSet<ACarlaWheeledVehicle*> VehiclesInStop;
    StopMap<ACarlaWheeledVehicle*,int> VehiclesToCheck;
    void GiveWayIfPossible();
    void DelayedGiveWay(float);
    void OnOverlapBeginStopEffectBox(UPrimitiveComponent*,AActor*,UPrimitiveComponent*,int32,bool,const FHitResult&);
    void OnOverlapEndStopEffectBox(UPrimitiveComponent*,AActor*,UPrimitiveComponent*,int32);
    void OnOverlapBeginStopCheckBox(UPrimitiveComponent*,AActor*,UPrimitiveComponent*,int32,bool,const FHitResult&);
    void OnOverlapEndStopCheckBox(UPrimitiveComponent*,AActor*,UPrimitiveComponent*,int32);
    void RemoveSameVehicleInBothLists();
    UStopSignComponent* GetWorld(){return this;}
    StopTimers& GetTimerManager(){return *clock;}
};
#include "mini_timer.inc"
#include "mini_stop.inc"
