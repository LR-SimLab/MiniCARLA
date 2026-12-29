// Native CARLA traffic light clock and actor overlap callbacks, with no engine.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
#define UENUM(...)
#define UFUNCTION(...)
#define USTRUCT(...)
#define UCLASS(...)
#define UPROPERTY(...)
#define UMETA(...)
#define GENERATED_BODY()
#define CARLA_API
#define TRACE_CPUPROFILER_EVENT_SCOPE(...)
using uint8=uint8_t;
using int32=int32_t;
using FString=std::string;
struct UObject {};
struct UPrimitiveComponent {};
struct USceneComponent {};
struct FHitResult {};
struct ATrafficLightBase;
struct AActor {
    using Super=AActor;
    virtual void Tick(float) {}
    void *GetWorld() {return nullptr;}
    template<class T> bool Implements() {return false;}
};
struct UCarlaStatics {
    struct Replay {bool IsEnabled(){ return false; }};
    struct Episode {Replay *GetReplayer(){return nullptr;}};
    static Episode *GetCurrentEpisode(void*) {return nullptr;}
};
template<class T> struct TArray:std::vector<T> {
    using std::vector<T>::vector;
    int Num() const {return static_cast<int>(this->size());}
    void Add(const T& item) {this->push_back(item);}
    void Empty() {this->clear();}
    void Remove(const T& item) {this->erase(std::remove(this->begin(),this->end(),item),this->end());}
};
template<class T, class U> T* Cast(U* obj) {return static_cast<T*>(obj);}
#include "mini_lights.inc"
#ifdef CARLA_STOP_EFFECTS
#include "mini_stop_host.h"
#endif

// A saved world may be running a later controller. Move the active cursor
// through CARLA's original state transitions without changing the group's
// registration order. This is only used immediately after initialization.
bool ATrafficLightManager::SelectController(UTrafficLightController *controller) {
    auto &g=*controller->GetGroup();
    for(int i=0;i<g.Controllers.Num();++i) {
        if(g.Controllers[g.CurrentController]==controller) return true;
        g.Controllers[g.CurrentController]->ResetState();
        g.NextController();
    }
    return false;
}

// Replacement for UE's broad phase and box overlap dispatch, not for CARLA's
// state callbacks. Inputs are metres and radians, vehicle origin is box centre.
struct V {
    double x,y,z;
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    double dot(V b) const {return x*b.x+y*b.y+z*b.z;}
    V cross(V b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
struct Box {
    V center, axis[3];
    double ext[3],half[3];
    Box(const double *r,double pitch,double roll=0.):center{r[0],r[1],r[2]},ext{r[4],r[5],r[6]} {
        double c=std::cos(r[3]),s=std::sin(r[3]),cp=std::cos(pitch),sp=std::sin(pitch);
        const double cr=std::cos(roll),sr=std::sin(roll);
        axis[0]={cp*c,cp*s,sp};
        axis[1]={c*sp*sr-s*cr,s*sp*sr+c*cr,-cp*sr};
        axis[2]={-c*sp*cr-s*sr,-s*sp*cr+c*sr,cp*cr};
        half[0]=radius({1.,0.,0.}); half[1]=radius({0.,1.,0.}); half[2]=radius({0.,0.,1.});
    }
    double radius(V a) const {
        return ext[0]*std::abs(axis[0].dot(a))+ext[1]*std::abs(axis[1].dot(a))+ext[2]*std::abs(axis[2].dot(a));
    }
    bool overlaps(const Box &b) const {
        auto v=center-b.center;
        if(std::abs(v.x)>half[0]+b.half[0] || std::abs(v.y)>half[1]+b.half[1] ||
           std::abs(v.z)>half[2]+b.half[2])return false;
        auto outside=[&](V a){return std::abs(v.dot(a))>radius(a)+b.radius(a);};
        for(auto a:axis) if(outside(a)) return false;
        for(auto a:b.axis) if(outside(a)) return false;
        for(auto a:axis) for(auto x:b.axis) if(outside(a.cross(x))) return false;
        return true;
    }
};
struct Trigger {
    int signal;
    Box box;
    bool check=false;
};
struct Vehicle {
    ACarlaWheeledVehicle actor;
    std::vector<int> overlaps;
    bool present=false;
};
struct Clock {
    ATrafficLightManager manager;
    std::vector<ATrafficLightGroup> groups;
    std::vector<UTrafficLightController> controllers;
    std::vector<UTrafficLightComponent> signals;
    std::vector<Trigger> triggers;
    std::unordered_map<int,Vehicle> vehicles;
#ifdef CARLA_STOP_EFFECTS
    std::unordered_map<int,UStopSignComponent> stops;
    StopTimers timers;
#endif
    Clock(int n,const int *spec,int count,const double *boxes):groups(n),controllers(n),signals(n) {
        int lastGroup=-1,lastController=-1;
        for(int i=0;i<n;++i) {
            int g=spec[3*i],c=spec[3*i+1];
            if(g<0||c<0||g>lastGroup+1||c>lastController+1||g<lastGroup||c<lastController||
               (g!=lastGroup&&c==lastController)) throw std::invalid_argument("Invalid group index");
            if(g!=lastGroup) manager.TrafficGroups.push_back({&groups[g]});
            if(c!=lastController) {
                if(spec[3*i+2]) configure_standalone(&controllers[c]);
                groups[g].AddController(&controllers[c]);
            }
            signals[i].owner.index=i;
            controllers[c].AddTrafficLight(&signals[i]);
            controllers[c].ResetState();
            groups[g].ResetGroup();
            lastGroup=g;
            lastController=c;
        }
        for(int j=0;j<count;++j,boxes+=9) {
            int i=static_cast<int>(boxes[0]);
#ifdef CARLA_STOP_EFFECTS
            if(i<0) stops.try_emplace(i).first->second.clock=&timers;
            else
#endif
            if(i<0||i>=n) throw std::invalid_argument("Invalid trigger id");
            triggers.push_back({i,Box(boxes+1,boxes[8])});
        }
    }
    void contact(Vehicle &car,int j,bool enter) {
#ifdef CARLA_STOP_EFFECTS
        if(triggers[j].signal<0) {
            auto &sign=stops.at(triggers[j].signal);
            if(triggers[j].check){
                if(enter) sign.OnOverlapBeginStopCheckBox(nullptr,&car.actor,nullptr,0,false,{});
                else sign.OnOverlapEndStopCheckBox(nullptr,&car.actor,nullptr,0);
            }
            else if(enter) sign.OnOverlapBeginStopEffectBox(nullptr,&car.actor,nullptr,0,false,{});
            else sign.OnOverlapEndStopEffectBox(nullptr,&car.actor,nullptr,0);
            return;
        }
#endif
        auto &l=signals[triggers[j].signal];
        if(enter) l.OnBeginOverlapTriggerBox(nullptr,&car.actor,nullptr,0,false,{});
        else l.OnEndOverlapTriggerBox(nullptr,&car.actor,nullptr,0);
    }
    void update(int n,const int *ids,const double *rows,int *out,int stride=7,
                const unsigned char* measured=nullptr) {
        for(auto &kv:vehicles) kv.second.present=false;
        for(int i=0;i<n;++i,rows+=stride) {
            auto &car=vehicles[ids[i]];
            car.present=true;
            std::vector<int> active;
            const auto* hits=measured?measured+i*triggers.size():nullptr;
            if(hits && hits[0]!=255) {
                for(int j=0;j<static_cast<int>(triggers.size());++j)
                    if(hits[j]) active.push_back(j);
            } else if(!triggers.empty()) {
                // Legacy observation-only callers have no SDK body.
                Box v(rows,stride==9?rows[7]:0.,stride==9?rows[8]:0.);
                for(int j=0;j<static_cast<int>(triggers.size());++j)
                    if(v.overlaps(triggers[j].box)) active.push_back(j);
            }
            for(int j:car.overlaps)
                if(!std::binary_search(active.begin(),active.end(),j)) contact(car,j,false);
            for(int j:active)
                if(!std::binary_search(car.overlaps.begin(),car.overlaps.end(),j)) contact(car,j,true);
            car.overlaps.swap(active);
        }
        for(auto it=vehicles.begin();it!=vehicles.end();) {
            if(it->second.present) {++it;continue;}
            for(auto j:it->second.overlaps) contact(it->second,j,false);
            it=vehicles.erase(it);
        }
#ifdef CARLA_STOP_EFFECTS
        timers.finish();
#endif
        // A check-box entry can change an earlier vehicle's AI state.
        // Publish once the entire world's callbacks have run.
        for(int i=0;i<n;++i){
            const auto &a=vehicles.at(ids[i]).actor.controller;
            out[2*i]=a.TrafficLight ? a.TrafficLight->index : -1;
            out[2*i+1]=static_cast<int>(a.TrafficLightState);
        }
    }
};
} // namespace

#define API extern "C" __declspec(dllexport)
API Clock *ll_create(int n,const int *spec,int nb,const double *boxes) {
    if(n<0||nb<0||(!spec&&n)||(!boxes&&nb)) return nullptr;
    try {return new Clock(n,spec,nb,boxes);} catch(...) {return nullptr;}
}
API void ll_destroy(Clock *c) {delete c;}
#ifdef CARLA_STOP_EFFECTS
// Authored OBBs from UStopSignComponent::InitializeSign. The same car can
// occupy several boxes for one sign, so keep every source occurrence.
API int ll_add_stop_checks(Clock *c,int n,const double *rows) {
    if(!c || n<0 || (n&&!rows) || !c->vehicles.empty())return -1;
    try{
        for(int j=0;j<n;++j){
            const auto r=rows+10*j;
            for(int k=0;k<10;++k)if(!std::isfinite(r[k]))return -2;
            if(r[0]>=0 || r[0]<-2147483647. || r[0]!=std::floor(r[0]) ||
               !c->stops.count(int(r[0])) || r[5]<=0 || r[6]<=0 || r[7]<=0)return -3;
        }
        c->triggers.reserve(c->triggers.size()+n);
        for(int j=0;j<n;++j,rows+=10)
            c->triggers.push_back({int(rows[0]),Box(rows+1,rows[8],rows[9]),true});
        return 0;
    }catch(...){return -4;}
}
API int ll_stop_occupancy(Clock* c,int id,int* out){
    if(!c || !out || !c->stops.count(id))return -1;
    const auto& sign=c->stops.at(id);
    out[0]=sign.VehiclesInStop.Num();
    out[1]=sign.VehiclesToCheck.Num();
    out[2]=0;
    for(const auto& entry:sign.VehiclesToCheck)out[2]+=entry.second;
    return 0;
}
API int ll_tick_physical(Clock* c,float dt) {
    if(!c || !std::isfinite(dt) || dt<0.f) return -1;
    try {
        c->timers.begin(dt);
        for(auto &g:c->manager.TrafficGroups) g.Value->Tick(dt);
        return 0;
    } catch(...) {return -2;}
}
API int ll_stop_timers(Clock* c,int id,double* out){
    if(!c || !out || !c->stops.count(id))return -1;
    const auto* sign=&c->stops.at(id);
    out[0]=c->timers.InternalTime;
    out[1]=out[2]=0.;
    out[3]=-1.;
    for(const auto& t:c->timers.active) if(t.owner==sign) {
        ++out[1];
        const double left=t.ExpireTime-out[0];
        if(out[3]<0. || left<out[3]) out[3]=left;
    }
    for(const auto& t:c->timers.pending) if(t.owner==sign) ++out[2];
    return 0;
}
#endif
API int ll_seed(Clock *c,int signal) {
    if(signal<0||signal>=static_cast<int>(c->signals.size())) return -1;
    return c->manager.SelectController(c->signals[signal].GetController())?0:-1;
}
API void ll_tick(Clock *c,float dt) {
    for(auto &g:c->manager.TrafficGroups) g.Value->Tick(dt);
#ifdef CARLA_STOP_EFFECTS
    c->timers.advance(dt);
#endif
}
API void ll_reset(Clock *c) {
    for(auto &g:c->manager.TrafficGroups) g.Value->ResetGroup();
}
API int ll_set(Clock *c,int i,int field,float value) {
    if(i==-1&&field==5) {c->manager.SetFrozen(value!=0);return 0;}
    if(i<0||i>=static_cast<int>(c->signals.size())||!std::isfinite(value)||value<0) return -1;
    auto &light=c->signals[i];
    auto *ctrl=light.GetController();
    switch(field) {
    case 0:
        if(value>3||value!=std::floor(value)) return -1;
        light.SetLightState(static_cast<ETrafficLightState>(static_cast<int>(value)));break;
    case 1: ctrl->SetRedTime(value);break;
    case 2: ctrl->SetYellowTime(value);break;
    case 3: ctrl->SetGreenTime(value);break;
    case 4: ctrl->SetElapsedTime(value);break;
    case 5: light.SetFrozenGroup(value!=0);break;
    default:return -1;
    }
    return 0;
}
API void ll_read(Clock *c,float *out) {
    for(auto &l:c->signals) {
        auto *ctrl=l.GetController();
        *out++=static_cast<float>(static_cast<int>(l.GetLightState()));
        *out++=ctrl->GetRedTime(); *out++=ctrl->GetYellowTime(); *out++=ctrl->GetGreenTime();
        *out++=ctrl->GetElapsedTime(); *out++=ctrl->GetGroup()->IsFrozen()?1.f:0.f;
    }
}
API int ll_vehicles(Clock *c,int n,const int *ids,const double *rows,int *out) {
    if(n<0||(!ids&&n)||(!rows&&n)||(!out&&n)) return -1;
    try {c->update(n,ids,rows,out);return 0;} catch(...){return -1;}
}
API int ll_vehicles_3d(Clock *c,int n,const int *ids,const double *rows,int *out) {
    if(!c||n<0||(!ids&&n)||(!rows&&n)||(!out&&n)) return -1;
    try {c->update(n,ids,rows,out,9);return 0;} catch(...){return -1;}
}
API int ll_vehicles_mask(Clock *c,int n,const int *ids,const double *rows,int *out,
                         int width,const unsigned char *matrix) {
    if(!c || width<=0 || width!=int(c->triggers.size()) || n<0 ||
       (n && (!ids || !rows || !out || !matrix))) return -1;
    try {c->update(n,ids,rows,out,9,matrix);return 0;} catch(...){return -1;}
}
