// Single-hero, synchronous adapter for CARLA's original ALSM and MotionPlanStage.
// Source fragments are generated privately by tools/hybrid_source.py.
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include "hybrid_constants.inc"
namespace {
namespace cg {
struct Vector3D {
    float x=0, y=0, z=0;
    Vector3D()=default;
    Vector3D(float x,float y,float z):x(x),y(y),z(z){}
    explicit Vector3D(const float *p):Vector3D(p[0],p[1],p[2]){}
    void store(float *p)const {p[0]=x;p[1]=y;p[2]=z;}
#include "hybrid_vector.inc"
    float Distance(const Vector3D& other)const;
};
using Location=Vector3D;
struct Rotation {float yaw=0,pitch=0,roll=0;};
struct Math {
#include "hybrid_math.inc"
};
inline float Vector3D::Distance(const Vector3D& other)const {return Math::Distance(*this,other);}
struct Transform {
    Location location;
    Rotation rotation;
    Transform()=default;
    Transform(Location p,Rotation r):location(p),rotation(r){}
    explicit Transform(const float *p):location(p),rotation{p[3],p[4],p[5]}{}
    Transform GetTransform()const{return *this;}
    Vector3D GetForwardVector()const{return Math::GetForwardVector(rotation);}
};
}
using ActorId=int;
using SimpleWaypointPtr=const cg::Transform*;
struct Hero {
    struct Item { ActorId first=0; } item;
    const Item* begin()const{return &item;}
    const Item* end()const{return &item+1;}
    const Item* find(ActorId id)const{return id==0 ? begin() : end();}
};
struct Flags {
    bool present,enabled;
    int count(ActorId)const{return present;}
    bool& operator[](ActorId){return enabled;}
};
struct State {
    cg::Location hero,previous,previous_end;
    cg::Vector3D velocity;
    bool enabled=false;
    cg::Rotation rotation;
    bool ContainsActor(ActorId id)const{return id==0;}
    const cg::Location& GetLocation(ActorId id)const{return id==0?hero:previous;}
    cg::Location GetHybridEndLocation(ActorId)const{return previous_end;}
    cg::Vector3D GetVelocity(ActorId)const{return velocity;}
    cg::Rotation GetRotation(ActorId)const{return rotation;}
    bool IsPhysicsEnabled(ActorId)const{return enabled;}
};
struct Commands {
    float *out;
    void SetSimulatePhysics(bool){out[1]=1;}
    void SetTargetVelocity(cg::Vector3D v){out[5]=1;v.store(out+6);}
};
struct Parameters {
    bool GetSynchronousMode()const{return true;}
    float GetHybridPhysicsRadius()const{return HYBRID_RADIUS;}
};
}
#ifdef _WIN32
#define HY_API extern "C" __declspec(dllexport)
#else
#define HY_API extern "C"
#endif

// Input per vehicle: xyz, measured velocity, previous enabled (-1 absent),
// previous location, previous command endpoint and previous ALSM velocity.
// Output: enabled, SetSimulatePhysics called, TM velocity, restore flag, restore velocity.
HY_API void hybrid_observe(const float *ego,const float *rows,int n,float *out) {
    const Parameters parameters;
    const Hero hero_actors;
    const bool hero_actor_present=true, hybrid_physics_mode=true;
    const ActorId actor_id=1;
#include "hybrid_radius.inc"
    for(int i=0;i<n;++i,rows+=16,out+=9){
        const bool state_entry_present=rows[6]>=0;
        Flags has_physics_enabled{state_entry_present,rows[6]>0};
        State simulation_state{cg::Location(ego),cg::Location(rows+7),cg::Location(rows+10),
                               cg::Vector3D(rows+13),has_physics_enabled.enabled,{}};
        const cg::Location vehicle_location(rows);
        cg::Vector3D vehicle_velocity(rows+3);
        std::fill_n(out,9,0.f);
        Commands command{out};
        Commands *vehicle=&command;
#include "hybrid_alsm.inc"
        out[0]=enable_physics;
        vehicle_velocity.store(out+2);
    }
}

// Input: current transform, waypoint_buffer.front() transform (xyz, yaw/pitch/roll
// in degrees), dynamic target in m/s, emergency stop. Output: transform in same units.
HY_API void hybrid_move(const float *rows,int n,float *out) {
    const Parameters parameters;
    const ActorId actor_id=1;
    constexpr double elapsed_time=0.; // ignored in synchronous mode
    for(int i=0;i<n;++i,rows+=14,out+=6){
        State simulation_state{};
        const cg::Transform current(rows),target(rows+6);
        simulation_state.rotation=current.rotation;
        const cg::Location vehicle_location=current.location;
        struct Front {
            SimpleWaypointPtr wp;
            SimpleWaypointPtr front()const{return wp;}
        } waypoint_buffer{&target};
        const bool emergency_stop=rows[13]!=0;
        const float dynamic_target_velocity=rows[12];
        cg::Transform teleportation_transform;
#include "hybrid_motion.inc"
        teleportation_transform.location.store(out);
        out[3]=teleportation_transform.rotation.yaw;
        out[4]=teleportation_transform.rotation.pitch;
        out[5]=teleportation_transform.rotation.roll;
    }
}
