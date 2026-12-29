// Opt-in diagnostic for a fixed fleet, or the ego in a changing single world. No global
// callback registry. All storage is allocated by the enable call, never by the
// substep, and no actor retains a proxy between PxVehicleUpdates calls.
#include "PxVehicleSuspLimitConstraintShader.h"
namespace {
struct TraceIteration {
    float engineOmega, wheelOmega, debug[7];
};
struct TraceWheel {
    float air, point[3], normal[3], lineStart[3], lineDir[3], lineLength;
    float jounce, spring, friction, longSlip, latSlip, steer;
    float local[3], localRotation[4], longitudinal[3], lateral[3];
    float debug[7], calls, contact;
    float limitError,limitActive;
    TraceIteration inner[3];
};
struct TraceRow {
    float actor, dt, body[13], pose[7], drive[10], dyn[24], movement[3];
    TraceWheel wheels[4];
};
static_assert(sizeof(float)==4 && sizeof(TraceWheel)==71*sizeof(float) &&
              sizeof(TraceRow)==343*sizeof(float), "Unexpected fleet trace ABI");
struct TraceSlot {
    const void* original=nullptr;
    float debug[7]={};
    float radius=0,invRadius=0,rest=0,gravity=0,invGravity=0;
    unsigned calls=0;
    const PxVehicleDrive4W* car=nullptr;
    TraceIteration inner[3]={};
};

void traceTire(const void* ptr, PxF32 friction, PxF32 longitudinal, PxF32 lateral,
               PxF32 camber, PxF32 omega, PxF32 radius, PxF32 invRadius,
               PxF32 rest, PxF32 normalized, PxF32 load, PxF32 gravity, PxF32 invGravity,
               PxF32& torque, PxF32& fx, PxF32& fy, PxF32& align) {
    auto& slot=*static_cast<TraceSlot*>(const_cast<void*>(ptr));
    // Use the very same out-of-line function as the non-instrumented vehicle.
    // In particular, do not recompute its result from the query's final slip.
    PxVehicleComputeTireForce volatile original=&carla426::PTireShader;
    original(slot.original,friction,longitudinal,lateral,camber,omega,radius,invRadius,
             rest,normalized,load,gravity,invGravity,torque,fx,fy,align);
    auto* d=slot.debug;
    slot.radius=radius; slot.invRadius=invRadius; slot.rest=rest;
    slot.gravity=gravity; slot.invGravity=invGravity;
    d[0]=longitudinal; d[1]=lateral; d[2]=normalized; d[3]=load;
    d[4]=torque; d[5]=fx; d[6]=fy;
    if(slot.calls<3) {
        auto& it=slot.inner[slot.calls];
        it.engineOmega=slot.car->mDriveDynData.getEngineRotationSpeed();
        it.wheelOmega=omega;
        std::copy_n(d,7,it.debug);
    }
    ++slot.calls;
}

struct FleetTrace {
    std::vector<TraceRow> rows;
    std::vector<TraceSlot> slots;
    std::vector<PxU32> ids;
    size_t count=0;
    bool shader=false;
    bool heroOnly=false;
    int error=0;
    World* participant(World* root,size_t i) const {
        return heroOnly?root:root->Vehicles[i];
    }
};

void World::traceBefore() {
    auto& t=*trace;
    if(t.error) return;
    if(!t.heroOnly && Vehicles.size()!=t.ids.size()) { t.error=-4;return; }
    if(t.count+t.ids.size()>t.rows.size()) { t.error=-5;return; }
    for(size_t i=0;i<t.ids.size();++i) {
        if(t.participant(this,i)->actorId!=t.ids[i]) { t.error=-4;return; }
    }
    if(!t.shader) return;
    for(size_t i=0;i<t.ids.size();++i) {
        auto* vehicle=t.participant(this,i);
        auto& dyn=vehicle->car->mWheelsDynData;
        for(PxU32 j=0;j<4;++j) {
            auto& slot=t.slots[4*i+j];
            slot.car=vehicle->car;
            slot.original=dyn.getTireForceShaderData(j);
            slot.calls=0; // UE Debug fields retain their last values on no-call steps.
            dyn.setTireForceShaderData(j,&slot);
        }
        dyn.setTireForceShaderFunction(traceTire);
    }
}

void World::traceRestore() {
    auto& t=*trace;
    if(t.error || !t.shader) return;
    for(size_t i=0;i<t.ids.size();++i) {
        auto& dyn=t.participant(this,i)->car->mWheelsDynData;
        dyn.setTireForceShaderFunction(carla426::PTireShader);
        for(PxU32 j=0;j<4;++j) dyn.setTireForceShaderData(j,t.slots[4*i+j].original);
    }
}

void World::traceAfter(float dt) {
    auto& t=*trace;
    if(t.error) return;
    auto vec=[](float* dst,const PxVec3& v) { dst[0]=v.x;dst[1]=v.y;dst[2]=v.z; };
    auto quat=[](float* dst,const PxQuat& q) { dst[0]=q.x;dst[1]=q.y;dst[2]=q.z;dst[3]=q.w; };
    for(size_t i=0;i<t.ids.size();++i) {
        auto& v=*t.participant(this,i);
        auto& row=t.rows[t.count++];
        row.actor=float(v.actorId);
        row.dt=dt;
        // Read the validated PxsBodyCore transform directly. Reconstructing
        // it via getGlobalPose()*getCMassLocalPose() rounds the COM twice.
        const auto& cm=DetachedPose::field(*v.body,DetachedPose::world);
        quat(row.body,cm.q); vec(row.body+4,cm.p);
        vec(row.body+7,v.body->getLinearVelocity());
        vec(row.body+10,v.body->getAngularVelocity());
        const auto pose=v.body->getGlobalPose();
        vec(row.pose,pose.p); quat(row.pose+3,pose.q);
        const auto& drive=v.car->mDriveDynData;
        for(PxU32 j=0;j<5;++j) row.drive[j]=drive.getAnalogInput(j);
        row.drive[5]=float(drive.getCurrentGear());
        row.drive[6]=float(drive.getTargetGear());
        row.drive[7]=drive.getEngineRotationSpeed();
        row.drive[8]=drive.getGearSwitchTime();
        row.drive[9]=drive.getAutoBoxSwitchTime();
        // Stock 0.9.15 Win64 PxVehicleWheels4DynData, schema offsets
        // 0/16/32/48/64/80: speed, corrected speed, angle, timers x2, jounce.
        std::memcpy(row.dyn,v.car->mWheelsDynData.getWheel4DynData(),sizeof(row.dyn));
        row.movement[0]=v.pending.SteeringInput;
        row.movement[1]=v.pending.ThrottleInput;
        row.movement[2]=v.pending.BrakeInput;
        PxConstraint* constraint=nullptr;
        PxU32 type;
        if(v.body->getNbConstraints()!=1 || v.body->getConstraints(&constraint,1)!=1) {
            t.error=-7; return;
        }
        auto* data=static_cast<PxVehicleConstraintShader*>(constraint->getExternalReference(type));
        if(!data || data->getPxConstraint()!=constraint) { t.error=-7;return; }
        for(PxU32 j=0;j<4;++j) {
            const auto& q=v.wheel_state[j];
            auto& w=row.wheels[j];
            w.air=q.isInAir?1.f:0.f;
            vec(w.point,q.tireContactPoint); vec(w.normal,q.tireContactNormal);
            vec(w.lineStart,q.suspLineStart); vec(w.lineDir,q.suspLineDir);
            w.lineLength=q.suspLineLength;
            w.jounce=q.suspJounce; w.spring=q.suspSpringForce; w.friction=q.tireFriction;
            w.longSlip=q.longitudinalSlip; w.latSlip=q.lateralSlip; w.steer=q.steerAngle;
            vec(w.local,q.localPose.p); quat(w.localRotation,q.localPose.q);
            vec(w.longitudinal,q.tireLongitudinalDir); vec(w.lateral,q.tireLateralDir);
            const auto& slot=t.slots[4*i+j];
            std::copy_n(slot.debug,7,w.debug);
            w.calls=float(slot.calls);
            if(slot.calls>3) { t.error=-8;return; }
            std::copy_n(slot.inner,slot.calls,w.inner);
            w.limitError=data->mData.mSuspLimitData.mErrors[j];
            w.limitActive=data->mData.mSuspLimitData.mActiveFlags[j]?1.f:0.f;
            w.contact=q.tireContactShape?1.f:0.f;
        }
    }
}
}

API int px_fleet_trace_width() { return int(sizeof(TraceRow)/sizeof(float)); }

API int px_fleet_trace_curve(Batch* b,float* pairs,int capacity) {
    if(!b || b->n!=1 || !pairs) return -1;
    const auto& curve=b->worlds[0].car->mDriveSimData.getEngineData().mTorqueCurve;
    const int n=int(curve.getNbDataPairs());
    if(n>capacity) return -2;
    for(int i=0;i<n;++i){
        pairs[2*i]=curve.getX(i);
        pairs[2*i+1]=curve.getY(i);
    }
    return n;
}

// Replay only the force function, with constants cached from the matching
// SDK wheel. The UE tire function ignores camber and angular speed.
API int px_fleet_trace_force(Batch* b,int idx,const float* sample,float* result) {
    if(!b || b->n!=1 || !b->worlds[0].trace || !sample || !result || idx<0) return -1;
    const auto& t=*b->worlds[0].trace;
    if(!t.shader || size_t(idx)>=t.slots.size() || t.error) return -2;
    const auto& s=t.slots[size_t(idx)];
    if(!s.original || !s.calls) return -3;
    float align=0;
    PxVehicleComputeTireForce volatile original=&carla426::PTireShader;
    original(s.original,sample[0],sample[1],sample[2],0,0,s.radius,s.invRadius,s.rest,
             sample[3],sample[4],s.gravity,s.invGravity,result[0],result[1],result[2],align);
    return 0;
}

// Enable after px_fleet_set(initial=1), before reset. Set capacity=0 to
// disable. Capacity is in actor-substep rows. Call between frames only.
static int enableTrace(Batch* b,int capacity,int shader,bool heroOnly) {
    if(!b || b->n!=1 || capacity<0 || capacity>65536) return -1;
    auto& w=b->worlds[0];
    if(!capacity) {w.trace.reset();return 0;}
    if(!w.native() || (!heroOnly && (w.fleet.empty() || w.Vehicles.empty() || w.Vehicles[0]!=&w))) return -2;
    try {
        auto t=std::make_shared<FleetTrace>();
        t->shader=shader!=0;
        t->heroOnly=heroOnly;
        t->rows.resize(size_t(capacity));
        const size_t n=heroOnly?1:w.Vehicles.size();
        t->slots.resize(4*n);
        for(size_t i=0;i<n;++i) {
            const auto* v=t->participant(&w,i);
            if(!v || !v->car || v->car->mWheelsSimData.getNbWheels()!=4 ||
               !v->car->mWheelsDynData.getWheel4DynData()) return -2;
            for(PxU32 j=0;j<4;++j)
                if(!v->car->mWheelsDynData.getTireForceShaderData(j)) return -2;
            t->ids.push_back(v->actorId);
        }
        w.trace=std::move(t);
        return 0;
    } catch(...) { return -3; }
}

API int px_fleet_trace_enable(Batch* b,int capacity,int shader) {
    return enableTrace(b,capacity,shader,false);
}

API int px_fleet_trace_hero(Batch* b,int capacity,int shader) {
    return enableTrace(b,capacity,shader,true);
}

API int px_fleet_trace_read(Batch* b,int capacity,float* dst) {
    if(!b || b->n!=1 || !b->worlds[0].trace || capacity<0) return -1;
    auto& t=*b->worlds[0].trace;
    if(t.error) return t.error;
    if(!dst) return int(t.count);
    if(size_t(capacity)<t.count) return -6;
    std::memcpy(dst,t.rows.data(),t.count*sizeof(TraceRow));
    const int copied=int(t.count);
    t.count=0;
    return copied;
}
