// A World fleet member shares its parent's scene, road geometry, materials
// and Vehicle SDK friction pairs. Its rigid body, drive, suspension queries
// and dynamic state are separate SDK objects. Only the parent steps the scene.
#include "fleet_models.hpp"
namespace {
// Register each drive against its own mass frame and geometry. A hybrid
// resume repeats the registration after recreating the PhysicsAsset.
void setupFleetDrive(World& owner,World& v,PxVehicleWheelsSimData& wheels,
                     const PxVehicleDriveSimData4W& drive) {
    const auto* asset=v.modelId?&owner.models.at(v.modelId-1):nullptr;
    if(asset && asset->bikeWheel) {
        if(!owner.bikeWheelMaterial) throw std::runtime_error("Missing bicycle wheel material");
        attachBikeWheels(v,*asset,*owner.bikeWheelMaterial,wheels);
    } else {
        mountCarWheels(owner,v,wheels);
    }
    if(owner.driveWheel || (asset && asset->bikeWheel))
        carla426::mapDriveWheels(v.body,&wheels);
    v.car=carla426::setupDrive(sdk().px,v.body,&wheels,drive);
}

std::unique_ptr<World> spawnVehicle(World& parent,const float* row,PxU32 slot,float lift,int model,
                                    const float* angles,int stride) {
    auto& px=*sdk().px;
    auto v=std::make_unique<World>();
    v->fleetMember=true;
    v->awaitingScene=parent.fleetStaged;
    v->worldOrigin=parent.worldOrigin;
    v->scene=parent.scene;
    v->material=parent.material;
    v->friction=parent.friction;
    v->ueSettings=true;
    v->actorId=PxU32(row[0]);
    v->fleetTag=PxFilterData(TRAFFIC_CAR,slot,0,0);
    const auto& source=*parent.contacts->nativeBody;
    auto* asset=model?&parent.models.at(model-1):nullptr;
    v->modelId=model;
    PxShape* chassis=nullptr;
    if(asset) {
        // A fresh registered blueprint has just its PhysicsAsset hulls. Do
        // not insert the disabled placeholder box from the standalone ego.
        v->fleetTag.word0=asset->trafficKind();
        v->body=check(px.createRigidDynamic(PxTransform(PxIdentity)));
        chassis=check(PxRigidActorExt::createExclusiveShape(*v->body,
                      PxConvexMeshGeometry(modelHull(*asset,0)),*parent.defaultPhysical));
    } else {
        // Only the explicit same-car fixture inherits the hero's chassis.
        v->body=check(PxCloneDynamic(px,PxTransform(PxIdentity),*parent.body));
        trimClonedWheels(parent,*v->body);
        PxShape* shapes[2]={};
        if(v->body->getNbShapes()!=2 || v->body->getShapes(shapes,2)!=2)
            throw std::runtime_error("Expected two MKZ shapes");
        chassis=shapes[0]->getGeometryType()==PxGeometryType::eCONVEXMESH?shapes[0]:shapes[1];
        if(chassis->getGeometryType()!=PxGeometryType::eCONVEXMESH || !chassis->isExclusive() ||
           chassis==&source) throw std::runtime_error("Expected private MKZ chassis");
    }
    auto sim=asset?asset->sim:source.getSimulationFilterData();
    auto query=asset?asset->query:source.getQueryFilterData();
    query.word0=0x20000000u+slot*2;
    sim.word2=query.word0+1;
    chassis->setSimulationFilterData(sim);
    chassis->setQueryFilterData(query);
    chassis->userData=&v->fleetTag;
    std::unique_ptr<PxVehicleWheelsSimData,PausedDrive::FreeWheels> wheels(
        check(PxVehicleWheelsSimData::allocate(4)));
    PxVehicleDriveSimData4W drive;
    if(asset) {
        applyModel(*v,*chassis,*asset,*wheels,drive);
        v->inputRates=asset->inputRates;
    } else {
        *wheels=parent.cloneSetup?*parent.cloneSetup:parent.car->mWheelsSimData;
        drive=parent.car->mDriveSimData;
        v->cmSteer=parent.cmSteer;
        v->drag=parent.drag;
        v->chassisMass=parent.chassisMass;
        v->vehicleMass=parent.vehicleMass;
    }
    for(PxU32 j=0;j<4;++j) {
        auto f=asset?asset->wheelQuery[j]:parent.car->mWheelsSimData.getSceneQueryFilterData(j);
        f.word0=query.word0;
        wheels->setSceneQueryFilterData(j,f);
        wheels->setWheelShapeMapping(j,-1);
    }
    v->neutralSettle=parent.neutralSettle;
    v->spawnHeight=lift;
    if(angles) {
        v->spawnPitch=angles[0];
        v->spawnRoll=angles[stride-1];
        if(stride==3) { v->spawnYaw=angles[1]; v->explicitSpawnYaw=true; }
    }
    v->settleSeconds=parent.settleSeconds;
    v->spawnNative(row+1);
    setupFleetDrive(parent,*v,*wheels,drive);
    v->spawnGear();
    return v;
}
}

// FPhysScene_PhysX::ApplyWorldOffset calls PxScene::shiftOrigin(-InOffset).
// Static bodies have been attached in world coordinates. Never change the
// frame of an in-flight episode or cached suspension query.
API int px_fleet_origin(Batch* b,int x,int y,int z) {
    if(!b || b->n!=1 || z!=0) return -1;
    auto& w=b->worlds[0];
    if(!w.native() || !w.contacts || !w.contacts->nativeRoadFaces ||
       w.spawned || !w.fleet.empty() || !w.contacts->traffic.slots.empty()) return -2;
    const PxVec3 origin(float(x),float(y),0.f);
    if(origin==w.worldOrigin) return 0;
    if(w.worldOrigin!=PxVec3(0.f)) return -3;
    w.scene->shiftOrigin(origin);
    w.worldOrigin=origin;
    w.spawnOrigin=origin;
    w.contacts->worldOrigin=origin;
    return 0;
}

API int px_fleet_spawn_origin(Batch* b,int x,int y,int z) {
    if(!b || b->n!=1 || z!=0) return -1;
    auto& w=b->worlds[0];
    if(!w.native() || w.spawned || !w.fleet.empty()) return -2;
    w.spawnOrigin=PxVec3(float(x),float(y),0.f);
    return 0;
}

// RouteScenario passes the raw planner's FRotator to CDP, including pitch.
// Consume it at next reset only, without applying anything to a live actor.
API int px_fleet_ego_rotation(Batch* b,float pitch,float yaw,float roll) {
    if(!b || b->n!=1 || !std::isfinite(pitch) || !std::isfinite(yaw) || !std::isfinite(roll)) return -1;
    auto& w=b->worlds[0];
    w.spawnPitch=pitch; w.spawnYaw=yaw; w.spawnRoll=roll; w.explicitSpawnYaw=true;
    return 0;
}

// VehiclePhysicsControl serializes only the forward gears. The original
// Drive4W snapshot also includes reverse. Verify the rest of the gearbox
// before using the same blueprint's otherwise unavailable reverse ratio.
API int px_fleet_ego_gears(Batch* b,int id) {
    if(!b || b->n!=1 || id<1) return -1;
    auto& w=b->worlds[0];
    if(!w.native() || !w.car || size_t(id)>w.models.size() || w.models[id-1].stream.empty()) return -2;
    const auto& model=w.models[id-1].data;
    auto& sim=w.car->mDriveSimData;
    auto gears=sim.getGearsData();
    if(model.nGears!=gears.mNbRatios || model.switchTime!=gears.mSwitchTime ||
       model.finalRatio!=gears.mFinalRatio || !(model.gears[PxVehicleGearsData::eREVERSE]<0)) return -3;
    for(PxU32 k=PxVehicleGearsData::eNEUTRAL;k<gears.mNbRatios;++k)
        if(model.gears[k]!=gears.mRatios[k]) return -4;
    gears.mRatios[PxVehicleGearsData::eREVERSE]=model.gears[PxVehicleGearsData::eREVERSE];
    sim.setGearsData(gears);
    return 0;
}

// Rows are active ID (0 = absent), initial xyz/yaw in SI, steer/throttle/brake.
// Pose is read only at birth. No subsequent transform or velocity injection.
static int setFleetPoses(Batch* b,const float* rows,int n,int initial,float lift,const int* models,
                         const float* angles,int stride) {
    if(!b || b->n!=1 || n<0 || n>1024 || (n && !rows) || !(lift>=0 && lift<=5)) return -1;
    auto& w=b->worlds[0];
    if(!w.native() || !w.contacts->groundDisabled || !w.contacts->nativeBody) return -2;
    if(w.bikeRegistrationStart) return -6;
    for(int j=0;j<n;++j) {
        auto p=rows+j*8;
        if(models && p[0] && (models[j]<1 || size_t(models[j])>w.models.size() ||
                             w.models[models[j]-1].stream.empty())) return -6;
        for(int k=0;k<8;++k) if(!std::isfinite(p[k])) return -3;
        if(angles) for(int k=0;k<stride;++k)
            if(!std::isfinite(angles[j*stride+k])) return -3;
        if(p[0]<0 || p[0]>=16777216 || p[0]!=float(PxU32(p[0])) ||
           std::abs(p[5])>1 || p[6]<0 || p[6]>1 || p[7]<0 || p[7]>1) return -4;
    }
    try {
        if(initial) { w.fleet.clear(); w.moveAfter=-1; }
        w.fleetStaged=initial!=0;
        w.fleet.resize(n);
        for(int j=0;j<n;++j) {
            auto p=rows+j*8;
            auto& v=w.fleet[j];
            if(v && v->actorId!=PxU32(p[0])) v.reset();
        }
        for(int j=0;j<n;++j) {
            auto p=rows+j*8;
            if(!p[0]) continue;
            auto& v=w.fleet[j];
            const int model=models?models[j]:0;
            if(!v) v=spawnVehicle(w,p,PxU32(j),lift,model,angles?angles+stride*j:nullptr,stride);
            if(v->modelId!=model) return -7;
            std::copy(p+5,p+8,v->fleetControl);
        }
        w.prepareManager();
        return 0;
    } catch(...) {w.fleet.clear();return -5;}
}

API int px_fleet_set_poses(Batch* b,const float* rows,int n,int initial,float lift,const int* models,const float* tilt) {
    return setFleetPoses(b,rows,n,initial,lift,models,tilt,2);
}

// FRotator is transmitted in degrees. Preserve all three raw values through
// actor construction, including wound angles, without narrowing to SI yaw.
API int px_fleet_set_rotators(Batch* b,const float* rows,int n,int initial,float lift,const int* models,const float* angles) {
    if(n && !angles) return -1;
    return setFleetPoses(b,rows,n,initial,lift,models,angles,3);
}

API int px_fleet_set_multi(Batch* b,const float* rows,int n,int initial,float lift,const int* models) {
    return px_fleet_set_poses(b,rows,n,initial,lift,models,nullptr);
}

// BackgroundActivity::_destroy_actor calls actor.destroy() before later
// spawn commands in the same update. Keep the slot vacant until _publish.
API int px_fleet_destroy_actor(Batch* b,int id) {
    if(!b || b->n!=1 || id<=0) return -1;
    auto& w=b->worlds[0];
    if(!w.spawned || !w.native()) return -2;
    try {
        for(auto& v:w.fleet) if(v && v->actorId==PxU32(id)) {
            v.reset();
            w.prepareManager();
            return 1;
        }
    } catch(...) {return -3;}
    return 0;
}

// Only before px_reset. The registered CDP actor may join after several
// neutral frames and receive a later position-only teleport or handbrake.
API int px_fleet_setup_event(Batch* b,int slot,int id,int join,int move,int brake,const float* location) {
    if(!b || b->n!=1 || slot< -1 || join<0 || move< -1 || brake< -1) return -1;
    auto& w=b->worlds[0];
    if(!w.fleetStaged || slot>=int(w.fleet.size()) || !w.settlePerFrame) return -2;
    int ticks=int(w.settleSteps.size()/w.settlePerFrame);
    if(join>=ticks || move>=ticks || brake>=ticks || (move>=0 && move<join) ||
       (brake>=0 && brake<join) || (move>=0)!=bool(location)) return -3;
    World* v=slot<0?&w:w.fleet[slot].get();
    if(!v || v->joinAfter>=0 || v->moveAfter>=0 || (slot<0?(id || join || brake>=0):
       (id<=0 || v->actorId!=PxU32(id) || !v->awaitingScene || v->body->getScene() || v->hybridOff))) return -4;
    if(location) {
        const PxVec3 p=PxVec3(location[0],location[1],location[2])*100.f;
        if(!p.isFinite()) return -5;
        v->setupLocation=p;
        v->moveAfter=move;
    }
    v->brakeAfter=brake;
    if(join>0) {
        v->joinAfter=join;
        w.prepareManager();
    }
    return 0;
}

API int px_fleet_set(Batch* b,const float* rows,int n,int initial,float lift) {
    return px_fleet_set_multi(b,rows,n,initial,lift,nullptr);
}

// Persistent raw input, scoped to this actor's lifetime (not the reusable slot).
API int px_fleet_handbrake(Batch* b,int slot,int id,int enabled) {
    if(!b || b->n!=1 || slot<0 || size_t(slot)>=b->worlds[0].fleet.size() ||
       (enabled!=0 && enabled!=1)) return -1;
    auto& v=b->worlds[0].fleet[slot];
    if(!v || id<=0 || v->actorId!=PxU32(id)) return -2;
    v->handbrake=enabled!=0;
    return 0;
}

// Keep px_fleet_read's existing width. Expose the post-smoothing SDK input
// separately so tests can distinguish a real handbrake from a fixed body.
API float px_fleet_handbrake_input(Batch* b,int slot,int id) {
    if(!b || b->n!=1 || slot<0 || size_t(slot)>=b->worlds[0].fleet.size()) return -1.f;
    const auto& v=b->worlds[0].fleet[slot];
    if(!v || id<=0 || v->actorId!=PxU32(id)) return -2.f;
    if(v->hybridOff) return 0.f;
    return v->car->mDriveDynData.getAnalogInput(PxVehicleDrive4WControl::eANALOG_INPUT_HANDBRAKE);
}

// id, x/y/z/yaw/vx/vy/yaw_rate, gear, rpm, 4 supports, wheel rates,
// engine inputs (throttle, brake, steer), vz, mass and UE component angles.
API int px_fleet_width() {return 25;}
template<int Width>
static int readFleetState(Batch* b,int n,float* out) {
    static_assert(Width==25 || Width==26);
    if(!b || !out || b->n!=1 || n!=int(b->worlds[0].fleet.size())) return -1;
    const auto& w=b->worlds[0];
    for(int j=0;j<n;++j) {
        auto d=out+j*Width;
        std::fill(d,d+Width,0.f);
        const auto& v=w.fleet[j];
        if(!v) continue;
        if(v->body->getScene()!=w.scene || v->body->getRigidBodyFlags().isSet(PxRigidBodyFlag::eKINEMATIC)!=v->hybridOff) return -2;
        d[0]=float(v->actorId);
        v->read(d+1);
        const auto rot=rotation426::angles(v->rootRotation);
        d[22]=v->body->getMass();
        d[23]=rot.Pitch;
        d[24]=rot.Roll;
        // WorldObserver passes the native component rotator to ALSM.
        // Keep the ordinary SI state, avoiding a float-radian round trip for TM.
        if constexpr(Width==26) d[25]=rot.Yaw;
        if(v->hybridOff) {
            std::fill(d+5,d+8,0.f);
            continue;
        }
        if(!v->car) return -3;
        const auto& drive=v->car->mDriveDynData;
        d[8]=float(v->controlGear)-1;
        d[9]=drive.getEngineRotationSpeed()*(60.f/(2.f*PxPi));
        for(PxU32 i=0;i<4;++i) {
            d[10+i]=v->wheel_state[i].isInAir?0.f:1.f;
            d[14+i]=v->car->mWheelsDynData.getWheelRotationSpeed(i);
        }
        d[18]=drive.getAnalogInput(PxVehicleDrive4WControl::eANALOG_INPUT_ACCEL);
        d[19]=drive.getAnalogInput(PxVehicleDrive4WControl::eANALOG_INPUT_BRAKE);
        d[20]=drive.getAnalogInput(PxVehicleDrive4WControl::eANALOG_INPUT_STEER_RIGHT)-
              drive.getAnalogInput(PxVehicleDrive4WControl::eANALOG_INPUT_STEER_LEFT);
        d[21]=v->body->getLinearVelocity().z*.01f;
    }
    return 0;
}
API int px_fleet_read(Batch* b,int n,float* out) {
    return readFleetState<25>(b,n,out);
}
API int px_fleet_read_rotator(Batch* b,int n,float* out) {
    return readFleetState<26>(b,n,out);
}

namespace {
// USkeletalMeshComponent::OnUpdateTransform -> UpdateKinematicBonesToAnim.
// TeleportPhysics writes InSpaceBases[BoneIndex] * CurrentLocalToWorld
// directly. A MoveComponent target would introduce a second integration.
PxTransform currentRootBone(const World& v,PxVec3& component) {
    const auto body=v.body->getGlobalPose();
    component=v.rootComponent.location;
    const auto inverse=v.rootRotation.getConjugate();
    return PxTransform(rotation426::rotatePosition(inverse,body.p-component),
                       rotation426::product(inverse,body.q));
}
void teleportComponent(World& v,const PxTransform& requested) {
    PxVec3 component;
    const auto bone=v.paused?v.paused->bone:currentRootBone(v,component);
    v.rootComponent.set(requested.p,requested.q);
    v.rootRotation=v.rootComponent.rotation();
    v.frameForward=rotation426::forward(v.rootRotation);
    if(v.paused) v.paused->component=v.rootComponent.location;
    const auto p=v.rootComponent.location+rotation426::rotatePosition(v.rootRotation,bone.p);
    const auto q=rotation426::product(v.rootRotation,bone.q);
    v.body->setGlobalPose(PxTransform(p,q));
}
}

// Only explicit ScenarioRunner set_transform / set_target_velocity calls.
// The regular control path above deliberately cannot modify a live transform.
static int fleetRequest(Batch* b,int slot,int id,const float* pose,const float* velocity,bool rotator) {
    if(!b || b->n!=1 || slot<0 || slot>=int(b->worlds[0].fleet.size())) return -1;
    auto& v=b->worlds[0].fleet[slot];
    if(!v || !v->body || id<=0 || v->actorId!=PxU32(id)) return -2;
    // Validate both commands, including their cm conversion, before either
    // modifies an actor. set_target_velocity is in world axes (not local).
    const auto speed=velocity?100.f*PxVec3(velocity[0],velocity[1],velocity[2]):PxVec3(0.f);
    if(!speed.isFinite()) return -3;
    if(pose) {
        for(int j=0;j<(rotator?6:4);++j) if(!std::isfinite(pose[j])) return -3;
        const auto degrees=rotator?pose[4]:float(double(pose[3])*(180./3.14159265358979323846));
        // SinCos reduces half-angles with a signed 32-bit quotient.
        if(!std::isfinite(degrees) || std::abs(degrees)>=720.f*2147483648.f) return -3;
        if(rotator && (std::abs(pose[3])>=720.f*2147483648.f || std::abs(pose[5])>=720.f*2147483648.f))
            return -3;
        const auto rotation=rotator?rotation426::quaternion(pose[3],degrees,pose[5]):ueYaw(degrees);
        if(!rotation.isSane()) return -3;
        const auto transform=PxTransform(100.f*PxVec3(pose[0],pose[1],pose[2])-v->worldOrigin,rotation);
        if(!transform.isSane()) return -3;
        teleportComponent(*v,transform);
    }
    if(velocity && !v->hybridOff) v->body->setLinearVelocity(speed);
    return 0;
}

API int px_fleet_request(Batch* b,int slot,int id,const float* pose,const float* velocity) {
    return fleetRequest(b,slot,id,pose,velocity,false);
}

// [global x,y,z in metres, pitch,yaw,roll in degrees], as in carla.Transform.
API int px_fleet_request_rotator(Batch* b,int slot,int id,const float* pose,const float* velocity) {
    return fleetRequest(b,slot,id,pose,velocity,true);
}

// A non-reversing VehicleControl for one scene input frame. The SDK does
// not allow indexing beyond the actual ratios loaded for the current model.
API int px_fleet_manual_gear(Batch* b,int slot,int id,int gear) {
    if(!b || b->n!=1 || slot<0 || size_t(slot)>=b->worlds[0].fleet.size()) return -1;
    const auto& v=b->worlds[0].fleet[slot];
    if(!v || !v->body || !v->car || id<=0 || v->actorId!=PxU32(id) || v->hybridOff) return -2;
    if(gear<0 || gear>=int(PxVehicleGearsData::eGEARSRATIO_COUNT)-int(PxVehicleGearsData::eNEUTRAL))
        return -3;
    const PxU32 target=PxVehicleGearsData::eNEUTRAL+PxU32(gear);
    if(target>=v->car->mDriveSimData.getGearsData().mNbRatios) return -3;
    v->manualTarget=target;
    return 0;
}

API int px_fleet_gear_state(Batch* b,int slot,int* out,int count) {
    if(!b || b->n!=1 || !out || count!=3 || slot<0 || size_t(slot)>=b->worlds[0].fleet.size()) return -1;
    const auto& v=b->worlds[0].fleet[slot];
    if(!v || !v->car) return -2;
    const auto& drive=v->car->mDriveDynData;
    out[0]=int(drive.getCurrentGear())-int(PxVehicleGearsData::eNEUTRAL);
    out[1]=int(drive.getTargetGear())-int(PxVehicleGearsData::eNEUTRAL);
    out[2]=int(drive.getUseAutoGears());
    return 0;
}

// One active VehicleVelocityControl tick before physics. Target is local m/s.
// A disabled drive is moved by the Traffic Manager's ApplyTransform branch.
API int px_fleet_constant(Batch* b,int slot,int id,const float* velocity) {
    if(!b || b->n!=1 || !velocity || slot<0 || slot>=int(b->worlds[0].fleet.size())) return -1;
    const auto& v=b->worlds[0].fleet[slot];
    if(!v || id<=0 || v->actorId!=PxU32(id) || !v->body) return -2;
    const PxVec3 target=100.f*PxVec3(velocity[0],velocity[1],velocity[2]);
    if(!target.isFinite()) return -3;
    if(v->hybridOff) return 0;
    return carla426::constantVelocity(*v->body,v->rootRotation,target)?0:-3;
}

// Each entry binds by slot AND actor id after the complete fleet has been
// published. No retired slot is forwarded to a new Python listener.
API int px_fleet_listen(Batch* b,const int* rows,int n) {
    if(!b || b->n!=1 || n<0 || (n && !rows)) return -1;
    auto& w=b->worlds[0];
    if(!w.contacts || !w.contacts->nativeCM || n>int(w.fleet.size())) return -2;
    for(int i=0;i<n;++i) {
        const int slot=rows[2*i];
        if(slot<0 || slot>=int(w.fleet.size()) || (i && slot<=rows[2*i-2])) return -3;
        const auto& v=w.fleet[slot];
        if(!v || !v->body || v->actorId!=PxU32(rows[2*i+1])) return -4;
    }
    try {
        auto& listeners=w.contacts->listeners;
        listeners.resize(n);
        for(int i=0;i<n;++i) {
            listeners[i].slot=rows[2*i];
            listeners[i].actor=w.fleet[listeners[i].slot]->body;
        }
    } catch(...) {return -5;}
    return 0;
}

// ActorFlow's original callback takes no event parameters and is idempotent.
// Report only the first valid CARLA hit on each listening body this tick.
API int px_fleet_listener_hits(Batch* b,float* rows,int n) {
    if(!b || b->n!=1 || n<0 || (n && !rows)) return -1;
    auto& w=b->worlds[0];
    if(!w.contacts || w.contacts->overflow) return -2;
    int count=0;
    for(const auto& item:w.contacts->listeners) if(!item.sensor.hits.empty()) {
        if(count==n) return -3;
        auto* row=rows+count*11;
        row[0]=float(item.slot);
        std::memcpy(row+1,item.sensor.hits.front().row,10*sizeof(float));
        ++count;
    }
    return count;
}

// Guard against incomplete streaming corridors. Never supply an artificial
// plane or spawn actors on a different level of a multi-level intersection.
API int px_fleet_support_pose(Batch* b,const float* pose,int id,float pitch,float roll) {
    if(!b || b->n!=1 || !pose) return -1;
    auto& w=b->worlds[0];
    for(int j=0;j<4;++j) if(!std::isfinite(pose[j])) return -2;
    struct StaticQuery : PxQueryFilterCallback {
        PxFilterData wheel;
        PxQueryHitType::Enum preFilter(const PxFilterData&,const PxShape* shape,
                                      const PxRigidActor*,PxHitFlags& flags) override {
            return groundFilter(wheel,shape->getQueryFilterData(),nullptr,0,flags);
        }
        PxQueryHitType::Enum postFilter(const PxFilterData&,const PxQueryHit&) override {
            return PxQueryHitType::eBLOCK;
        }
    } filter;
    auto& wheels=w.car->mWheelsSimData;
    if(id<0 || size_t(id)>w.models.size() || (id && w.models[id-1].stream.empty())) return -3;
    auto* asset=id?&w.models[id-1]:nullptr;
    if(!std::isfinite(pitch) || !std::isfinite(roll)) return -2;
    const float yaw=float(double(pose[3])*(180./3.14159265358979323846));
    const PxTransform start(100.f*PxVec3(pose[0],pose[1],pose[2])-w.worldOrigin,
                  (pitch==0.f && roll==0.f)?ueYaw(yaw):rotation426::quaternion(pitch,yaw,roll));
    const auto cm=start*w.body->getCMassLocalPose();
    PxQueryFilterData opts(PxQueryFlag::eSTATIC|PxQueryFlag::ePREFILTER);
    int supports=0;
    for(PxU32 j=0;j<4;++j) {
        filter.wheel=asset?asset->wheelQuery[j]:wheels.getSceneQueryFilterData(j);
        auto point=cm.transform(wheels.getWheelCentreOffset(j));
        if(asset) {
            const auto c=asset->data.com;
            const auto p=asset->data.wheels[j].centre;
            point=start.transform(PxVec3(c[0]+p[0],c[1]+p[1],c[2]+p[2]));
        }
        point.z=start.p.z+100.f;
        PxRaycastBuffer hit;
        if(w.scene->raycast(point,PxVec3(0,0,-1),200.f,hit,PxHitFlag::eDEFAULT,opts,&filter)
           && hit.hasBlock) ++supports;
    }
    return supports;
}
API int px_fleet_support_model(Batch* b,const float* pose,int id) {
    return px_fleet_support_pose(b,pose,id,0.f,0.f);
}
API int px_fleet_support(Batch* b,const float* pose) {
    return px_fleet_support_model(b,pose,0);
}
