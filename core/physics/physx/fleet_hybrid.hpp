// Include after fleet.hpp. The world owns a persistent chassis for every slot.
// The mesh re-registers its PhysicsAsset on disable. Its collision shapes
// stay available while its movement component owns no SDK drive.
namespace {
void resetDriveState(World& v) {
    // OnDestroyPhysicsState doesn't call StopMovementImmediately. Retain the
    // UE frame ramp, which is paused by the !PVehicle guard in PreTick.
    v.airborne=false;
    v.manualTarget=PxVehicleGearsData::eGEARSRATIO_COUNT;
    v.controlGear=PxVehicleGearsData::eNEUTRAL;
    for(auto& wheel:v.wheel_state) {
        wheel=PxWheelQueryResult();
        wheel.isInAir=true;
    }
}

void hybridSuspend(World& owner,World& v,int slot) {
    // ACarlaWheeledVehicle::SetSimulatePhysics ends with ResetConstraints.
    v.openDoor.reset();
    // PhysAnim.cpp: blend the simulated bone into component space before
    // USkeletalMeshComponent switches to animation-driven poses.
    auto saved=std::make_unique<PausedDrive>(*v.car);
    const PxTransform pose=v.body->getGlobalPose();
    saved->bone=currentRootBone(v,saved->component);

    // Preserve private PhysicsAsset shapes and their original UE filters.
    // PxCloneDynamic does not copy shape userData, and the 3.4 factory
    // supplies angular damping to both setters. Restore linear explicitly.
    auto release=[](PxRigidDynamic* p){p->release();};
    std::unique_ptr<PxRigidDynamic,decltype(release)> clone(
        check(PxCloneDynamic(*sdk().px,pose,*v.body)),release);
    clone->setLinearDamping(v.body->getLinearDamping());
    clone->setLinearVelocity(PxVec3(0.f));
    clone->setAngularVelocity(PxVec3(0.f));
    if(clone->getNbShapes()!=v.body->getNbShapes())
        throw std::runtime_error("Hybrid shape count differs");
    for(PxU32 n=clone->getNbShapes();n>0;--n) {
        PxShape *from=nullptr,*to=nullptr;
        if(v.body->getShapes(&from,1,n-1)!=1 || clone->getShapes(&to,1,n-1)!=1 ||
           to==from || !to->isExclusive() || from->getGeometryType()!=to->getGeometryType())
            throw std::runtime_error("Expected private hybrid shape");
        to->userData=from->userData;
        // Remove the extra SetupVehicleShapes geometry only. The original
        // PhysicsAsset and its scene query flags are kept unchanged.
        for(PxU32 wheel=0;wheel<4;++wheel) {
            if(saved->wheels->getWheelShapeMapping(wheel)!=PxI32(n-1)) continue;
            clone->detachShape(*to);
            saved->wheels->setWheelShapeMapping(wheel,-1);
            break;
        }
    }
    PxQuat axes;
    clone->setMassSpaceInertiaTensor(PxMassProperties::getMassSpaceInertia(v.chassisMass.inertiaTensor,axes));
    clone->setMass(v.chassisMass.mass);
    clone->setCMassLocalPose(PxTransform(v.chassisMass.centerOfMass,axes));
    clone->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
    v.car->free();
    v.car=nullptr;
    v.scene->removeActor(*v.body);
    v.body->release();
    v.body=clone.release();
    v.paused=std::move(saved);
    v.hybridOff=true;
    resetDriveState(v);
    v.scene->addActor(*v.body);
    if(owner.contacts) for(auto& watcher:owner.contacts->listeners)
        if(watcher.slot==slot) watcher.actor=v.body;
}

void hybridResume(World& owner,World& v,const float* velocity) {
    v.openDoor.reset();
    // SetRootBodyIndex runs before SetupVehicleMass. Derive the new root
    // offset from the re-registered body, in the current local world.
    const auto pose=v.body->getGlobalPose();
    const auto q=pose.q.getConjugate();
    v.toRoot=rotation426::product(q,v.rootRotation);
    v.toRootTranslation=rotation426::rotatePosition(q,v.paused->component-pose.p);
    v.body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,false);
    v.setupMovementMass();
    setupFleetDrive(owner,v,*v.paused->wheels,v.paused->drive);
    resetDriveState(v);
    v.paused.reset();
    v.hybridOff=false;
    // ALSM restores the previous SimulationState velocity, not its new
    // displacement estimate. Set it after the SDK rest-state call.
    if(velocity) {
        v.body->setLinearVelocity(PxVec3(velocity[0],velocity[1],velocity[2])*100.f);
    }
    v.body->wakeUp();
}
}

// [id, mode (0 unobserved, 1 physical, 2 hybrid), xyz metres, yaw/pitch/roll
// degrees, restore flag, vx/vy/vz metres per second]. No controls on the ego.
API int px_fleet_hybrid(Batch* b,int n,const float* rows) {
    if(!b || b->n!=1 || n<0 || n>1024 || (n && !rows)) return -1;
    auto& w=b->worlds[0];
    if(n!=int(w.fleet.size())) return -2;
    for(int j=0;j<n;++j) {
        const auto& v=w.fleet[j];
        const auto* r=rows+j*12;
        for(int k=0;k<12;++k) if(!std::isfinite(r[k])) return -3;
        if(r[0]!=(v?float(v->actorId):0.f)) return -4;
        if(r[1]!=0.f && r[1]!=1.f && r[1]!=2.f) return -5;
        if(r[8]!=0.f && (r[8]!=1.f || r[1]!=1.f)) return -5;
        if(!v) {
            if(r[1]!=0.f) return -5;
            continue;
        }
        if(v->awaitingScene) {
            // Unobserved bodies have no TM target until their first snapshot.
            if(v->body->getScene() || r[1]==2.f || r[8]) return -6;
            continue;
        }
        if(bool(v->car)==v->hybridOff || bool(v->paused)!=v->hybridOff || v->body->getScene()!=w.scene ||
           v->body->getRigidBodyFlags().isSet(PxRigidBodyFlag::eKINEMATIC)!=v->hybridOff) return -6;
        if(r[1]==2.f && !(PxVec3(r[2],r[3],r[4])*100.f).isFinite()) return -3;
        if(r[8] && !(PxVec3(r[9],r[10],r[11])*100.f).isFinite()) return -3;
    }
    bool changed=false;
    try {
        for(int j=0;j<n;++j) {
            const auto* r=rows+j*12;
            if(!r[1]) continue;
            auto& v=*w.fleet[j];
            if(r[1]==1.f) {
                if(v.hybridOff) {
                    hybridResume(w,v,r[8]?r+9:nullptr);
                    changed=true;
                }
                continue;
            }
            if(!v.hybridOff) {
                hybridSuspend(w,v,j);
                changed=true;
            }
            const auto root=rotation426::quaternion(r[6],r[5],r[7]);
            teleportComponent(v,PxTransform(PxVec3(r[2],r[3],r[4])*100.f-v.worldOrigin,root));
        }
        if(changed) w.prepareManager();
        return 0;
    } catch(...) {return -7;}
}
