// ACarlaWheeledVehicle::OpenDoorPhys, unit-scale FL component profile.
// While closed the original component has NoCollision. The hidden paired
// rear door is also NoCollision and never participates in the solver.
namespace {
PxTransform localDoorPose(const PxTransform& parent,const float* pose) {
    const auto relative=rotation426::quaternion(pose[3],pose[4],pose[5]);
    return PxTransform(parent.p+rotation426::rotatePosition(parent.q,PxVec3(pose[0],pose[1],pose[2])),
                       rotation426::product(parent.q,relative).getNormalized());
}

PxTransform doorJointFrame(const PxTransform& component,const PxTransform& joint,const PxQuat& offset) {
    // InitComponentConstraint recomputes the two anchors from the current
    // bodies. Frame 2 alone receives the angular rotation offset.
    const auto inv=component.q.getConjugate();
    return PxTransform(rotation426::rotatePosition(inv,joint.p-component.p),
        rotation426::product(inv,rotation426::product(joint.q,offset)).getNormalized());
}

World* doorOwner(Batch* batch,int slot,int id) {
    if(!batch || batch->n!=1 || slot<0 || id<1) return nullptr;
    auto& root=batch->worlds[0];
    if(!root.contacts || !root.contacts->nativeCM || !root.spawned || size_t(slot)>=root.fleet.size()) return nullptr;
    auto* v=root.fleet[slot].get();
    return v && v->actorId==PxU32(id) && v->body && v->body->getScene()==root.scene?v:nullptr;
}
}

// Leaf and hinge component transforms (local cm, pitch/yaw/roll degrees),
// mass, offset yaw, Swing1 limit, Swing2 limit, DoorOpenStrength.
API int px_fleet_open_fl(Batch* batch,int slot,int id,const float* setup,int width,
                         const PropShape* parts,int count) {
    auto* v=doorOwner(batch,slot,id);
    if(!v || !setup || width!=17 || !parts || count<1 || count>8) return -1;
    if(v->openDoor) return -2;
    for(int i=0;i<width;++i) if(!std::isfinite(setup[i])) return -3;
    const float mass=setup[12],offset=setup[13],swing1=setup[14],swing2=setup[15],strength=setup[16];
    if(mass<=0 || strength<=0 || swing1<1.f || swing1>=179.f || swing2<1.f || swing2>=179.f) return -3;
    try {
        auto& root=batch->worlds[0];
        const auto body=v->body->getGlobalPose();
        const auto p=v->paused?v->paused->component:
                     body.p+rotation426::rotatePosition(body.q,v->toRootTranslation);
        const PxTransform parent(p,v->rootRotation);
        const auto leaf=localDoorPose(parent,setup);
        const auto hinge=localDoorPose(parent,setup+6);
        std::unique_ptr<SceneProp> door;
        int status=makeComponent(root,leaf,parts,count,0x40000000u+2u*PxU32(slot),
                                 v->fleetTag,mass,true,door);
        if(status) return status-10;
        const auto f1=doorJointFrame(door->body->getGlobalPose(),hinge,PxQuat(PxIdentity));
        const auto f2=doorJointFrame(body,hinge,rotation426::quaternion(0.f,offset,0.f));
        if(!f1.isValid() || !f2.isValid()) return -4;
        auto* joint=door->joint=check(carla426::createDoorJoint(sdk().px,door->body,f1,v->body,f2));
        carla426::configureDoorJoint(joint,sdk().px,swing1,swing2,strength);
        // UPhysicsConstraintComponent::SetAngularOrientationTarget stores
        // a Rotator. Preserve the intermediate quaternion conversion.
        const auto degrees=rotation426::angles(rotation426::quaternion(0.f,offset<0.f?-swing1:swing1,0.f));
        const auto target=rotation426::quaternion(degrees.Pitch,degrees.Yaw,degrees.Roll);
        joint->setDrivePosition(PxTransform(PxVec3(0.f),target));
        joint->setDriveVelocity(PxVec3(0.f),PxVec3(0.f));
        door->body->wakeUp();
        if(!v->hybridOff) v->body->wakeUp();
        v->openDoor=std::move(door);
        return 0;
    } catch(...) {return -5;}
}

// Return frame data without reapplying a target or waking either body.
// XYZ m, yaw/pitch/roll deg, linear m/s, angular rad/s, mass, relative yaw
// in degrees, constraint swing in radians and the number of loaded shapes.
API int px_fleet_read_fl(Batch* batch,int slot,int id,float* out,int width) {
    auto* v=doorOwner(batch,slot,id);
    if(!v || !out || width!=16) return -1;
    if(!v->openDoor) return 0;
    const auto& d=*v->openDoor;
    const auto pose=d.body->getGlobalPose();
    const auto xyz=(pose.p+v->worldOrigin)*.01f;
    const auto pyr=rotation426::angles(pose.q);
    const auto linear=PxRigidBodyExt::getVelocityAtPos(*d.body,pose.p)*.01f;
    const auto omega=d.body->getAngularVelocity();
    const auto rel=rotation426::product(v->rootRotation.getConjugate(),pose.q);
    out[0]=xyz.x;out[1]=xyz.y;out[2]=xyz.z;
    out[3]=pyr.Yaw;out[4]=pyr.Pitch;out[5]=pyr.Roll;
    out[6]=linear.x;out[7]=linear.y;out[8]=linear.z;
    out[9]=omega.x;out[10]=omega.y;out[11]=omega.z;
    out[12]=d.body->getMass();out[13]=rotation426::yaw(rel);
    out[14]=d.joint->getSwingZAngle();out[15]=float(d.body->getNbShapes());
    return 1;
}

API int px_fleet_close_fl(Batch* batch,int slot,int id) {
    auto* v=doorOwner(batch,slot,id);
    if(!v) return -1;
    v->openDoor.reset();
    return 0;
}
