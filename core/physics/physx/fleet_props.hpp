// Cooked UStaticMeshComponent bodies used by scenarios and vehicle doors. These
// are ordinary members of the existing vehicle PxScene, never trajectory rows.
struct PropShape {
    PxU32 kind, bytes;                 // 0 triangle, 1 convex, 2 box
    const PxU8* stream;
    float xyz[3], pyr[3], half[3];     // shape-local cm and UE degrees
};

static int makeComponent(World& world,const PxTransform& t,const PropShape* parts,int count,
                         PxU32 owner,const PxFilterData& tag,float overrideKg,bool disableGravity,
                         std::unique_ptr<SceneProp>& result) {
    if(!parts || count<1 || count>8 || !t.isValid() || result) return -1;
    try {
        auto& px=*sdk().px;
        auto& c=*world.contacts;
        auto prop=std::make_unique<SceneProp>();
        prop->tag=tag;
        auto vec=[](const float* p){return PxVec3(p[0],p[1],p[2]);};
        auto release=[](auto* p){if(p) p->release();};
        // All supported components use the checked default physical material.
        auto* material=world.defaultPhysical;
        auto& body=*(prop->body=check(px.createRigidDynamic(t)));
        body.setRigidBodyFlag(PxRigidBodyFlag::eUSE_KINEMATIC_TARGET_FOR_SCENE_QUERIES,true);
        if(disableGravity) body.setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
        prop->dynamic=overrideKg>0;
        body.setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,!prop->dynamic);
        const PxShape* contributors[8]={};
        PxU32 n=0;
        for(int i=0;i<count;++i) {
            const auto& item=parts[i];
            const auto ext=vec(item.half);
            if(item.kind>2 || !ext.isFinite() || !vec(item.xyz).isFinite() ||
               !vec(item.pyr).isFinite()) return -4;
            if(item.kind!=2 && (!item.stream || item.bytes<64 || item.bytes>8u*1024u*1024u ||
               std::memcmp(item.stream,item.kind==0?"NXS\x01" "MESH":"NXS\x01" "CVXM",8))) return -4;
            PxShape* s=nullptr;
            if(item.kind==2) {
                PxBoxGeometry geo(ext);
                if(!geo.isValid()) return -4;
                s=check(PxRigidActorExt::createExclusiveShape(body,geo,*material));
            } else {
                PxDefaultMemoryInputData src(const_cast<PxU8*>(item.stream),item.bytes);
                if(item.kind==1) {
                    std::unique_ptr<PxConvexMesh,decltype(release)> mesh(check(px.createConvexMesh(src)),release);
                    s=check(PxRigidActorExt::createExclusiveShape(body,PxConvexMeshGeometry(mesh.get()),*material));
                } else {
                    std::unique_ptr<PxTriangleMesh,decltype(release)> mesh(check(px.createTriangleMesh(src)),release);
                    PxU16 num=1;
                    for(PxU32 face=0;face<mesh->getNbTriangles();++face) {
                        auto index=mesh->getTriangleMaterialIndex(face);
                        if(index!=0xffff && index>=num) num=PxU16(index+1);
                    }
                    std::vector<PxMaterial*> mats(num,material);
                    s=check(PxRigidActorExt::createExclusiveShape(body,PxTriangleMeshGeometry(mesh.get()),
                            mats.data(),num,PxShapeFlag::eSCENE_QUERY_SHAPE));
                }
                if(src.tell()!=item.bytes) return -5;
            }
            const auto& a=item.pyr;
            s->setLocalPose(PxTransform(vec(item.xyz),rotation426::quaternion(a[0],a[1],a[2])));
            const auto bounds=PxGeometryQuery::getWorldBounds(s->getGeometry().any(),PxTransform(PxIdentity),1.f);
            s->setContactOffset(item.kind==0?1.f:PxClamp(.01f*bounds.getExtents().minElement(),.0001f,1.f));
            s->setRestOffset(0.f);
            // BlockAll response mask. bPhysicsStatic is false even while the
            // movable actor is kinematic, so clear the static shape bit.
            auto query=c.boxQuery;
            auto sim=c.boxSimulation;
            query.word0=owner; sim.word2=owner+1;
            sim.word3&=~PxU32(carla426::EPDF_StaticShape);
            query.word3=sim.word3 | (item.kind==0?carla426::EPDF_ComplexCollision:carla426::EPDF_SimpleCollision);
            s->setSimulationFilterData(sim);
            s->setQueryFilterData(query);
            s->userData=&prop->tag;
            if(item.kind!=0) contributors[n++]=s;
        }
        if(!n) return -6;
        auto mass=carla426::bodyMass(contributors,n,PxVec3(0.f),overrideKg);
        PxQuat axes;
        body.setMassSpaceInertiaTensor(PxMassProperties::getMassSpaceInertia(mass.inertiaTensor,axes));
        body.setMass(mass.mass);
        body.setCMassLocalPose(PxTransform(mass.centerOfMass,axes));
        body.setSolverIterationCounts(8,1);
        body.setLinearDamping(.01f);
        body.setAngularDamping(0.f);
        body.setMaxAngularVelocity(3600.f*(PxPi/180.f));
        world.scene->addActor(body);
        result=std::move(prop);
        return 0;
    } catch(...) {return -7;}
}

API int px_prop_spawn(Batch* batch,int slot,const float* pose,const PropShape* parts,int count) {
    if(!batch || batch->n!=1 || slot<0 || slot>=1024 || !pose || !parts || count<1 || count>8) return -1;
    auto& world=batch->worlds[0];
    auto& props=world.sceneProps;
    if(!world.contacts || !world.contacts->nativeCM || !world.spawned ||
       (size_t(slot)<props.size() && props[slot])) return -2;
    for(int i=0;i<6;++i) if(!std::isfinite(pose[i])) return -3;
    PxTransform t(PxVec3(pose[0],pose[1],pose[2])*100.f-world.worldOrigin,
                  rotation426::quaternion(pose[4],pose[3],pose[5]));
    if(!t.isValid()) return -3;
    try {
        if(props.size()<=size_t(slot)) props.resize(size_t(slot)+1);
        return makeComponent(world,t,parts,count,0x30000000u+2u*PxU32(slot),
                             PxFilterData(TRAFFIC_CAR+3,PxU32(slot),0,0),0.f,false,props[slot]);
    } catch(...) {return -7;}
}

// ActorTransformSetter enables physics after a subsequent snapshot has
// observed the teleport. Destroy removes the actor and its owning shape tags.
API int px_prop_enable(Batch* b,int slot,int enable) {
    if(!b || b->n!=1 || slot<0 || enable< -1 || enable>1) return -1;
    auto& props=b->worlds[0].sceneProps;
    if(size_t(slot)>=props.size() || !props[slot]) return -2;
    auto& p=props[slot];
    if(enable<0) {p.reset(); return 0;}
    if(p->dynamic==bool(enable)) return 0;
    p->body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,enable==0);
    p->dynamic=bool(enable);
    if(enable) p->body->wakeUp();
    return 0;
}

// One call for the entire contiguous scenario roster, not one per body.
API int px_prop_read(Batch* b,int base,int count,float* out) {
    if(!b || b->n!=1 || !out || base<0 || base>=1024 || count<1 || count>1024-base) return -1;
    auto& w=b->worlds[0];
    auto& props=w.sceneProps;
    std::fill(out,out+12*count,0.f);
    for(int i=0;i<count && size_t(base+i)<props.size();++i) {
        auto& p=props[base+i];
        if(!p) continue;
        const auto& body=*p->body;
        const auto pose=body.getGlobalPose();
        auto loc=(pose.p+w.worldOrigin)*.01f;
        auto rot=rotation426::angles(pose.q);
        auto v=body.getLinearVelocity()*.01f;
        auto* row=out+12*i;
        row[0]=loc.x;row[1]=loc.y;row[2]=loc.z;
        row[3]=rot.Yaw;row[4]=rot.Pitch;row[5]=rot.Roll;
        row[6]=v.x;row[7]=v.y;row[8]=v.z;
        row[9]=body.getMass();row[10]=float(body.getNbShapes());row[11]=float(p->dynamic);
    }
    return 0;
}
