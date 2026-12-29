// Stock four-wheel PxConvexMeshGeometry shapes are separate from the
// PhysicsAsset and from the suspension scene query. Keep the 0.9.15 owner,
// filter words and wheel mappings; the UE shader rejects their rigid pairs.
namespace {
void mountCarWheels(World& owner,World& v,PxVehicleWheelsSimData& sim) {
    if(!owner.driveWheel) return;
    const auto& box=owner.driveWheelExtents;
    for(PxU32 i=0;i<4;++i) {
        if(sim.getWheelShapeMapping(i)!=-1) throw std::runtime_error("Drive already has wheel geometry");
        const auto& wheel=sim.getWheelData(i);
        const auto q=sim.getSceneQueryFilterData(i);
        if(!q.word0 || q.word1 || q.word2 || q.word3!=12582915u)
            throw std::runtime_error("Incorrect SetupVehicleShapes filter");
        const PxVec3 scale(wheel.mRadius/box.x,wheel.mWidth/box.y,wheel.mRadius/box.z);
        const PxConvexMeshGeometry geometry(owner.driveWheel->convex,PxMeshScale(scale));
        const auto index=v.body->getNbShapes();
        auto* shape=check(PxRigidActorExt::createExclusiveShape(*v.body,geometry,*owner.driveWheelMaterial));
        PxShape* attached=nullptr;
        if(index>=255 || v.body->getShapes(&attached,1,index)!=1 || attached!=shape ||
           PxU8(shape->getFlags())!=11)
            throw std::runtime_error("Unexpected wheel mapping or shape flags");
        shape->setQueryFilterData(q);
        if(&owner==&v) {
            // The existing standalone hero drive was set up before its
            // optional wheel stream was installed. All other drives use
            // the SDK rest poses during setup, including hybrid resumes.
            const auto pose=v.body->getCMassLocalPose();
            shape->setLocalPose(PxTransform(pose.p+sim.getWheelCentreOffset(i),pose.q));
        }
    }
}

void trimClonedWheels(const World& parent,PxRigidDynamic& clone) {
    if(!parent.cloneSetup) return;
    for(PxU32 n=4;n>0;--n) {
        const auto index=parent.car->mWheelsSimData.getWheelShapeMapping(n-1);
        PxShape* wheel=nullptr;
        if(index<0 || PxU32(index+1)!=clone.getNbShapes() || clone.getShapes(&wheel,1,PxU32(index))!=1 ||
            !wheel->isExclusive() || wheel->getGeometryType()!=PxGeometryType::eCONVEXMESH ||
            wheel->getSimulationFilterData().word1)
            throw std::runtime_error("Ambiguous cloned wheel");
        clone.detachShape(*wheel);
    }
}
}

// Called once before the first staged vehicle. The same immutable CVXM is
// also used by the component overlap checks. Shape instances are per actor.
API int px_fleet_drive_wheels(Batch* b,PxU8* stream,int bytes,const float* box,const PxU8* digest) {
    if(!b || b->n!=1 || !stream || bytes<64 || bytes>8388608 ||
       !box || !digest || std::memcmp(stream,"NXS\x01" "CVXM",8)) return -1;
    auto& w=b->worlds[0];
    if(!w.native() || !w.car || !w.body) return -2;
    const PxVec3 dims(box[0],box[1],box[2]);
    if(!dims.isFinite() || dims.minElement()<=0.f) return -3;
    if(w.driveWheel) return w.driveWheelExtents==dims && w.driveWheel->bytes==bytes?0:-4;
    if(w.spawned || !w.fleet.empty() || w.body->getNbShapes()!=2) return -5;
    try {
        bool shared=false;
        w.driveWheel=roadGeometry(*sdk().px,stream,bytes,digest,shared,true);
        if(!w.driveWheel || !w.driveWheel->convex || !w.driveWheel->convex->getNbPolygons()) return -6;
        w.driveWheelExtents=dims;
        w.driveWheelMaterial=check(sdk().px->createMaterial(0.f,0.f,0.f));
        w.cloneSetup.reset(check(PxVehicleWheelsSimData::allocate(4)));
        *w.cloneSetup=w.car->mWheelsSimData;
        mountCarWheels(w,w,w.car->mWheelsSimData);
        carla426::mapDriveWheels(w.body,&w.car->mWheelsSimData);
        return 0;
    } catch(...) { return -7; }
}

// Diagnostic access to the actual SDK shapes. slot -1 is the ego.
// Return 0 when hybrid physics has removed the four shapes.
API int px_fleet_drive_shapes(Batch* b,int slot,float* rows,PxU32* masks,int count) {
    if(!b || b->n!=1 || !rows || !masks || count!=4 || slot< -1) return -1;
    auto& w=b->worlds[0];
    if(slot>=int(w.fleet.size())) return -2;
    auto* v=slot<0?&w:w.fleet[slot].get();
    if(!v || !v->body) return -2;
    if(v->hybridOff || !v->car || !w.driveWheel) return 0;
    if(v->modelId && w.models.at(v->modelId-1).bikeWheel) return 0;
    for(PxU32 i=0;i<4;++i) {
        const auto idx=v->car->mWheelsSimData.getWheelShapeMapping(i);
        PxShape* s=nullptr;
        PxConvexMeshGeometry g;
        PxMaterial* m=nullptr;
        if(idx<0 || v->body->getShapes(&s,1,PxU32(idx))!=1 || !s->getConvexMeshGeometry(g)
           || g.convexMesh!=w.driveWheel->convex || s->getMaterials(&m,1)!=1) return -3;
        auto* r=rows+17*i;
        const auto p=s->getLocalPose();
        r[0]=float(idx);
        for(int j=0;j<3;++j){r[1+j]=g.scale.scale[j];r[4+j]=p.p[j];}
        r[7]=p.q.x; r[8]=p.q.y; r[9]=p.q.z; r[10]=p.q.w;
        r[11]=float(PxU8(s->getFlags())); r[12]=s->getContactOffset(); r[13]=s->getRestOffset();
        r[14]=m->getStaticFriction(); r[15]=m->getDynamicFriction(); r[16]=m->getRestitution();
        const auto q=s->getQueryFilterData(),f=s->getSimulationFilterData();
        static_assert(sizeof(PxFilterData)==16);
        std::memcpy(masks+i*8,&q,16);
        std::memcpy(masks+i*8+4,&f,16);
    }
    return 4;
}
