// An optional pack is registered as a contiguous tail before any actor or
// overlap query exists. Leave the base catalog intact on an SDK import error.
// mode 0: begin, 1: commit, -1: discard the entire attempted tail.
API int px_fleet_bike_transaction(Batch* b,int first,int mode) {
    if(!b || b->n!=1 || first<1 || first>256 || mode< -1 || mode>1) return -1;
    auto& w=b->worlds[0];
    if(!w.fleet.empty() || w.spawnWheel) return -2;
    const size_t base=size_t(first-1);
    if(!mode) {
        if(w.bikeRegistrationStart || w.models.size()!=base || w.bikeWheelMaterial) return -3;
        w.bikeRegistrationStart=first;
        return 0;
    }
    if(w.bikeRegistrationStart!=first || w.models.size()<base) return -3;
    if(mode==1) {
        if(w.models.size()==base || !w.bikeWheelMaterial) return -4;
        for(size_t i=base;i<w.models.size();++i)
            if(!w.models[i].bikeWheel) return -4;
    } else {
        while(w.models.size()>base) w.models.pop_back();
        if(w.bikeWheelMaterial) {
            w.bikeWheelMaterial->release();
            w.bikeWheelMaterial=nullptr;
        }
    }
    w.bikeRegistrationStart=0;
    return 0;
}

// Install measured PxVehicleDrive4W parameters through the same SDK setters as
// PhysXVehicles. The hull is the original cooked stream in its body frame.
API int px_fleet_register(Batch* b,int id,const float* values,int count,const PxU8* hull,int bytes,
                          const PxU32* filters,int words) {
    if(!b || b->n!=1 || !values || count!=sizeof(ModelData)/sizeof(float) ||
       !hull || bytes<64 || bytes>8*1024*1024 || id<1 || id>256 || !filters || words!=24) return -1;
    auto& list=b->worlds[0].models;
    if(id<b->worlds[0].bikeRegistrationStart) return -1;
    for(int i=0;i<count;++i) if(!std::isfinite(values[i])) return -2;
    ModelData m;
    std::memcpy(&m,values,sizeof(m));
    if(m.mass<=0 || m.contact<=0 || m.nGears<3 || m.nGears>32 || m.curveCount<1 ||
       m.curveCount>8 || m.nGears!=int(m.nGears) || m.curveCount!=int(m.curveCount)) return -3;
    for(const auto& w:m.wheels)
        if(w.wheel[0]<=0 || w.wheel[2]<=0 || w.wheel[3]<=0 || w.suspension[4]<=0) return -4;
    try {
        if(size_t(id)>list.size()) list.resize(id);
        auto& model=list[id-1];
        if(!model.stream.empty()) return -5;
        model.data=m;
        auto filter=[&](int offset) {
            auto f=filters+offset;
            return PxFilterData(f[0],f[1],f[2],f[3]);
        };
        model.sim=filter(0);
        model.query=filter(4);
        for(int i=0;i<4;++i) model.wheelQuery[i]=filter(8+4*i);
        model.stream.assign(hull,hull+bytes);
    } catch(...) {return -6;}
    return 0;
}

// Optional extension to the existing fixed-width register ABI. Both convex
// streams are cooked in the same body frame and share one skeletal body filter.
// With bytes=0 only the vehicle movement inertia scale is supplied.
API int px_fleet_body_extra(Batch* b,int id,const PxU8* stream,int bytes,float contactCm,
                            float ix,float iy,float iz) {
    if(!b || b->n!=1 || id<1 || size_t(id)>b->worlds[0].models.size()) return -1;
    auto& world=b->worlds[0];
    auto& model=world.models[id-1];
    if(model.stream.empty() || model.hasBodyExtra || model.bikeWheel || !world.fleet.empty() ||
       id<world.bikeRegistrationStart) return -2;
    const PxVec3 scale(ix,iy,iz);
    if(!scale.isFinite() || ix<=0 || iy<=0 || iz<=0 || !std::isfinite(contactCm)) return -3;
    if(bytes==0) {
        if(contactCm!=0.f) return -4;
    } else {
        if(!stream || bytes<64 || bytes>8*1024*1024 || contactCm<=0.f ||
           std::memcmp(stream,"NXS\x01" "CVXM",8)!=0) return -4;
        try { model.secondStream.assign(stream,stream+bytes); }
        catch(...) { return -5; }
    }
    model.secondContact=contactCm;
    model.movementInertiaScale=scale;
    model.hasBodyExtra=true;
    return 0;
}

// The catalog verifies SHA-256 before crossing the ABI, as for px_ue_tile_shared.
// Only a non-welded root with identity shape poses and shared filters/material
// is supported. Index 0 and 1 still use register and body_extra, respectively.
API int px_fleet_hull_append(Batch* b,int id,int index,const PxU8* stream,int bytes,
                             float contactCm,const PxU8* hash,int hashBytes) {
    if(!b || b->n!=1 || id<1 || size_t(id)>b->worlds[0].models.size()) return -1;
    auto& world=b->worlds[0];
    auto& model=world.models[id-1];
    if(!world.fleet.empty() || model.queryReady || model.bikeWheel || model.secondStream.empty() ||
       id<world.bikeRegistrationStart)
        return -2;
    // Wheel mapping reserves 0xff. Leave room for 4 wheels.
    if(index!=model.hullCount() || index>=250 || !(contactCm>0.f) || !std::isfinite(contactCm))
        return -3;
    if(!stream || bytes<64 || bytes>8*1024*1024 || std::memcmp(stream,"NXS\x01" "CVXM",8) ||
       !hash || hashBytes!=32 || std::all_of(hash,hash+32,[](PxU8 v){return !v;})) return -4;
    try {
        bool shared=false;
        auto mesh=roadGeometry(*sdk().px,const_cast<PxU8*>(stream),bytes,hash,shared,true);
        if(!mesh->convex || !mesh->convex->getNbPolygons()) return -5;
        model.additional.push_back({std::move(mesh),contactCm});
    } catch(...) {return -5;}
    return 0;
}

// UVehicleWheel's default /Engine/EngineMeshes/Cylinder is a triangle mesh.
// Do not substitute the car Wheel_Shape, or give these wheels contact response.
API int px_fleet_bike_mesh(Batch* b,int id,int hullCount,PxU8* wheel,int bytes,
                           const PxU8* hash,int hashBytes,const float* extents,int axes) {
    if(!b || b->n!=1 || id<1 || size_t(id)>b->worlds[0].models.size()) return -1;
    auto& world=b->worlds[0];
    auto& model=world.models[id-1];
    if(!world.fleet.empty() || model.queryReady || model.bikeWheel || model.stream.empty() ||
       model.hullCount()!=hullCount || id<world.bikeRegistrationStart) return -2;
    if(!extents || axes!=3 || !wheel || bytes<64 || bytes>8*1024*1024 ||
       std::memcmp(wheel,"NXS\x01" "MESH",8) || !hash || hashBytes!=32 ||
       std::all_of(hash,hash+32,[](PxU8 v){return !v;})) return -3;
    const PxVec3 box(extents[0],extents[1],extents[2]);
    if(!box.isFinite() || box.minElement()<=0.f) return -4;
    try {
        bool shared=false;
        auto mesh=roadGeometry(*sdk().px,wheel,bytes,hash,shared);
        if(!mesh->mesh || !mesh->mesh->getNbTriangles() || mesh->materials!=1) return -5;
        for(int k=0;k<4;++k) {
            const auto& d=model.data.wheels[k];
            const auto& f=model.wheelQuery[k];
            const PxMeshScale scale(PxVec3(d.wheel[0]/box.x,d.wheel[1]/box.y,d.wheel[0]/box.z));
            if(d.wheel[1]<=0.f || !PxTriangleMeshGeometry(mesh->mesh,scale).isValid() ||
               f.word1 || f.word2 || f.word3!=((6u<<21)|3u)) return -6;
        }
        if(!world.bikeWheelMaterial)
            world.bikeWheelMaterial=check(sdk().px->createMaterial(0.f,0.f,0.f));
        model.bikeExtents=box;
        model.bikeWheel=std::move(mesh);
    } catch(...) {return -5;}
    return 0;
}

namespace {
PxConvexMesh* modelHull(ModelAsset& asset,int index) {
    if(index>=2) return asset.additional.at(size_t(index-2)).geometry->convex;
    if(!asset.hulls[index]) {
        auto& bytes=index?asset.secondStream:asset.stream;
        if(bytes.empty()) throw std::runtime_error("Missing cooked hull");
        bool shared=false;
        asset.hulls[index]=roadGeometry(*sdk().px,bytes.data(),int(bytes.size()),
                                       asset.queryReady?asset.keys[index]:nullptr,shared,true);
    }
    return asset.hulls[index]->convex;
}
// Import the measured principal inertia for verified stock Drive4W CDOs
// only. Never read a per-episode pose, motion or reference command here.
API int px_fleet_recorded_inertia(Batch* b,int id,const float* row,int count) {
    if(!b || b->n!=1 || !row || count!=6 || id<1)return -1;
    auto& w=b->worlds[0];
    if(size_t(id)>w.models.size() || w.models[id-1].stream.empty() ||
       !w.fleet.empty() || w.spawnWheel || w.bikeRegistrationStart)return -2;
    for(int i=0;i<6;++i)if(!std::isfinite(row[i]) || row[i]<=0.f)return -3;
    for(int i=0;i<3;++i)if(float(1.0/double(row[i]))!=row[i+3])return -4;
    auto& m=w.models[id-1];
    m.recordedInertia=PxVec3(row[0],row[1],row[2]);
    m.recordedInvInertia=PxVec3(row[3],row[4],row[5]);
    return 0;
}

void applyModel(World& v,PxShape& chassis,ModelAsset& asset,
                PxVehicleWheelsSimData& data,PxVehicleDriveSimData4W& drive) {
    const auto& m=asset.data;
    auto vec=[](const float* p){ return PxVec3(p[0],p[1],p[2]); };
    chassis.setContactOffset(m.contact);
    v.body->setSolverIterationCounts(PxU32(m.iterations[0]),PxU32(m.iterations[1]));
    v.body->setLinearDamping(m.damping[0]);
    v.body->setAngularDamping(m.damping[1]);
    v.body->setMaxAngularVelocity(m.maxAngular);
    v.movementInertiaScale=asset.movementInertiaScale;
    v.recordedInertia=asset.recordedInertia;
    v.recordedInvInertia=asset.recordedInvInertia;
    if(asset.secondStream.empty()) {
#ifdef MINI_SPAWN_AUDIT
        const PxShape* shapes[]={&chassis};
        v.chassisMass=carla426::auditBodyMass(shapes,1,vec(m.nudge));
#else
        v.chassisMass=carla426::bodyMass(&chassis,vec(m.nudge));
#endif
    } else {
        PxMaterial* material=nullptr;
        if(chassis.getNbMaterials()!=1 || chassis.getMaterials(&material,1)!=1 ||
           asset.secondContact<=chassis.getRestOffset())
            throw std::runtime_error("Unsupported compound chassis");
        const auto count=asset.hullCount();
        const PxShape* shapes[250];
        shapes[0]=&chassis;
        for(int i=1;i<count;++i) {
            const float contact=i==1?asset.secondContact:asset.additional[i-2].contact;
            if(contact<=chassis.getRestOffset()) throw std::runtime_error("Invalid hull offset");
            auto* hull=modelHull(asset,i);
            const auto previous=v.body->getNbShapes();
            auto* extra=PxRigidActorExt::createExclusiveShape(*v.body,PxConvexMeshGeometry(hull),
                                                             *material,chassis.getFlags());
            if(!extra || v.body->getNbShapes()!=previous+1)
                throw std::runtime_error("Cannot attach compound chassis hull");
            extra->setLocalPose(PxTransform(PxIdentity));
            extra->setContactOffset(contact);
            extra->setRestOffset(chassis.getRestOffset());
            extra->setSimulationFilterData(chassis.getSimulationFilterData());
            extra->setQueryFilterData(chassis.getQueryFilterData());
            extra->userData=chassis.userData;
            shapes[i]=extra;
        }
        // One non-welded FBodyInstance. Apply density, exponent and COMNudge
        // once after SDK mass combination. Wheels are not mass contributors.
#ifdef MINI_SPAWN_AUDIT
        v.chassisMass=carla426::auditBodyMass(shapes,PxU32(count),vec(m.nudge));
#else
        v.chassisMass=carla426::bodyMass(shapes,PxU32(count),vec(m.nudge));
#endif
    }
    v.vehicleMass=m.mass;
    v.drag=m.drag;
    v.dragWidth=m.width;
    v.dragHeight=m.height;
    v.cmSteer.clear();
    for(auto& p:m.steering)
        v.cmSteer.addPair(carla426::KmHToCmS(p[0]),carla426::FMath::Clamp(p[1],0.f,1.f));
    PxVehicleEngineData engine;
    engine.mMOI=m.engine[0];
    engine.mPeakTorque=m.engine[1];
    engine.mMaxOmega=m.engine[2];
    engine.mDampingRateFullThrottle=m.engine[3];
    engine.mDampingRateZeroThrottleClutchEngaged=m.engine[4];
    engine.mDampingRateZeroThrottleClutchDisengaged=m.engine[5];
    engine.mTorqueCurve.clear();
    for(int i=0;i<m.curveCount;++i) engine.mTorqueCurve.addPair(m.curve[i][0],m.curve[i][1]);
    drive.setEngineData(engine);
    PxVehicleGearsData gears;
    PxVehicleAutoBoxData box;
    gears.mFinalRatio=m.finalRatio;
    gears.mSwitchTime=m.switchTime;
    gears.mNbRatios=PxU32(m.nGears);
    for(PxU32 i=0;i<gears.mNbRatios;++i) {
        gears.mRatios[i]=m.gears[i];
        box.mUpRatios[i]=m.up[i];
        box.mDownRatios[i]=m.down[i]; // includes getLatency() at eREVERSE
    }
    drive.setGearsData(gears);
    drive.setAutoBoxData(box);
    PxVehicleClutchData clutch;
    clutch.mStrength=m.clutch;
    clutch.mAccuracyMode=PxVehicleClutchAccuracyMode::Enum(int(m.mode[0]));
    clutch.mEstimateIterations=PxU32(m.mode[1]);
    drive.setClutchData(clutch);
    PxVehicleDifferential4WData diff;
    diff.mFrontRearSplit=m.diff[0];
    diff.mFrontLeftRightSplit=m.diff[1];
    diff.mRearLeftRightSplit=m.diff[2];
    diff.mCentreBias=m.diff[3];
    diff.mFrontBias=m.diff[4];
    diff.mRearBias=m.diff[5];
    diff.mType=PxVehicleDifferential4WData::Enum(int(m.diffType));
    drive.setDiffData(diff);
    PxVehicleAckermannGeometryData ack;
    ack.mAccuracy=m.ack[0];
    ack.mFrontWidth=m.ack[1];
    ack.mRearWidth=m.ack[2];
    ack.mAxleSeparation=m.ack[3];
    drive.setAckermannGeometryData(ack);
    PxVehicleTireLoadFilterData load;
    load.mMinNormalisedLoad=m.load[0];
    load.mMinFilteredNormalisedLoad=m.load[1];
    load.mMaxNormalisedLoad=m.load[2];
    load.mMaxFilteredNormalisedLoad=m.load[3];
    data.setSubStepCount(m.substep[0],PxU32(m.substep[1]),PxU32(m.substep[2]));
    data.setMinLongSlipDenominator(m.minSlip);
    for(PxU32 i=0;i<4;++i) {
        const auto& p=m.wheels[i];
        PxVehicleWheelData w;
        w.mRadius=p.wheel[0]; w.mWidth=p.wheel[1]; w.mMass=p.wheel[2]; w.mMOI=p.wheel[3];
        w.mDampingRate=p.wheel[4]; w.mMaxBrakeTorque=p.wheel[5]; w.mMaxHandBrakeTorque=p.wheel[6];
        w.mMaxSteer=p.wheel[7]; w.mToeAngle=p.wheel[8];
        data.setWheelData(i,w);
        PxVehicleTireData t;
        t.mType=i; // Four local columns with the audited, identical surface pair values.
        t.mLatStiffX=p.tire[0]; t.mLatStiffY=p.tire[1];
        t.mLongitudinalStiffnessPerUnitGravity=p.tire[2]; t.mCamberStiffnessPerUnitGravity=p.tire[3];
        for(int k=0;k<6;++k) t.mFrictionVsSlipGraph[k/2][k%2]=p.tire[4+k];
        data.setTireData(i,t);
    }
    for(PxU32 i=0;i<4;++i) {
        const auto& p=m.wheels[i];
        PxVehicleSuspensionData s;
        s.mSpringStrength=p.suspension[0]; s.mSpringDamperRate=p.suspension[1];
        s.mMaxCompression=p.suspension[2]; s.mMaxDroop=p.suspension[3]; s.mSprungMass=p.suspension[4];
        s.mCamberAtRest=p.suspension[5]; s.mCamberAtMaxCompression=p.suspension[6];
        s.mCamberAtMaxDroop=p.suspension[7];
        data.setSuspensionData(i,s);
        data.setSuspTravelDirection(i,vec(p.travel));
        data.setWheelCentreOffset(i,vec(p.centre));
        data.setSuspForceAppPointOffset(i,vec(p.suspForce));
        data.setTireForceAppPointOffset(i,vec(p.tireForce));
    }
    data.setTireLoadFilterData(load);
}

// PxVehicleWheels::setup will assign all mapped wheel rest poses at once.
void attachBikeWheels(World& v,const ModelAsset& asset,PxMaterial& material,
                      const PxVehicleWheelsSimData& data) {
    const auto& box=asset.bikeExtents;
    const auto flags=PxShapeFlag::eSCENE_QUERY_SHAPE | PxShapeFlag::eVISUALIZATION;
    for(PxU32 i=0;i<4;++i) {
        const auto& d=data.getWheelData(i);
        const PxMeshScale scale(PxVec3(d.mRadius/box.x,d.mWidth/box.y,d.mRadius/box.z));
        const PxTriangleMeshGeometry geom(asset.bikeWheel->mesh,scale);
        const auto index=v.body->getNbShapes();
        auto* shape=PxRigidActorExt::createExclusiveShape(*v.body,geom,material,flags);
        PxShape* actual=nullptr;
        if(!shape || v.body->getShapes(&actual,1,index)!=1 || actual!=shape)
            throw std::runtime_error("Cannot attach bicycle query wheel");
        shape->setQueryFilterData(data.getSceneQueryFilterData(i));
        shape->userData=&v.fleetTag;
    }
}
}

// Read back SDK state independently of the register buffer for asset audits.
// One row per wheel: SDK index, mesh scale xyz, current local xyz (cm), flags.
API int px_fleet_bike_wheels(Batch* b,int slot,float* out,int count) {
    if(!b || b->n!=1 || !out || count!=32 || slot<0 || size_t(slot)>=b->worlds[0].fleet.size())
        return -1;
    auto& w=b->worlds[0];
    const auto& v=w.fleet[slot];
    if(!v || !v->body || !v->car) return -2;
    if(v->modelId<1 || size_t(v->modelId)>w.models.size() || !w.models[v->modelId-1].bikeWheel) return 0;
    const auto& model=w.models[v->modelId-1];
    const auto& data=v->car->mWheelsSimData;
    for(PxU32 i=0;i<4;++i) {
        const auto index=data.getWheelShapeMapping(i);
        PxShape* shape=nullptr;
        PxTriangleMeshGeometry geom;
        if(index!=model.hullCount()+int(i) ||
           v->body->getShapes(&shape,1,PxU32(index))!=1 || !shape->getTriangleMeshGeometry(geom) ||
           geom.triangleMesh!=model.bikeWheel->mesh || !shape->getFlags().isSet(PxShapeFlag::eSCENE_QUERY_SHAPE) ||
           shape->getFlags().isSet(PxShapeFlag::eSIMULATION_SHAPE)) return -3;
        const auto f=shape->getQueryFilterData();
        const auto& expected=data.getSceneQueryFilterData(i);
        if(f.word0!=expected.word0 || f.word1!=expected.word1 ||
           f.word2!=expected.word2 || f.word3!=expected.word3) return -4;
        const auto local=shape->getLocalPose().p;
        auto* row=out+8*i;
        row[0]=float(index);
        for(int j=0;j<3;++j) {row[1+j]=geom.scale.scale[j]; row[4+j]=local[j];}
        row[7]=float(PxU8(shape->getFlags()));
    }
    return 4;
}

API int px_fleet_hull_count(Batch* b,int slot) {
    if(!b || b->n!=1 || slot<0 || size_t(slot)>=b->worlds[0].fleet.size()) return -1;
    const auto& v=b->worlds[0].fleet[slot];
    if(!v || !v->body) return -2;
    int hulls=0;
    const auto count=v->body->getNbShapes();
    for(PxU32 j=0;j<count;++j) {
        PxShape* shape=nullptr;
        if(v->body->getShapes(&shape,1,j)!=1) return -3;
        if(shape->getGeometryType()==PxGeometryType::eCONVEXMESH &&
           shape->getSimulationFilterData().word1 &&
           shape->getFlags().isSet(PxShapeFlag::eSIMULATION_SHAPE)) ++hulls;
    }
    return hulls;
}

API int px_fleet_profile(Batch* b,int slot,float* out,int count) {
    if(!b || b->n!=1 || !out || count!=23 || slot<0 || size_t(slot)>=b->worlds[0].fleet.size()) return -1;
    auto& v=b->worlds[0].fleet[slot];
    if(!v) return -2;
    auto com=v->body->getCMassLocalPose().p;
    auto inv=v->body->getMassSpaceInvInertiaTensor();
    for(int i=0;i<3;++i) {out[i]=com[i];out[i+3]=inv[i];}
    out[6]=v->body->getInvMass();
    if(!v->car && !v->paused) return -3;
    auto& d=v->paused?*v->paused->wheels:v->car->mWheelsSimData;
    auto& drive=v->paused?v->paused->drive:v->car->mDriveSimData;
    for(int i=0;i<4;++i) {
        out[7+i]=d.getWheelData(i).mRadius;
        out[11+i]=d.getSuspensionData(i).mSpringStrength;
        out[15+i]=d.getSuspensionData(i).mSprungMass;
    }
    out[19]=drive.getEngineData().mPeakTorque;
    out[20]=drive.getAutoBoxData().getLatency();
    out[21]=float(v->modelId);
    out[22]=float(v->hybridOff);
    return 0;
}
