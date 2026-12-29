// Optional MKZ route package. Keep the PhysX scene, queries and Vehicle SDK
// entirely in the UE world (centimetres, Z up). Only the public boundary is SI.
API int px_ue_mesh_abi() { return 2; } // native-only corridors and per-face material slots
#ifdef MINI_SPAWN_AUDIT
// The separate single-thread audit DLL never accepts a reference transform.
// Select two real conversion stages independently for isolated comparisons.
static thread_local int auditPoseStages=0;
API int px_ue_audit_pose(int stages) {
    if(stages<0 || stages>4) return -1;
    auditPoseStages=stages;
    return 0;
}
// Identity, step count, eight XYZW quaternions, uncorrected inverse tensor,
// pre-diagonalization tensor (column-major), chassis mass, ten substeps.
API int px_ue_audit_birth(Batch* b,int slot,float* out,int n) {
    if(!b || b->n!=1 || slot< -1 || !out || n!=127) return -1;
    auto& parent=b->worlds[0];
    if(slot>=int(parent.fleet.size())) return -2;
    auto* v=slot<0?&parent:parent.fleet[slot].get();
    if(!v || !v->spawned) return -3;
    const auto& r=v->birthAudit;
    *out++=float(v->actorId);*out++=float(r.steps);
    for(const auto& q:r.poses) {*out++=q.x;*out++=q.y;*out++=q.z;*out++=q.w;}
    for(int i=0;i<3;++i) *out++=r.inverse[i];
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) *out++=v->chassisMass.inertiaTensor[i][j];
    *out++=v->chassisMass.mass;
    for(const auto& row:r.drag) for(float f:row) *out++=f;
    return 0;
}
#endif
API int px_enable_ue_cm() {
    if(sdkStarted && !useCentimetres) return -1;
    useCentimetres=true;
    return 0;
}
namespace {
// Private to the verified 0.9.15 Win64 DLL. Match the MSVC layout of
// NpRigidDynamic::mBody (96) + the core and buffered transform offsets.
// Validate both slots with two SDK-created poses before using this layout.
struct DetachedPose {
    static constexpr size_t world=96+32+16, buffered=96+224;
    static PxTransform& field(PxRigidDynamic& actor,size_t offset) {
        return *reinterpret_cast<PxTransform*>(reinterpret_cast<unsigned char*>(&actor)+offset);
    }
    static bool supported(PxPhysics& px) {
        auto* reg=check(PxSerialization::createSerializationRegistry(px));
        const auto* serial=reg->getSerializer(PxConcreteType::eRIGID_DYNAMIC);
        const bool ok=serial && serial->getClassSize()==384 && sizeof(PxTransform)==28;
        reg->release();
        if(!ok) return false;
        auto* a=check(px.createRigidDynamic(PxTransform(PxIdentity)));
        bool valid=true;
        for(float s:{1.f,-1.f}) {
            // These sane, intentionally non-unit inputs distinguish the
            // original SDK constructor from an unnormalized pose copy.
            const PxTransform raw(PxVec3(s,3*s,5*s),PxQuat(.500001f*s,.5f,-.5f,.5f));
            auto* fresh=check(px.createRigidDynamic(raw));
            a->setGlobalPose(raw,false);
            const auto pose=fresh->getGlobalPose();
            for(auto index:{world,buffered})
                valid=valid && !std::memcmp(&field(*a,index),&pose,sizeof(pose));
            fresh->release();
            // Separately test the detached path. Verifying only the public
            // setter would not detect an extra normalization in install().
            valid=valid && std::memcmp(&pose,&raw,sizeof(raw))!=0;
            install(*a,raw);
            const auto copy=a->getGlobalPose();
            valid=valid && !std::memcmp(&copy,&raw,sizeof(copy));
            for(auto index:{world,buffered})
                valid=valid && !std::memcmp(&field(*a,index),&raw,sizeof(raw));
        }
        a->release();
        return valid;
    }
    static void install(PxRigidDynamic& actor,const PxTransform& pose) {
        if(actor.getScene() || !pose.isValid()) throw std::runtime_error("Invalid detached body pose");
        // Reinitialize the two detached body slots through the original
        // non-buffered Scb::Body path. Calling the public pose setter here
        // renormalizes the unit transform and changes the mass frames. This
        // is only valid before insertion and with an identity mass pose.
        if(!(actor.getCMassLocalPose()==PxTransform(PxIdentity)))
            throw std::runtime_error("Detached spawn requires an identity mass frame");
        carla426::initializeDetachedPose(field(actor,buffered),field(actor,world),pose);
    }
};
PxQuat ueYaw(float degrees) {
    float s,c;
    rotation426::SinCos(&s,&c,degrees*(PxPi/360.f));
    return PxQuat(0,0,s,c);
}
void World::spawnNative(const float* pose) {
    const auto yaw=explicitSpawnYaw?spawnYaw:float(double(pose[3])*(180.0/3.14159265358979323846));
    // PostSpawnInitialize sets the native root before registration.
    // A reused slot starts with the CDO's identity conversion cache.
    rootComponent={};
    const auto initial=rotation426::quaternion(spawnPitch,yaw,spawnRoll);
    explicitSpawnYaw=false;
    spawnPitch=spawnRoll=0.f;
    spawned=true;
    PxVec3 initialOrigin=worldOrigin;
#ifdef MINI_FLEET
    wheelFrame={};
    if(!fleetMember) initialOrigin=spawnOrigin;
#endif
    const PxVec3 location=PxVec3(pose[0]*100.f,pose[1]*100.f,(pose[2]+spawnHeight)*100.f)-initialOrigin;
    rootComponent.set(location,initial);
    rootRotation=rootComponent.rotation();
    // BodyInstance begins with a fresh actor at InitialTM. Remove the last
    // local mass pose before setting the new world pose on a recycled actor.
    if(body->getScene()) scene->removeActor(*body);
    body->setCMassLocalPose(PxTransform(PxIdentity));
#ifdef MINI_SPAWN_AUDIT
    // Isolate the new, catalog-backed actors from the legacy MKZ fixture.
    const int stages=auditPoseStages==4?(modelId>0?3:0):auditPoseStages;
    const PxTransform auditPose(location,(stages&1)?rootRotation:initial);
    if(stages&2) body->setGlobalPose(auditPose,false);
    else DetachedPose::install(*body,auditPose);
    birthAudit.steps=0;
    birthAudit.poses[0]=initial;
    birthAudit.poses[1]=rootRotation;
    birthAudit.poses[2]=body->getGlobalPose().q;
#else
#ifdef MINI_FLEET
    if(modelId>0) {
        // An independently instantiated vehicle from a blueprint uses
        // GetBoneTransform at registration. With a unit root this is the
        // component quaternion. NpPhysics::createRigidDynamic normalizes
        // the actor pose. The public setter has the same result after
        // mass setup on the detached identity-COM clone (spawn-order probe).
        body->setGlobalPose(PxTransform(location,rootRotation),false);
    } else
#endif
    {
        // The original standalone MKZ package and its direct clones use
        // the detached reset verified against the measured spawn COM.
        DetachedPose::install(*body,PxTransform(location,initial));
    }
#endif
    body->setRigidBodyFlag(PxRigidBodyFlag::eUSE_KINEMATIC_TARGET_FOR_SCENE_QUERIES,true);
    PxQuat massAxes;
    body->setMassSpaceInertiaTensor(PxMassProperties::getMassSpaceInertia(chassisMass.inertiaTensor,massAxes));
    body->setMass(chassisMass.mass);
    body->setCMassLocalPose(PxTransform(chassisMass.centerOfMass,massAxes));
    // USkeletalMeshComponent::SetRootBodyIndex caches this transform before
    // the vehicle component replaces the principal mass frame.
    const auto initialBody=body->getGlobalPose();
    const auto inverseBody=initialBody.q.getConjugate();
#ifdef MINI_SPAWN_AUDIT
    birthAudit.poses[3]=massAxes;
    birthAudit.poses[4]=body->getCMassLocalPose().q;
    birthAudit.poses[5]=initialBody.q;
#endif
    toRoot=rotation426::product(inverseBody,rootRotation);
#ifdef MINI_FLEET
    // Unit-scale GetRelativeTransform (TransformVectorized.cpp:198-238).
    // Capture before rebasing. Both inputs still use the same spawn origin.
    toRootTranslation=rotation426::rotatePosition(inverseBody,location-initialBody.p);
#endif
    frameForward=rotation426::forward(rootRotation);
#ifdef MINI_FLEET
    setupMovementMass();
#ifdef MINI_SPAWN_AUDIT
    birthAudit.poses[6]=toRoot;
    birthAudit.poses[7]=body->getGlobalPose().q;
#endif
    // LargeMapManager::OnActorSpawned is called AFTER vehicle construction.
    // The static scene already uses the final origin. Shift only this new
    // dynamic body to the same frame before insertion, including its COM.
    if(initialOrigin!=worldOrigin) {
        rootComponent.location-=worldOrigin-initialOrigin;
        carla426::shiftSpawnedBody(DetachedPose::field(*body,DetachedPose::buffered),
                                   DetachedPose::field(*body,DetachedPose::world),worldOrigin-initialOrigin);
    }
#else
    carla426::vehicleMass(body,vehicleMass);
#endif
#ifdef MINI_FLEET
    if(awaitingScene) return;
#endif
    scene->addActor(*body);
}

void setupNative(World& w,const MeasuredVehicle& cm,const float* extra) {
    auto& c=*w.contacts;
    // Remaining auxiliary geometry (boxes, poles, sidewalk and query-only
    // vegetation) is already built from the portable YZX mesh arrays.
    const PxQuat toXYZ(.5f,.5f,.5f,.5f);
    for(auto& obj:c.objects) {
        auto t=obj.actor->getGlobalPose();
        t.p=PxVec3(t.p.z,t.p.x,t.p.y)*100.f;
        t.q=toXYZ*t.q;
        obj.actor->setGlobalPose(t);
        PxShape* s=nullptr;
        if(obj.actor->getShapes(&s,1)!=1) throw std::runtime_error("Missing static shape");
        auto g=s->getGeometry();
        switch(g.getType()) {
            case PxGeometryType::eBOX:
                g.box().halfExtents*=100.f; s->setGeometry(g.any()); break;
            case PxGeometryType::eTRIANGLEMESH: {
                auto& m=g.triangleMesh();
                m.triangleMesh->acquireReference();
                m.scale.scale*=100.f; s->setGeometry(g.any()); m.triangleMesh->release();
                break;
            }
            case PxGeometryType::eCONVEXMESH: {
                auto& m=g.convexMesh();
                m.convexMesh->acquireReference();
                m.scale.scale*=100.f; s->setGeometry(g.any()); m.convexMesh->release();
                break;
            }
            default: throw std::runtime_error("Unsupported measured shape");
        }
        s->setContactOffset(s->getContactOffset()*100.f);
    }
    auto hull=c.nativeBody->getGeometry().convexMesh();
    hull.convexMesh->acquireReference();
    hull.scale=PxMeshScale(1.f);
    c.nativeBody->setGeometry(hull);
    hull.convexMesh->release();
    c.nativeBody->setLocalPose(PxTransform(PxIdentity));
#ifdef MINI_FLEET
    c.nativeBody->setMaterials(&w.defaultPhysical,1);
#endif
    w.chassisMass=carla426::bodyMass(c.nativeBody,PxVec3(extra[0],extra[1],extra[2]));
    w.vehicleMass=w.body->getMass();
    w.scene->setGravity(PxVec3(0,0,-980.f));
    auto& drive=w.car->mDriveSimData;
    auto engine=drive.getEngineData();
    engine.mMOI=extra[3]; engine.mPeakTorque=extra[4]; engine.mMaxOmega=extra[5];
    engine.mDampingRateFullThrottle=extra[6];
    engine.mDampingRateZeroThrottleClutchEngaged=extra[7];
    engine.mDampingRateZeroThrottleClutchDisengaged=extra[8];
    drive.setEngineData(engine);
    auto clutch=drive.getClutchData();
    clutch.mStrength*=10000.f;
    drive.setClutchData(clutch);
    auto& data=w.car->mWheelsSimData;
    for(int j=0;j<4;++j) {
        auto wheel=data.getWheelData(j);
        wheel.mMaxSteer=extra[9+j];
        wheel.mDampingRate*=10000.f;
        wheel.mMaxBrakeTorque*=10000.f;
        data.setWheelData(j,wheel);
        data.setSuspTravelDirection(j,PxVec3(0,0,-1));
    }
    calibrate(w,cm,4095);
    c.nativeCM=true;
}
}

API int px_ue_scene(Batch* b,const float* values,int n,const float* extra,int count,int tiles) {
    if(!b || !useCentimetres || !values || !extra || n!=111 || count!=13 || tiles<1 || tiles>4096) return -1;
    for(int i=0;i<n;++i) if(!std::isfinite(values[i])) return -1;
    for(int i=0;i<count;++i) if(!std::isfinite(extra[i])) return -1;
    MeasuredVehicle cm;
    std::memcpy(&cm,values,sizeof(cm));
    if(!validCalibration(cm)) return -1;
    try {
        if(!DetachedPose::supported(*sdk().px)) return -4;
        for(int i=0;i<b->n;++i) {
            auto& w=b->worlds[i];
            if(!w.contacts || !w.contacts->groundDisabled || !w.contacts->nativeBody ||
               w.contacts->calibrated || w.contacts->tags.empty() || w.contacts->maskGround) return -2;
            w.contacts->roadTags.reserve(tiles);
            setupNative(w,cm,extra);
        }
        return 0;
    } catch(...) {return -3;}
}

// Face indices stay in the same contiguous order as the archived corridor.
namespace {
// Geometry is immutable in the SDK. Each simulation still creates its own
// actor, exclusive shape, materials, query state, pose and contact tags.
std::shared_ptr<RoadGeometry> roadGeometry(PxPhysics& px,PxU8* stream,int bytes,
                                           const PxU8* key,bool& shared,bool convex=false) {
    static std::mutex mutex;
    static std::unordered_map<std::string,std::weak_ptr<RoadGeometry>> map;
    const std::string id=key?std::string(reinterpret_cast<const char*>(key),32):std::string();
    std::lock_guard<std::mutex> guard(mutex);
    if(key) {
        auto it=map.find(id);
        if(it!=map.end()) if(auto r=it->second.lock()) {
            if(r->bytes!=bytes || bool(r->convex)!=convex)
                throw std::runtime_error("Inconsistent mesh identity");
            shared=true;
            return r;
        }
    }
    auto r=std::make_shared<RoadGeometry>();
    PxDefaultMemoryInputData data(stream,bytes);
    if(convex) r->convex=check(px.createConvexMesh(data));
    else r->mesh=check(px.createTriangleMesh(data));
    if(data.tell()!=PxU32(bytes)) throw std::runtime_error("Trailing road mesh data");
    r->bytes=bytes;
    // A face stores a material slot. Even when materials coincide the shape
    // must provide a slot for every index read by the suspension raycast.
    for(PxU32 face=0;r->mesh && face<r->mesh->getNbTriangles();++face) {
        auto index=r->mesh->getTriangleMaterialIndex(face);
        if(index!=0xffff && index>=r->materials) r->materials=PxU16(index+1);
    }
    if(key) {
        if(map.size()>=4096) for(auto it=map.begin();it!=map.end();) {
            if(it->second.expired()) it=map.erase(it);
            else ++it;
        }
        map[id]=r;
    }
    return r;
}
}

API int px_ue_tile_profile(Batch* b,PxU8* stream,int bytes,const float* transform,int first,int count,
                          const PxU8* verifiedHash,int defaultMaterial,const PxU32* responses) {
    if(!b || !useCentimetres || !stream || !transform || bytes<64 || first<0 || count<1) return -1;
    if(defaultMaterial<0 || defaultMaterial>1) return -1;
    if(responses && (responses[0]&responses[1]))return -6;
    try {
        auto& px=*sdk().px;
        bool shared=false;
        auto geom=roadGeometry(px,stream,bytes,verifiedHash,shared);
        if(geom->mesh->getNbTriangles()!=PxU32(count)) return -2;
        const auto materialCount=geom->materials;
        const PxTransform pose(PxVec3(transform[0],transform[1],transform[2]),ueYaw(transform[3]));
        for(int i=0;i<b->n;++i) {
            auto& w=b->worlds[i];
            auto& c=*w.contacts;
            if(!c.nativeCM || c.nativeRoadFaces!=PxU32(first) || c.roadTags.size()==c.roadTags.capacity()) return -3;
            auto* a=check(px.createRigidStatic(pose));
            c.objects.push_back({a,pose.p.z});
            auto* material=w.material;
#ifdef MINI_FLEET
            if(defaultMaterial) material=w.defaultPhysical;
#endif
            std::vector<PxMaterial*> materials(materialCount,material);
            auto* shape=check(PxRigidActorExt::createExclusiveShape(
                *a,PxTriangleMeshGeometry(geom->mesh),materials.data(),materialCount));
            if(shape->getNbMaterials()!=materialCount) return -5;
            shape->setContactOffset(1.f);
            auto query=c.roadQuery, simulation=c.roadSimulation;
            if(responses){
                // UE FPhysicsFilterBuilder stores the component ID in sim.word2.
                query.word1=simulation.word1=responses[0];
                query.word2=responses[1];
            }
            shape->setQueryFilterData(query);
            shape->setSimulationFilterData(simulation);
            c.roadTags.emplace_back(TERRAIN_MESH,0,first+1,0);
            shape->userData=&c.roadTags.back();
            c.nativeRoadFaces+=count;
            c.roads.push_back(geom);
            c.sharedRoads+=shared || i!=0;
            w.scene->addActor(*a);
        }
        return 0;
    } catch(...) {return -4;}
}

API int px_ue_tile_shared(Batch* b,PxU8* stream,int bytes,const float* transform,int first,int count,
                          const PxU8* verifiedHash,int defaultMaterial) {
    return px_ue_tile_profile(b,stream,bytes,transform,first,count,verifiedHash,defaultMaterial,nullptr);
}

API int px_ue_tile_filters(Batch* b,int index,int first,PxU32* words) {
    if(!b || index<0 || index>=b->n || first<0 || !words)return -1;
    auto& w=b->worlds[index];
    if(!w.contacts || !w.contacts->nativeCM)return -2;
    for(const auto& obj:w.contacts->objects){
        PxShape* shape=nullptr;
        if(obj.actor->getShapes(&shape,1)!=1 || !shape->userData)continue;
        const auto tag=shapeTag(shape);
        if(tag.word0!=TERRAIN_MESH || tag.word2!=PxU32(first)+1)continue;
        for(auto f:{shape->getQueryFilterData(),shape->getSimulationFilterData()}){
            *words++=f.word0;*words++=f.word1;*words++=f.word2;*words++=f.word3;
        }
        return 0;
    }
    return -3;
}

API int px_ue_tile(Batch* b,PxU8* stream,int bytes,const float* transform,int first,int count) {
    return px_ue_tile_shared(b,stream,bytes,transform,first,count,nullptr,0);
}

API int px_ue_shared_count(Batch* b) {
    if(!b || b->n!=1 || !b->worlds[0].contacts) return -1;
    return int(b->worlds[0].contacts->sharedRoads);
}
