// Included inside reference.cpp's anonymous namespace. No UE types cross this ABI.
// The measured scene stores diagnostic tags separately so that the original
// UE filter words reach PhysX unmodified.
enum ShapeKind : PxU32 { ROAD=1, CURB=2, SOLID=3, CHASSIS=4, TIRE=5, TERRAIN_MESH=6, HULL=7,
                          TRAFFIC_CAR=8, TRAFFIC_WALKER=9, TRAFFIC_BICYCLE=10 };

#ifdef CARLA_LITE_STOCK_DESC
#include "traffic.hpp"
#endif

PxFilterData shapeTag(const PxShape* shape) {
    if(shape->userData) return *static_cast<const PxFilterData*>(shape->userData);
    return shape->getSimulationFilterData();
}
#ifdef MINI_COLLISION
#include "collision.inl"
#endif

PxQueryHitType::Enum groundFilter(PxFilterData ray,PxFilterData surface,const void* block,PxU32 bytes,PxHitFlags& flags) {
#ifdef CARLA_LITE_STOCK_DESC
    if(ray.word3) return carla426::WheelRaycastPreFilter(ray,surface,block,bytes,flags);
#endif
    return ray.word0 && surface.word0==ROAD ? PxQueryHitType::eNONE : PxQueryHitType::eBLOCK;
}

PxQueryHitType::Enum sweepBlock(PxFilterData,PxFilterData,const void*,PxU32,const PxQueryHit&) {
    return PxQueryHitType::eBLOCK;
}

PxFilterFlags contactFilter(PxFilterObjectAttributes a, PxFilterData fa,
                            PxFilterObjectAttributes b, PxFilterData fb,
                            PxPairFlags& flags, const void* block, PxU32 bytes) {
#ifdef CARLA_LITE_STOCK_DESC
    // A movable BlockAll prop is on ECC_WorldStatic, but has no StaticShape
    // flag. Its simulation word3 can be zero. Distinguish it by the response
    // mask and component ID instead of feeding it through the diagnostic tags.
    auto ue=[](PxFilterData f){return f.word3>1 || (f.word1 && f.word2>=0x30000000u);};
    // The four attached convex wheels are SDK shapes with default flags
    // and zero simulation words. Only the owner-level UE shader knows how
    // to handle them. A zero mask can never mutually block another channel.
    auto empty=[](PxFilterData f){return !(f.word0|f.word1|f.word2|f.word3);};
    if((ue(fa) && ue(fb)) || (useCentimetres && (empty(fa) || empty(fb))))
        return carla426::PhysXSimFilterShader(a,fa,b,fb,flags,block,bytes);
#endif
    if(!fa.word0 && !fb.word0)
        return PxDefaultSimulationFilterShader(a,fa,b,fb,flags,block,bytes);
    const auto lo=std::min(fa.word0,fb.word0), hi=std::max(fa.word0,fb.word0);
    if(hi==TIRE && lo==ROAD) return PxFilterFlag::eSUPPRESS;
    flags=PxPairFlag::eCONTACT_DEFAULT | PxPairFlag::eNOTIFY_TOUCH_FOUND |
          PxPairFlag::eNOTIFY_TOUCH_PERSISTS | PxPairFlag::eNOTIFY_CONTACT_POINTS;
    if(fa.word0==TIRE || fb.word0==TIRE || fa.word3 || fb.word3) flags|=PxPairFlag::eMODIFY_CONTACTS;
    return PxFilterFlag::eDEFAULT;
}

#ifdef CARLA_LITE_STOCK_DESC
struct RoadGeometry {
    PxTriangleMesh* mesh=nullptr;
    PxConvexMesh* convex=nullptr;
    PxU16 materials=1;
    int bytes=0;
    ~RoadGeometry(){if(mesh) mesh->release();if(convex)convex->release();}
};
#endif
// Cooking input is shared only inside one SDK. Shapes retain their own
// material, filter, pose and scene. The mesh carries its original face remap.
struct CookedGeometry {
    struct Release {
        template<class T> void operator()(T* p) const { p->release(); }
    };
    using Convex=std::unique_ptr<PxConvexMesh,Release>;
    std::unique_ptr<PxTriangleMesh,Release> mesh;
    Convex vehicle;
    std::vector<Convex> hulls;
    PxVec3 anchor=PxVec3(0.f);
    std::vector<PxVec3> hullAnchors;
    int count() const {return int(hulls.size())+int(bool(vehicle))+int(bool(mesh));}
};

struct ContactScene final : PxSimulationEventCallback, PxContactModifyCallback {
    PxScene& scene;
    PxRigidDynamic& body;
    PxVehicleDrive4W& car;
    PxShape *ground=nullptr, *chassis=nullptr, *tires[4]={};
    struct Obstacle { PxRigidStatic* actor; float z; };
    std::vector<Obstacle> objects;
    // Released after ~ContactScene removes all exclusive shapes and actors.
    std::shared_ptr<const CookedGeometry> cooked, cookedQuery;
    bool nativeCM=false;
    PxVec3 worldOrigin=PxVec3(0.f);
    bool nativeTilesOnly=false;
    PxU32 nativeRoadFaces=0;
    std::vector<PxFilterData> roadTags;
#ifdef CARLA_LITE_STOCK_DESC
    std::vector<std::shared_ptr<RoadGeometry>> roads;
    unsigned sharedRoads=0;
    TrafficProxies traffic;
    std::vector<PxFilterData> tags;
    PxFilterData roadQuery, roadSimulation;
#ifdef MINI_FLEET
    std::deque<PxFilterData> envTags;
    unsigned sharedStatic=0;
    PxFilterData boxQuery,boxSimulation,complexQuery,complexSimulation;
#endif
    void applyFilters(const PxU32* words) {
        if(!ue || !groundDisabled || !nativeBody || (!terrain && !nativeTilesOnly) || tires[0] ||
           sweepWheels[0] || !tags.empty()) throw std::runtime_error("Expected measured mesh scene");
        auto data=[&](int row) {
            const auto* p=words+4*row;
            return PxFilterData(p[0],p[1],p[2],p[3]);
        };
        tags.reserve(objects.size()+1);
        auto apply=[&](PxShape* shape,int row) {
            const auto q=data(row),s=data(row+1);
            if(shape->userData || (row!=1 && (q.word0==data(0).word0 || s.word2==data(2).word2)))
                throw std::runtime_error("Invalid component identity");
            tags.push_back(shape->getSimulationFilterData());
            shape->userData=&tags.back();
            shape->setQueryFilterData(q);
            shape->setSimulationFilterData(s);
        };
        apply(nativeBody,1);
        roadQuery=data(3);
        roadSimulation=data(4);
#ifdef MINI_FLEET
        complexQuery=data(5); complexSimulation=data(6);
        boxQuery=data(7); boxSimulation=data(8);
#endif
        if(roadQuery.word0==data(0).word0 || roadSimulation.word2==data(2).word2)
            throw std::runtime_error("Invalid road filter identity");
        nativeBody->setFlag(PxShapeFlag::eSCENE_QUERY_SHAPE,true);
        for(auto& object:objects) {
            PxShape* shape=nullptr;
            if(object.actor->getShapes(&shape,1)!=1) throw std::runtime_error("Missing static shape");
            const auto tag=shape->getSimulationFilterData();
            if(tag.word0==TERRAIN_MESH) apply(shape,tag.word1?5:3);
            else if(tag.word0==CURB || tag.word0==SOLID || tag.word0==HULL) apply(shape,7);
            else throw std::runtime_error("Unsupported static filter");
        }
        for(int j=0;j<4;++j) car.mWheelsSimData.setSceneQueryFilterData(j,data(0));
    }
#endif
    bool ue=false;
    float oldGroundOffset=0,oldBodyOffset=0;
    PxShape* nativeBody=nullptr;
    PxTransform originalCM;
    PxVec3 originalInertia;
    struct WheelBackup {
        PxVehicleWheelData wheel;
        PxVehicleSuspensionData suspension;
        PxVec3 center,spring,tire;
    } saved[4];
    bool calibrated=false;
    PxVehicleDifferential4WData savedDiff;
    PxVehicleAckermannGeometryData savedAck;
    float savedThreshold=0;
    PxU32 savedLow=0,savedHigh=0;
    PxVehicleDrivableSurfaceToTireFrictionPairs* pairs=nullptr;
    PxVehicleTireLoadFilterData savedFilter;
    float savedMinSlip=0,savedFriction[4]={};
    PxU32 savedPositionIters=0,savedVelocityIters=0;
    float savedLinearDamping=0,savedAngularDamping=0,savedMaxAngular=0;
    void saveVehicle() {
        originalCM=body.getCMassLocalPose();
        originalInertia=body.getMassSpaceInertiaTensor();
        const auto& d=car.mWheelsSimData;
        for(int j=0;j<4;++j)
            saved[j]={d.getWheelData(j),d.getSuspensionData(j),d.getWheelCentreOffset(j),
                      d.getSuspForceAppPointOffset(j),d.getTireForceAppPointOffset(j)};
    }
    void configureShape(PxShape& s) {
        if(!ue) return;
        const auto type=s.getGeometryType();
        float offset=.01f;
        if(type!=PxGeometryType::eTRIANGLEMESH && type!=PxGeometryType::ePLANE) {
            const auto bounds=PxGeometryQuery::getWorldBounds(s.getGeometry().any(),PxTransform(PxIdentity),1.f);
            offset=PxClamp(.01f*bounds.getExtents().minElement(),1.e-6f,.01f);
        }
        s.setContactOffset(offset);
    }
    void attachHull(PxPhysics& px,PxMaterial& mat,PxConvexMesh& hull,const PxVec3& anchor,int id) {
        objects.reserve(objects.size()+1);
        auto* actor=check(px.createRigidStatic(PxTransform(anchor-PxVec3(0,offset,0))));
        objects.push_back({actor,anchor.y});
        auto* shape=check(PxRigidActorExt::createExclusiveShape(*actor,PxConvexMeshGeometry(&hull),mat));
        shape->setSimulationFilterData(PxFilterData(HULL,id,0,0));
        shape->setFlag(PxShapeFlag::eSCENE_QUERY_SHAPE,false);
        configureShape(*shape);
        scene.addActor(*actor);
    }
    void attachVehicle(PxMaterial& mat,PxConvexMesh& hull,const float* p) {
        auto& data=car.mWheelsSimData;
        saveVehicle();
        PxVec3 centers[4],center(0);
        for(int j=0;j<4;++j) {
            centers[j]=PxVec3(p[3*j+1],p[3*j+2],p[3*j]);
            center+=(centers[j]-saved[j].center)*.25f;
        }
        // Source is Vehicle_Base xyz in centimetres. Rotation maps x->z, y->x, z->y.
        const PxQuat basis(-.5f,-.5f,-.5f,.5f);
        const PxConvexMeshGeometry geom(&hull,PxMeshScale(.01f));
        nativeBody=check(PxRigidActorExt::createExclusiveShape(body,geom,mat));
        nativeBody->setLocalPose(PxTransform(PxVec3(0),basis));
        nativeBody->setFlag(PxShapeFlag::eSCENE_QUERY_SHAPE,false);
        nativeBody->setSimulationFilterData(PxFilterData(CHASSIS,0,0,0));
        configureShape(*nativeBody);
        chassis->setFlag(PxShapeFlag::eSIMULATION_SHAPE,false);
        if(p[18]>0) {
            PxReal volume; PxMat33 inertia; PxVec3 raw;
            hull.getMassInformation(volume,inertia,raw);
            if(!(volume>0) || !raw.isFinite()) throw std::runtime_error("Invalid cooked hull mass");
            center=basis.rotate(.01f*raw+PxVec3(p[12],p[13],p[14]));
            // getMassInformation uses the mesh origin, see PxMassProperties.h.
            // Shift to the unnudged centroid before cm^2 -> m^2 scaling. Keep
            // chassis axes for Vehicle SDK, excluding off-diagonal products.
            inertia.column0.x -= volume*(raw.y*raw.y + raw.z*raw.z);
            inertia.column1.y -= volume*(raw.z*raw.z + raw.x*raw.x);
            inertia.column2.z -= volume*(raw.x*raw.x + raw.y*raw.y);
            const auto diagonal=PxVec3(inertia.column1.y*p[16],inertia.column2.z*p[17],
                                       inertia.column0.x*p[15])*(body.getMass()/volume*.0001f);
            if(!diagonal.isFinite() || diagonal.minElement()<=0) throw std::runtime_error("Invalid cooked inertia");
            body.setMassSpaceInertiaTensor(diagonal);
        }
        body.setCMassLocalPose(PxTransform(center));
        float sprung[4]={};
        PxVehicleComputeSprungMasses(4,centers,center,body.getMass(),1,sprung);
        for(int j=0;j<4;++j) {
            if(!(sprung[j]>0)) throw std::runtime_error("Invalid wheel load");
            auto wheel=saved[j].wheel;
            auto susp=saved[j].suspension;
            wheel.mWidth=.23f;
            susp.mSprungMass=sprung[j];
            data.setWheelData(j,wheel);
            data.setSuspensionData(j,susp);
            const auto c=centers[j]-center;
            data.setWheelCentreOffset(j,c);
            data.setSuspForceAppPointOffset(j,PxVec3(c.x,saved[j].spring.y,c.z));
            data.setTireForceAppPointOffset(j,PxVec3(c.x,saved[j].tire.y,c.z));
            if(tires[j]) {
                auto g=tires[j]->getGeometry().convexMesh();
                g.scale.scale.x*=.23f/saved[j].wheel.mWidth;
                // NpShape::setGeometry releases the old mesh before retaining
                // the new one. Hold a reference while rescaling the same mesh.
                g.convexMesh->acquireReference();
                tires[j]->setGeometry(g);
                g.convexMesh->release();
                configureShape(*tires[j]);
            }
        }
    }
    PxShape* sweepWheels[4]={};
    void resetSweepWheels() {
        if(!sweepWheels[0]) return;
        for(PxU32 j=0;j<4;++j)
            sweepWheels[j]->setLocalPose(body.getCMassLocalPose()*PxTransform(car.mWheelsSimData.getWheelCentreOffset(j)));
    }
    void attachSweepWheels(PxMaterial& mat,PxConvexMesh& mesh) {
        if(tires[0] || sweepWheels[0]) throw std::runtime_error("Wheel shape already installed");
        for(PxU32 j=0;j<4;++j) {
            // Only the geometry and local pose are read by the SDK. Do not
            // register the wheel as a query target or a rigid collision pair.
            auto* shape=check(PxRigidActorExt::createExclusiveShape(body,PxConvexMeshGeometry(&mesh),mat,
                                                                     PxShapeFlags()));
            sweepWheels[j]=shape;
            bool found=false;
            for(PxU32 index=0;index<body.getNbShapes();++index) {
                PxShape* candidate=nullptr;
                body.getShapes(&candidate,1,index);
                if(candidate!=shape) continue;
                car.mWheelsSimData.setWheelShapeMapping(j,index);
                found=true;
                break;
            }
            if(!found) throw std::runtime_error("Missing sweep wheel mapping");
        }
        resetSweepWheels();
    }
    PxTriangleMesh* terrain=nullptr; // borrowed from the attached static shape
    PxTriangleMesh* queryMesh=nullptr;
    int sourceFace(PxU32 cooked, bool query=false, PxU32 tile=0) const {
        if(cooked==0xffffffffu) return -1;
        // Original streams retain the order in which the bundle enumerated cooked faces.
        if(tile) return int(tile-1+cooked);
        if(query) {
            if(!queryMesh || cooked>=queryMesh->getNbTriangles()) return -1;
            return int(nativeRoadFaces+(terrain?terrain->getNbTriangles():0)+queryMesh->getTrianglesRemap()[cooked]);
        }
        if(!terrain || cooked>=terrain->getNbTriangles()) return -1;
        return int(nativeRoadFaces+terrain->getTrianglesRemap()[cooked]);
    }
    void attachMesh(PxPhysics& px,PxMaterial& mat,PxTriangleMesh& mesh,
                    const PxVec3& anchor,bool doubleSided,bool queryOnly=false) {
        objects.reserve(objects.size()+1);
        auto* actor=check(px.createRigidStatic(PxTransform(anchor-PxVec3(0,offset,0))));
        objects.push_back({actor,anchor.y});
        PxTriangleMeshGeometry geometry(&mesh);
        if(doubleSided) geometry.meshFlags|=PxMeshGeometryFlag::eDOUBLE_SIDED;
        auto* shape=check(PxRigidActorExt::createExclusiveShape(*actor,geometry,mat));
        shape->setSimulationFilterData(PxFilterData(TERRAIN_MESH,queryOnly?1:0,0,0));
        configureShape(*shape);
        if(queryOnly) {
            // UE complex scene queries can hit this mesh. The rigid solver cannot.
            shape->setFlag(PxShapeFlag::eSIMULATION_SHAPE,false);
            queryMesh=&mesh;
        } else terrain=&mesh;
        scene.addActor(*actor);
    }
    struct Event { float fields[14]; };
    std::vector<Event> events;
#ifdef MINI_COLLISION
    MiniCollisionSensor sensor;
#ifdef MINI_FLEET
    struct Watch {
        const PxActor* actor=nullptr;
        int slot=-1;
        MiniCollisionSensor sensor;
    };
    std::vector<Watch> listeners;
#endif
#endif
    void beginFrame() {
        events.clear();
        overflow=false;
#ifdef MINI_COLLISION
        sensor.begin();
#ifdef MINI_FLEET
        for(auto& item:listeners) item.sensor.begin();
#endif
#endif
    }
    int substep=0;
    float offset=0;
    bool overflow=false;
    bool maskGround=false;
    bool groundDisabled=false;
    PxShapeFlags savedGroundFlags;
    void disableGround() {
        if(groundDisabled) return;
        savedGroundFlags=ground->getFlags();
        ground->setFlag(PxShapeFlag::eSCENE_QUERY_SHAPE,false);
        ground->setFlag(PxShapeFlag::eSIMULATION_SHAPE,false);
        groundDisabled=true;
    }
    float rect[4]={};
    bool inside(const PxVec3& p) const {
        return p.z>=rect[0] && p.x>=rect[1] && p.z<rect[2] && p.x<rect[3];
    }
    void prepareRays(const PxTransform& plane) {
        if(!maskGround) return;
        const auto n=plane.q.getBasisVector0();
        const auto cm=body.getGlobalPose()*body.getCMassLocalPose();
        auto& w=car.mWheelsSimData;
        for(int j=0;j<4;++j) {
            const auto center=cm.transform(w.getWheelCentreOffset(j));
            const auto dir=cm.rotate(w.getSuspTravelDirection(j));
            const float den=n.dot(dir);
            const bool skip=std::abs(den)>1.e-6f && inside(center+dir*(n.dot(plane.p-center)/den));
            w.setSceneQueryFilterData(j,PxFilterData(skip?1:0,0,0,0));
        }
    }

    ContactScene(PxScene& s,PxRigidDynamic& b,PxVehicleDrive4W& c):scene(s),body(b),car(c){}
    ~ContactScene() {
        scene.setSimulationEventCallback(nullptr);
        scene.setContactModifyCallback(nullptr);
        for(auto& box:objects) box.actor->release();
        for(PxU32 j=0;j<4;++j) if(sweepWheels[j]) {
            car.mWheelsSimData.setWheelShapeMapping(j,-1);
            body.detachShape(*sweepWheels[j]);
        }
        for(auto* shape:tires) if(shape) body.detachShape(*shape);
        if(nativeBody) {
            chassis->setFlag(PxShapeFlag::eSIMULATION_SHAPE,true);
            body.detachShape(*nativeBody);
        }
        if(calibrated) {
            car.mDriveSimData.setDiffData(savedDiff);
            car.mDriveSimData.setAckermannGeometryData(savedAck);
            car.mWheelsSimData.setSubStepCount(savedThreshold,savedLow,savedHigh);
            car.mWheelsSimData.setTireLoadFilterData(savedFilter);
            car.mWheelsSimData.setMinLongSlipDenominator(savedMinSlip);
            body.setSolverIterationCounts(savedPositionIters,savedVelocityIters);
            body.setLinearDamping(savedLinearDamping);
            body.setAngularDamping(savedAngularDamping);
            body.setMaxAngularVelocity(savedMaxAngular);
            for(int j=0;j<4;++j) pairs->setTypePairFriction(0,j,savedFriction[j]);
#ifdef MINI_FLEET
            for(int j=0;j<4;++j) pairs->setTypePairFriction(1,j,savedFriction[j]);
#endif
        }
        if(nativeBody || calibrated) {
            body.setCMassLocalPose(originalCM);
            body.setMassSpaceInertiaTensor(originalInertia);
            auto& data=car.mWheelsSimData;
            for(int j=0;j<4;++j) {
                data.setWheelData(j,saved[j].wheel);
                data.setSuspensionData(j,saved[j].suspension);
                data.setWheelCentreOffset(j,saved[j].center);
                data.setSuspForceAppPointOffset(j,saved[j].spring);
                data.setTireForceAppPointOffset(j,saved[j].tire);
            }
        }
        if(oldGroundOffset>0) ground->setContactOffset(oldGroundOffset);
        if(oldBodyOffset>0) chassis->setContactOffset(oldBodyOffset);
        if(chassis) chassis->setSimulationFilterData(PxFilterData());
        if(ground) {
            if(groundDisabled) ground->setFlags(savedGroundFlags);
            ground->setSimulationFilterData(PxFilterData());
            ground->setQueryFilterData(PxFilterData());
        }
        for(int j=0;j<4;++j) car.mWheelsSimData.setSceneQueryFilterData(j,PxFilterData());
    }
    void install(PxPhysics& px, PxFoundation& foundation, PxRigidStatic& plane,
                 PxMaterial& mat,const float* solids,int ns,const float* curbs,int nc,
                 bool wheels,float origin,const float* roads,int nr,const float* clip) {
        offset=origin;
        maskGround=clip!=nullptr;
        if(clip) std::copy(clip,clip+4,rect);
        objects.reserve(ns+nc+nr);
        events.reserve(128);
        plane.getShapes(&ground,1);
        body.getShapes(&chassis,1);
        oldGroundOffset=ground->getContactOffset();
        oldBodyOffset=chassis->getContactOffset();
        configureShape(*ground);
        configureShape(*chassis);
        if(ue) mat.setFrictionCombineMode(PxCombineMode::eAVERAGE);
        ground->setSimulationFilterData(PxFilterData(ROAD,0,0,maskGround?1:0));
        ground->setQueryFilterData(PxFilterData(ROAD,0,0,0));
        chassis->setSimulationFilterData(PxFilterData(CHASSIS,0,0,0));
        scene.setSimulationEventCallback(this);
        scene.setContactModifyCallback(this);
        for(int k=0;k<ns+nc+nr;++k) {
            const auto kind=k<ns ? SOLID : k<ns+nc ? CURB : ROAD;
            const int id=kind==SOLID ? k : kind==CURB ? k-ns : k-ns-nc;
            const float* p=(kind==SOLID?solids:kind==CURB?curbs:roads)+7*id;
            const PxTransform pose(PxVec3(p[1],p[2]-offset,p[0]),PxQuat(p[3],PxVec3(0,1,0)));
            auto* actor=check(px.createRigidStatic(pose));
            objects.push_back({actor,p[2]});
            auto* shape=check(PxRigidActorExt::createExclusiveShape(*actor,PxBoxGeometry(p[5],p[6],p[4]),mat));
            shape->setSimulationFilterData(PxFilterData(kind,id,0,0));
            shape->setFlag(PxShapeFlag::eSCENE_QUERY_SHAPE,kind!=SOLID);
            configureShape(*shape);
            scene.addActor(*actor);
        }
        if(!wheels) return;
        auto release=[](PxCooking* c){c->release();};
        std::unique_ptr<PxCooking,decltype(release)> cooking(
            check(PxCreateCooking(PX_PHYSICS_VERSION,foundation,PxCookingParams(px.getTolerancesScale()))),release);
        for(int i=0;i<4;++i) {
            const auto& d=car.mWheelsSimData.getWheelData(i);
            constexpr int sides=32;
            PxVec3 points[2*sides];
            for(int j=0;j<2*sides;++j) {
                const float theta=2*PxPi*(j%sides)/sides;
                points[j]=PxVec3((j<sides?-.5f:.5f)*d.mWidth,
                                 std::cos(theta)*d.mRadius,std::sin(theta)*d.mRadius);
            }
            PxConvexMeshDesc desc;
            desc.points.count=2*sides;
            desc.points.stride=sizeof(PxVec3);
            desc.points.data=points;
            desc.flags=PxConvexFlag::eCOMPUTE_CONVEX;
            auto* mesh=check(cooking->createConvexMesh(desc,px.getPhysicsInsertionCallback()));
            auto* shape=PxRigidActorExt::createExclusiveShape(body,PxConvexMeshGeometry(mesh),mat);
            mesh->release();
            tires[i]=check(shape);
            configureShape(*shape);
            shape->setSimulationFilterData(PxFilterData(TIRE,i,0,0));
            shape->setFlag(PxShapeFlag::eSCENE_QUERY_SHAPE,false);
        }
    }
    void reset(float origin) {
        events.clear(); overflow=false;
#ifdef CARLA_LITE_STOCK_DESC
        traffic.reset();
#endif
        if(origin==offset) return;
        offset=origin;
        for(auto& obj:objects) {
            auto t=obj.actor->getGlobalPose();
            t.p.y=obj.z-offset;
            obj.actor->setGlobalPose(t);
        }
    }
    void poseWheels(const PxWheelQueryResult* w) {
        if(tires[0] && !body.isSleeping())
            for(int j=0;j<4;++j) tires[j]->setLocalPose(w[j].localPose);
    }
    void onContactModify(PxContactModifyPair* pairs,PxU32 count) override {
        for(PxU32 j=0;j<count;++j) {
            auto& p=pairs[j];
            const int side=p.actor[0]==&body?0:1;
            const auto tag=shapeTag(p.shape[side]);
            // SDK rejects suspension-aligned contacts and accounts for wheel spin.
            // Retained solve points are moved to the suspension application point.
            if(tag.word0==TIRE) {
                if(PxVehicleModifyWheelContacts(car,tag.word1,1.f,PX_MAX_F32,p)) {
                    // 3.4.2 ignore() only writes zero. setMaxImpulse also flags
                    // eHAS_MAX_IMPULSE for the solver when only part of a pair is ignored.
                    for(PxU32 k=0;k<p.contacts.size();++k)
                        if(p.contacts.getMaxImpulse(k)==0.f) p.contacts.setMaxImpulse(k,0.f);
                }
            }
            else if(maskGround && p.shape[1-side]==ground)
                for(PxU32 k=0;k<p.contacts.size();++k)
                    if(inside(p.contacts.getPoint(k))) p.contacts.setMaxImpulse(k,0.f);
        }
    }
    void onContact(const PxContactPairHeader& h,const PxContactPair* pairs,PxU32 count) override {
#ifdef MINI_FLEET
        if(h.flags&(PxContactPairHeaderFlag::eREMOVED_ACTOR_0|PxContactPairHeaderFlag::eREMOVED_ACTOR_1)) return;
        // A ScenarioRunner sensor is attached to its own vehicle. Neither
        // participant must be the hero for ActorFlow to receive an event.
        if(nativeCM) for(auto& w:listeners) {
            const int owner=h.actors[0]==w.actor?0:1;
            if(h.actors[owner]!=w.actor) continue;
            try { w.sensor.observe(h,pairs,count,owner,substep); }
            catch(...) { overflow=true;return; }
        }
#endif
        const int side=h.actors[0]==&body?0:1;
        if(h.actors[side]!=&body) return;
#ifdef MINI_COLLISION
        if(h.flags&(PxContactPairHeaderFlag::eREMOVED_ACTOR_0|PxContactPairHeaderFlag::eREMOVED_ACTOR_1)) return;
        if(nativeCM) {
            try { sensor.observe(h,pairs,count,side,substep); }
            catch(...) { overflow=true; return; }
        }
#endif
        const float sign=side?-1.f:1.f;
        for(PxU32 i=0;i<count;++i) {
            auto& pair=pairs[i];
            if(pair.flags&(PxContactPairFlag::eREMOVED_SHAPE_0|PxContactPairFlag::eREMOVED_SHAPE_1)) continue;
            const auto own=shapeTag(pair.shapes[side]);
            const auto other=shapeTag(pair.shapes[1-side]);
            PxContactPairPoint points[256];
            const auto n=pair.extractContacts(points,256);
            for(PxU32 j=0;j<n;++j) {
                auto& cp=points[j];
                const PxVec3 impulse=cp.impulse*sign;
                if(impulse.magnitudeSquared()==0) continue;
                const auto normal=cp.normal*sign;
                const auto pos=cp.position;
                const int index=other.word0==TERRAIN_MESH
                    ? sourceFace(side?cp.internalFaceIndex0:cp.internalFaceIndex1,false,other.word2)
                    : pair.shapes[1-side]==ground?-1:int(other.word1);
                try {
                    if(nativeCM) {
                        const auto global=pos+worldOrigin;
                        events.push_back({{float(substep),float(other.word0),float(index),-1.f,
                            global.x*.01f,global.y*.01f,global.z*.01f,normal.x,normal.y,normal.z,
                            impulse.x*.01f,impulse.y*.01f,impulse.z*.01f,impulse.magnitude()*.01f}});
                        continue;
                    }
                    events.push_back({{float(substep),float(other.word0),
                        float(index),own.word0==TIRE?float(own.word1):-1.f,
                        pos.z,pos.x,pos.y+offset,normal.z,normal.x,normal.y,
                        impulse.z,impulse.x,impulse.y,impulse.magnitude()}});
                } catch (...) {overflow=true;return;}
            }
        }
    }
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
};
