// UWorld::EncroachingBlockingGeometry on the registered vehicle component.
// No temporary SDK actors are inserted: doing so would consume rigid IDs
// and change the contact ordering of the actual driving scene.
#include "spawn_filter.inl"

// Inputs: Wheel_Shape cooked CVXM, original ExtendedBounds, four PhysicsAsset
// spheres and the two verified hull hashes per blueprint, in catalog order.
API int px_fleet_spawn_assets(Batch* b,PxU8* wheel,int bytes,const float* extents,
                              const float* spheres,const PxU8* hashes,int n) {
    if(!b || b->n!=1 || !wheel || bytes<64 || bytes>8388608 || !extents ||
       !spheres || !hashes || n<1 || n>256) return -1;
    auto& w=b->worlds[0];
    if(w.spawnWheel || w.bikeRegistrationStart || w.models.size()!=size_t(n)) return -2;
    const PxVec3 box(extents[0],extents[1],extents[2]);
    if(!box.isFinite() || box.minElement()<=0.f) return -3;
    for(int i=0;i<n;++i) {
        const auto& m=w.models[i];
        if(m.stream.empty() || carla426::GetCollisionChannel(m.query.word3)!=carla426::spawn::ECC_Vehicle)
            return -4;
        for(int j=0;j<16;++j) {
            const auto f=spheres[i*16+j];
            if(!std::isfinite(f) || (j%4==3 && f<=0.f)) return -5;
        }
    }
    try {
        bool shared=false;
        w.spawnWheel=roadGeometry(*sdk().px,wheel,bytes,hashes,shared,true);
        w.spawnExtents=box;
        for(int i=0;i<n;++i) {
            auto& m=w.models[i];
            std::memcpy(m.boneSpheres,spheres+i*16,sizeof(m.boneSpheres));
            std::memcpy(m.keys,hashes+32+i*64,sizeof(m.keys));
            m.queryReady=true;
        }
    } catch(...) {return -6;}
    return 0;
}

namespace {
struct SpawnQuery final : PxQueryFilterCallback {
    PxFilterData component;
    PxQueryHitType::Enum preFilter(const PxFilterData&,const PxShape* shape,
                                  const PxRigidActor*,PxHitFlags&) override {
        // ComponentOverlapMulti gathers touches, then uses the query hit
        // type to determine blocking. Short-circuit on the first such hit.
        return carla426::spawn::blocks(component,shape->getQueryFilterData())
            ?PxQueryHitType::eTOUCH:PxQueryHitType::eNONE;
    }
    PxQueryHitType::Enum postFilter(const PxFilterData&,const PxQueryHit&) override {
        return PxQueryHitType::eTOUCH;
    }
};

struct SpawnPose {
    ModelAsset* asset;
    PxTransform pose;
    SpawnPose(World& w,const float* row):asset(&w.models[int(row[0])-1]),
        pose(PxVec3(row[1]*100.f,row[2]*100.f,(row[3]+row[4])*100.f)-w.worldOrigin,
             rotation426::quaternion(row[5],row[6],row[7]).getNormalized()) {}
};
}

// Row = numeric model, global xyz metres, BA lift metres, pitch/yaw/roll
// degrees. The first row is the applicant. Following rows are accepted
// requests from this tick which have not yet been published to PxScene.
// The optional diagnostic identifies source, component, target kind, slot,
// and pending-row index. No stock replay coordinates enter this function.
API int px_fleet_spawn_overlap(Batch* b,const float* rows,int n,int live,int* report) {
    if(!b || b->n!=1 || !rows || n<1 || n>1024 || (live!=0 && live!=1)) return -1;
    auto& w=b->worlds[0];
    if(!w.spawnWheel || !w.native() || !w.contacts || !w.contacts->nativeBody) return -2;
    if(report) std::fill(report,report+5,0);
    for(int i=0;i<n;++i) {
        const float* row=rows+8*i;
        for(int j=0;j<8;++j) if(!std::isfinite(row[j])) return -3;
        if(row[0]<1.f || row[0]>float(w.models.size()) || row[0]!=float(int(row[0])) ||
           !w.models[int(row[0])-1].queryReady) return -4;
    }
    try {
        const SpawnPose applicant(w,rows);
        auto& m=*applicant.asset;
        SpawnQuery filter;
        filter.component=m.query;
        PxQueryFilterData options(PxQueryFlag::eSTATIC|PxQueryFlag::ePREFILTER|PxQueryFlag::eANY_HIT);
        if(live) options.flags|=PxQueryFlag::eDYNAMIC;
        std::vector<SpawnPose> queued;
        queued.reserve(n-1);
        for(int i=1;i<n;++i) {
            const SpawnPose other(w,rows+8*i);
            if(carla426::spawn::blocks(m.query,other.asset->query)) queued.push_back(other);
        }
        auto checkShape=[&](int part,const PxGeometry& geometry,const PxTransform& pose)->int {
            PxOverlapBuffer hit;
            if(w.scene->overlap(geometry,pose,hit,options,&filter) && hit.hasBlock) {
                const auto* shape=hit.block.shape;
                const auto tag=shapeTag(shape);
                if(report) {
                    report[0]=1; report[1]=part;
                    report[2]=int(tag.word0); report[3]=int(tag.word1);
                }
                if(shape==w.contacts->nativeBody) return 1;
                if(tag.word0==TRAFFIC_CAR || tag.word0==TRAFFIC_BICYCLE || tag.word0==TRAFFIC_WALKER)
                    return 2+int(tag.word1);
                return 0x10000+int(tag.word0);
            }
            for(size_t j=0;j<queued.size();++j) {
                auto& p=queued[j];
                const int count=p.asset->hullCount();
                for(int k=0;k<count;++k) {
                    if(!PxGeometryQuery::overlap(geometry,pose,
                        PxConvexMeshGeometry(modelHull(*p.asset,k)),p.pose)) continue;
                    if(report) {
                        report[0]=2; report[1]=part; report[2]=int(p.asset->trafficKind());
                        report[3]=k; report[4]=int(j)+1;
                    }
                    return 0x20000+int(j)+1;
                }
            }
            return 0;
        };
        const int count=m.hullCount();
        for(int k=0;k<count;++k) {
            // Diagnostic component IDs 2..9 remain reserved for the wheels
            // and skeletal spheres. Hulls after the second start at 10.
            const int part=k<2?k:k+8;
            if(int hit=checkShape(part,PxConvexMeshGeometry(modelHull(m,k)),applicant.pose)) return hit;
        }
        // Vehicle SDK wheel shapes on the chassis. Their target filters
        // are Ignore. Here they belong to the *applicant* component.
        const auto& box=w.spawnExtents;
        const auto& cm=m.data.com;
        // BodyInstance::OverlapMulti skips triangle meshes as query shapes.
        if(!m.bikeWheel) for(int k=0;k<4;++k) {
            const auto& d=m.data.wheels[k];
            const auto& p=d.centre;
            const PxMeshScale scale(PxVec3(d.wheel[0]/box.x,d.wheel[1]/box.y,d.wheel[0]/box.z));
            const PxConvexMeshGeometry geo(w.spawnWheel->convex,scale);
            if(!geo.isValid()) return -5;
            const auto local=PxTransform(PxVec3(cm[0]+p[0],cm[1]+p[1],cm[2]+p[2]));
            if(int hit=checkShape(2+k,geo,applicant.pose*local)) return hit;
        }
        // Separate skeletal bodies. Use their reference bone transforms,
        // not the Vehicle SDK wheel centre or suspension displacement.
        for(int k=0;k<4;++k) {
            const auto& s=m.boneSpheres[k];
            const PxTransform local(PxVec3(s[0],s[1],s[2]));
            if(int hit=checkShape(6+k,PxSphereGeometry(s[3]),applicant.pose*local)) return hit;
        }
        return 0;
    } catch(...) {return -6;}
}
