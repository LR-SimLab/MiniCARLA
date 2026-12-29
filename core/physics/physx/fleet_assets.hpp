// Static components supplied by the exported UBodySetup overlay, in UE centimetres.
API int px_fleet_static_material(Batch* b,int index,int kind,PxU8* stream,int bytes,
                                 const float* p,int simulation,int query,const PxU8* verifiedHash,
                                 int defaultPhysical) {
    if(!b || b->n!=1 || !p || kind<0 || kind>3 || (!simulation && !query) ||
       (kind<=1 && (!stream || bytes<64))) return -1;
    auto& w=b->worlds[0];
    if(defaultPhysical && (defaultPhysical!=1 || kind!=0 || !w.defaultPhysical)) return -3;
    auto& px=*sdk().px;
    if(!w.contacts || !w.contacts->nativeCM || index!=int(w.contacts->envTags.size())) return -2;
    auto& c=*w.contacts;
    for(int i=0;i<12;++i) if(!std::isfinite(p[i])) return -3;
    // The SDK's static actor constructor performs normalization itself.
    const auto q=rotation426::quaternion(p[3],p[4],p[5]);
    const PxTransform pose(PxVec3(p[0],p[1],p[2]),q);
    const PxMeshScale scale(PxVec3(p[6],p[7],p[8]),PxQuat(PxIdentity));
    try {
        auto release=[](auto* v){v->release();};
        std::unique_ptr<PxRigidStatic,decltype(release)> a(check(px.createRigidStatic(pose)),release);
        PxShape* shape=nullptr;
        bool shared=false;
        std::shared_ptr<RoadGeometry> geometry;
        if(kind<=1)
            geometry=roadGeometry(px,stream,bytes,verifiedHash,shared,kind==1);
        if(kind==0) {
            auto count=geometry->materials;
            std::vector<PxMaterial*> mats(count,defaultPhysical?w.defaultPhysical:w.material);
            PxTriangleMeshGeometry geo(geometry->mesh,scale);
            if(!geo.isValid()) return -5;
            shape=check(PxRigidActorExt::createExclusiveShape(*a,geo,mats.data(),count));
        } else if(kind==1) {
            PxConvexMeshGeometry geo(geometry->convex,scale);
            if(!geo.isValid()) return -5;
            shape=check(PxRigidActorExt::createExclusiveShape(*a,geo,*w.material));
        } else if(kind==2) {
            PxBoxGeometry geo(p[9],p[10],p[11]);
            if(!geo.isValid()) return -5;
            shape=check(PxRigidActorExt::createExclusiveShape(*a,geo,*w.material));
        } else {
            PxCapsuleGeometry geo(p[9],p[10]);
            if(!geo.isValid()) return -5;
            shape=check(PxRigidActorExt::createExclusiveShape(*a,geo,*w.material));
        }
        shape->setFlag(PxShapeFlag::eSIMULATION_SHAPE,simulation!=0);
        shape->setFlag(PxShapeFlag::eSCENE_QUERY_SHAPE,query!=0);
        shape->setSimulationFilterData(kind==0?(simulation?c.roadSimulation:c.complexSimulation):c.boxSimulation);
        shape->setQueryFilterData(kind==0?(simulation?c.roadQuery:c.complexQuery):c.boxQuery);
        const auto bounds=PxGeometryQuery::getWorldBounds(shape->getGeometry().any(),PxTransform(PxIdentity),1.f);
        shape->setContactOffset(kind==0?1.f:PxClamp(.01f*bounds.getExtents().minElement(),.0001f,1.f));
        if(geometry) {
            c.roads.push_back(geometry);
            c.sharedStatic+=shared;
        }
        c.envTags.emplace_back(13,PxU32(index),0,0);
        shape->userData=&c.envTags.back();
        c.objects.push_back({a.get(),pose.p.z});
        w.scene->addActor(*a.release());
        return 0;
    } catch(...) {return -6;}
}

API int px_fleet_static_shared(Batch* b,int index,int kind,PxU8* stream,int bytes,
                               const float* p,int simulation,int query,const PxU8* verifiedHash) {
    return px_fleet_static_material(b,index,kind,stream,bytes,p,simulation,query,verifiedHash,0);
}

API int px_fleet_static(Batch* b,int index,int kind,PxU8* stream,int bytes,
                        const float* p,int simulation,int query) {
    return px_fleet_static_shared(b,index,kind,stream,bytes,p,simulation,query,nullptr);
}
API int px_fleet_static_reuse(Batch* b) {
    if(!b||b->n!=1||!b->worlds[0].contacts)return -1;
    return int(b->worlds[0].contacts->sharedStatic);
}

API int px_fleet_birth(Batch* b,float* out,int size) {
    if(!b || b->n!=1) return -1;
    const auto& values=b->worlds[0].birthFrames;
    if(!out) return int(values.size());
    if(size!=int(values.size())) return -2;
    std::copy(values.begin(),values.end(),out);
    return size;
}
