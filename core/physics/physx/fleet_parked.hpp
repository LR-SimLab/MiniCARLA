// AStaticMeshFactory, mass left at zero: one Static component, BlockAll,
// simple convex contacts and separate complex queries. World poses are the
// original SpawnActor transforms (global metres, CARLA degrees, uniform scale).
API int px_fleet_parked_clear(Batch* b){
    if(!b || b->n!=1)return -1;
    b->worlds[0].parkedMeshes.clear();
    return 0;
}
API int px_fleet_parked_count(Batch* b){
    if(!b || b->n!=1)return -1;
    return int(b->worlds[0].parkedMeshes.size());
}
API int px_fleet_parked(Batch* b,int index,const float* p,
                         PxU8* hull,int nh,const PxU8* kh,
                         PxU8* mesh,int nm,const PxU8* km){
    if(!b || b->n!=1 || index<0 || !p || !hull || !mesh || !kh || !km ||
       nh<64 || nm<64 || std::memcmp(hull,"NXS\x01" "CVXM",8) ||
       std::memcmp(mesh,"NXS\x01" "MESH",8))return -1;
    auto& w=b->worlds[0];
    if(!w.contacts || !w.contacts->nativeCM || !w.defaultPhysical || !w.spawned ||
       size_t(index)!=w.contacts->envTags.size()+w.parkedMeshes.size())return -2;
    for(int j=0;j<7;++j)if(!std::isfinite(p[j]))return -3;
    if(!(p[6]>0.f))return -3;
    try {
        auto& px=*sdk().px;
        auto& c=*w.contacts;
        bool shared=false;
        auto car=std::make_unique<ParkedMesh>();
        car->tag=PxFilterData(13,PxU32(index),0,0);
        car->simple=roadGeometry(px,hull,nh,kh,shared,true);
        car->complex=roadGeometry(px,mesh,nm,km,shared,false);
        PxTransform t(PxVec3(p[0],p[1],p[2])*100.f-w.worldOrigin,
                      rotation426::quaternion(p[3],p[4],p[5]));
        if(!t.isValid())return -3;
        const PxMeshScale scale{PxVec3(p[6]),PxQuat(PxIdentity)};
        PxConvexMeshGeometry simple(car->simple->convex,scale);
        PxTriangleMeshGeometry complex(car->complex->mesh,scale);
        if(!simple.isValid() || !complex.isValid())return -4;
        auto& body=*(car->body=check(px.createRigidStatic(t)));
        auto* a=check(PxRigidActorExt::createExclusiveShape(body,simple,*w.defaultPhysical));
        std::vector<PxMaterial*> mats(car->complex->materials,w.defaultPhysical);
        auto* q=check(PxRigidActorExt::createExclusiveShape(body,complex,mats.data(),
                     car->complex->materials,PxShapeFlag::eSCENE_QUERY_SHAPE));
        const auto bounds=PxGeometryQuery::getWorldBounds(simple,PxTransform(PxIdentity),1.f);
        a->setContactOffset(PxClamp(.01f*bounds.getExtents().minElement(),.0001f,1.f));
        q->setContactOffset(1.f);
        const PxU32 owner=0x40000000u+2u*PxU32(index);
        for(auto* shape:{a,q}){
            auto query=shape==a?c.boxQuery:c.complexQuery;
            auto sim=shape==a?c.boxSimulation:c.complexSimulation;
            query.word0=owner;sim.word2=owner+1;
            shape->setRestOffset(0.f);
            shape->setQueryFilterData(query);
            shape->setSimulationFilterData(sim);
            shape->userData=&car->tag;
        }
        w.scene->addActor(body);
        w.parkedMeshes.push_back(std::move(car));
        return 0;
    } catch(...) {return -5;}
}
