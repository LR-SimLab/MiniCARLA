// Traffic UBoxComponent overlaps. Read the existing scene between fetchResults
// and the next command. A trigger never enters the dynamics scene, so it
// cannot change rigid IDs, wheel raycasts, contact order or solver state.
// USkeletalMeshComponent::ComponentOverlapMultiImpl (2482-2506) calls
// FBodyInstance::OverlapMulti (3775-3814) with the moving component shapes.
// A vehicle's CARLA reporting box has NoCollision and is not a query shape.
// The standalone AABB tree in the pinned 3.4 SDK keeps these out of the
// dynamics scene. The scene query replacement in later SDKs is not used.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable:4996)
#endif
namespace {
// USkeletalMeshComponent::UpdateKinematicBonesToAnim uses the component
// transform before the next simulation. GetUnrealWorldTransform requests
// global pose even if a later component move skipped the physics update.
bool wheelSpheres(const World& owner,const World& car,PxVec3* centers,float* radii) {
    const int id=car.modelId?car.modelId:owner.heroBoneModel;
    if(!id || id>int(owner.models.size())) return false;
    const auto& model=owner.models[id-1];
    if(!model.hasWheelBones) return false;
    const auto& frame=car.wheelFrame;
    const auto& p=frame.valid?frame.location:car.rootComponent.location;
    const auto& q=frame.valid?frame.rotation:car.rootRotation;
    for(int i=0;i<4;++i) {
        const auto& ref=model.wheelBones[i];
        carla426::WheelPose bone{ref.pivot,ref.bone};
        if(frame.valid) bone.apply(frame.offsets[i]);
        const auto pivot=p+rotation426::rotatePosition(q,bone.position);
        const auto rot=rotation426::product(q,bone.rotation);
        centers[i]=pivot+rotation426::rotatePosition(rot,ref.scaledCenter);
        radii[i]=model.boneSpheres[i][3];
    }
    return true;
}

struct SignalVolume final : PxSpatialIndexItem {
    PxBoxGeometry geometry;
    PxTransform pose;
    PxBounds3 bounds;
    PxU32 slot=0;
    SignalVolume(const float* p,const PxVec3& origin):
        geometry(p[3]*100.f,p[4]*100.f,p[5]*100.f),
        pose(PxVec3(p[0]*100.f,p[1]*100.f,p[2]*100.f)-origin,
             rotation426::quaternion(p[6],p[7],p[8]).getNormalized()) {
        if(!geometry.isValid() || !pose.isValid()) throw std::invalid_argument("Invalid trigger geometry");
        bounds=PxGeometryQuery::getWorldBounds(geometry,pose);
    }
};
struct TriggerOverlap final : PxSpatialOverlapCallback {
    const PxGeometry& geometry;
    const PxTransform& pose;
    PxU8* output;
    PxU8 kind;
    TriggerOverlap(const PxGeometry& g,const PxTransform& p,PxU8* o,PxU8 k):
        geometry(g),pose(p),output(o),kind(k) {}
    void test(const SignalVolume& v) {
        if(!output[v.slot] && PxGeometryQuery::overlap(geometry,pose,v.geometry,v.pose))
            output[v.slot]=kind;
    }
    PxAgain onHit(PxSpatialIndexItem& item) override {
        test(static_cast<const SignalVolume&>(item));
        return true;
    }
};
struct SignalVolumes {
    PxVec3 origin;
    std::vector<SignalVolume> volumes;
    PxSpatialIndex* index=nullptr;
    ~SignalVolumes() {if(index) index->release();}
    void build() {
        // No vector growth once PhysX owns references. For small routes
        // keep the direct test to avoid building an index per world.
        if(volumes.size()>=64) index=check(PxCreateSpatialIndex());
        for(PxU32 i=0;i<volumes.size();++i) {
            auto& v=volumes[i];
            v.slot=i;
            if(index && index->insert(v,v.bounds)==PX_SPATIAL_INDEX_INVALID_ITEM_ID)
                throw std::runtime_error("Cannot index trigger");
        }
        if(index) index->flush();
    }
    void overlap(const PxGeometry& geometry,const PxTransform& pose,PxU8* output,PxU8 kind) const {
        // SDK bounds are a conservative rejection only. All positive tests
        // come from the SDK narrow phase, in the same cm frame as the car.
        const auto bounds=PxGeometryQuery::getWorldBounds(geometry,pose);
        TriggerOverlap visitor(geometry,pose,output,kind);
        if(index) index->overlap(bounds,visitor);
        else for(const auto& v:volumes) if(bounds.intersects(v.bounds)) visitor.test(v);
    }
    void query(const World& owner,const World& v,PxU8* output) const {
        const auto& body=*v.body;
        const auto actor=body.getGlobalPose();
        const auto count=body.getNbShapes();
        PxShape* shapes[256];
        if(!count || count>256 || body.getShapes(shapes,count)!=count)
            throw std::runtime_error("Unexpected vehicle shape count");
        std::fill(output,output+volumes.size(),PxU8(0));
        for(PxU32 j=0;j<count;++j) {
            const auto& shape=*shapes[j];
            const auto type=shape.getGeometryType();
            // The pre-catalog MKZ adapter retains its disabled SI box at
            // slot 0. It is not bound to the PhysicsAsset in UE.
            if(!v.modelId && type==PxGeometryType::eBOX &&
               !shape.getFlags().isSet(PxShapeFlag::eSIMULATION_SHAPE) &&
               !shape.getFlags().isSet(PxShapeFlag::eSCENE_QUERY_SHAPE)) continue;
            // This is the vehicle-initiated overlap, not a filter applied
            // to a wheel as the target of some other component's query.
            if(type==PxGeometryType::eHEIGHTFIELD || type==PxGeometryType::eTRIANGLEMESH) continue;
            if(type!=PxGeometryType::eCONVEXMESH && type!=PxGeometryType::eBOX &&
               type!=PxGeometryType::eSPHERE && type!=PxGeometryType::eCAPSULE)
                throw std::runtime_error("Unexpected fleet query geometry");
            const auto geometry=shape.getGeometry();
            const auto pose=actor*shape.getLocalPose();
            bool wheel=false;
            if(v.car) for(PxU32 k=0;k<4;++k)
                wheel|=v.car->mWheelsSimData.getWheelShapeMapping(k)==PxI32(j);
            overlap(geometry.any(),pose,output,wheel?2:1);
        }
        PxVec3 centers[4];
        float radii[4];
        if(wheelSpheres(owner,v,centers,radii))
            for(int i=0;i<4;++i)
                overlap(PxSphereGeometry(radii[i]),PxTransform(centers[i]),output,3);
    }
};
}

// Optional four-wheel catalog prefix. Bicycles have separate geometry.
// Each row holds the component-space pivot, scaled sphere center in bone
// space, root quaternion and reference bone quaternion, in cm and xyzw.
API int px_signal_wheel_bones(Batch* b,const float* rows,int n,int hero) {
    if(!b || b->n!=1 || !rows || n<1 || n>256 || hero<1 || hero>n) return -1;
    auto& owner=b->worlds[0];
    if(owner.heroBoneModel || n>int(owner.models.size())) return -2;
    for(int i=0;i<n;++i) {
        const auto& model=owner.models[i];
        if(!model.queryReady || model.bikeWheel) return -3;
        for(int j=0;j<4;++j) {
            const auto* a=rows+14*(4*i+j);
            for(int k=0;k<14;++k) if(!std::isfinite(a[k])) return -4;
            const PxQuat parent(a[6],a[7],a[8],a[9]),wheel(a[10],a[11],a[12],a[13]);
            if(!parent.isUnit() || !wheel.isUnit()) return -5;
            const auto& s=model.boneSpheres[j];
            const PxVec3 pivot(a[0],a[1],a[2]),center(a[3],a[4],a[5]);
            const auto q=rotation426::product(parent,wheel);
            if((pivot+rotation426::rotatePosition(q,center)-PxVec3(s[0],s[1],s[2])).magnitude()>.001f)
                return -6;
        }
    }
    for(int i=0;i<n;++i) {
        auto& model=owner.models[i];
        for(auto& bone:model.wheelBones) {
            bone.pivot=PxVec3(rows[0],rows[1],rows[2]);
            bone.scaledCenter=PxVec3(rows[3],rows[4],rows[5]);
            bone.bone=rotation426::product(PxQuat(rows[6],rows[7],rows[8],rows[9]),
                                          PxQuat(rows[10],rows[11],rows[12],rows[13]));
            rows+=14;
        }
        model.hasWheelBones=true;
    }
    owner.heroBoneModel=hero;
    return 0;
}

// Read-only diagnostic. No skeleton exported for an unbound model.
API int px_signal_bone_snapshot(Batch* b,PxU32 id,float* dst,int n) {
    if(!b || b->n!=1 || !dst || n!=28) return -1;
    const auto& owner=b->worlds[0];
    const World* car=id?nullptr:&owner;
    if(id) for(const auto& v:owner.fleet) if(v && v->actorId==id){car=v.get(); break;}
    if(!car || !car->body || car->body->getScene()!=owner.scene) return -2;
    PxVec3 centers[4];
    float radii[4];
    if(!wheelSpheres(owner,*car,centers,radii)) return 0;
    for(int j=0;j<4;++j,dst+=7) {
        const auto& slot=car->wheelFrame.offsets[j];
        const auto p=centers[j]+owner.worldOrigin;
        dst[0]=p.x; dst[1]=p.y; dst[2]=p.z; dst[3]=radii[j];
        dst[4]=slot.RotOffset.Pitch; dst[5]=slot.RotOffset.Yaw; dst[6]=slot.LocOffset.z;
    }
    return 4;
}

// Rows are world metres (centre, half extent) followed by UE pitch/yaw/roll in degrees.
API SignalVolumes* px_signal_create(Batch* b,const float* rows,int n) {
    if(!b || b->n!=1 || !rows || n<=0 || n>65536) return nullptr;
    try {
        auto q=std::make_unique<SignalVolumes>();
        q->origin=b->worlds[0].worldOrigin;
        q->volumes.reserve(n);
        for(int i=0;i<n;++i,rows+=9) {
            for(int k=0;k<9;++k) if(!std::isfinite(rows[k]) || std::abs(rows[k])>1.e6f) return nullptr;
            q->volumes.emplace_back(rows,q->origin);
        }
        q->build();
        return q.release();
    } catch(...) {return nullptr;}
}
API void px_signal_release(SignalVolumes* q) {delete q;}

// Original actor IDs, not role slots or transient light-manager indices.
// 0 is the hero. 255 marks an unregistered actor for explicit fallback.
API int px_signal_overlaps(Batch* b,const SignalVolumes* q,const PxU32* ids,
                           int n,int width,PxU8* matrix) {
    if(!b || b->n!=1 || !q || width!=int(q->volumes.size()) ||
       n<0 || n>2048 || (n && (!ids || !matrix))) return -1;
    auto& w=b->worlds[0];
    if(!w.native() || !w.body || !w.scene || w.worldOrigin!=q->origin) return -2;
    try {
        int missing=0;
        for(int i=0;i<n;++i,matrix+=width) {
            const World* vehicle=nullptr;
            if(!ids[i]) vehicle=&w;
            else for(const auto& v:w.fleet) if(v && v->actorId==ids[i]) {vehicle=v.get(); break;}
            if(!vehicle || !vehicle->body || vehicle->body->getScene()!=w.scene) {
                if(!ids[i]) return -3;
                std::fill(matrix,matrix+width,PxU8(255));
                ++missing;
                continue;
            }
            q->query(w,*vehicle,matrix);
        }
        return missing;
    } catch(...) {return -4;}
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif
