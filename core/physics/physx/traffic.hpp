// Included inside reference.cpp's anonymous namespace for the CARLA 0.9.15
// adapter. The caller owns NPC decisions. PhysX owns the contact response on
// the ego vehicle. Kinematic boxes do not reproduce NPC inertia or ragdolls.
struct TrafficProxies {
    static bool supported(float kind) {
#ifdef MINI_COLLISION
        // Additional scene props use blocking boxes and explicit semantic tags.
        // A signal (6) is never itself a collision shape.
        if(kind==4.f || kind==5.f) return true;
#endif
        return kind==1.f || kind==2.f || kind==3.f;
    }
    struct Actor {
        PxRigidDynamic* body=nullptr;
        PxFilterData tag;
        PxVec3 from, to;
        float yaw=0.f, targetYaw=0.f, halfLength=0.f, halfWidth=0.f;
        float capsuleHeight=0.f;
        Actor()=default;
        Actor(const Actor&)=delete;
        Actor& operator=(const Actor&)=delete;
        ~Actor() { if(body) body->release(); }

        static PxTransform pose(const PxVec3& p,float radians) {
            return PxTransform(p,PxQuat(radians,PxVec3(0,0,1)));
        }
        void target(const float* p,const PxVec3& origin) {
            from=to; yaw=targetYaw;
            // Walker actor locations are capsule centers. Legacy traffic rows
            // without measured capsules still supply road contact height.
            to=PxVec3(p[0]*100.f,p[1]*100.f,p[2]*100.f+(capsuleHeight?0.f:halfHeight()))-origin;
            targetYaw=p[3];
        }
        float halfHeight() const { return tag.word0==TRAFFIC_CAR ? 75.f : 90.f; }
        void create(PxPhysics& px,PxMaterial& mat,const PxShape& chassis,
                    const float* p,PxU32 kind,PxU32 slot,const PxVec3& origin,float walkerHeight) {
            tag=PxFilterData(kind,slot,0,0);
            capsuleHeight=walkerHeight;
            halfLength=p[6]; halfWidth=p[7];
            to=PxVec3(0.f);
            target(p,origin);
            from=to; yaw=targetYaw;
            body=check(px.createRigidDynamic(pose(to,targetYaw)));
            body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
            // Simulation only. A proxy must never replace a suspension hit.
            const PxShapeFlags flags(PxShapeFlag::eSIMULATION_SHAPE);
            PxShape* s;
            if(capsuleHeight) {
                // Measured collision cylinder, centered on the actor. This
                // remains a proxy for the animated skeletal PhysicsAsset.
                PxCapsuleGeometry capsule(halfLength*100.f,(capsuleHeight-halfLength)*100.f);
                s=check(PxRigidActorExt::createExclusiveShape(*body,capsule,mat,flags));
                s->setLocalPose(PxTransform(PxQuat(PxHalfPi,PxVec3(0,1,0))));
                s->setContactOffset(PxMin(1.f,.01f*capsule.radius));
            } else {
                PxBoxGeometry box(halfLength*100.f,halfWidth*100.f,halfHeight());
                s=check(PxRigidActorExt::createExclusiveShape(*body,box,mat,flags));
                s->setContactOffset(PxMin(1.f,.01f*box.halfExtents.minElement()));
            }
            // Reuse measured chassis response mask and UE filter shader for
            // blocking proxies. No measured pedestrian filter is available.
            auto filter=chassis.getSimulationFilterData();
            filter.word2=0x10000000u+slot;
            s->setSimulationFilterData(filter);
            s->userData=&tag;
        }
        void advance(float fraction) {
            if(from==to && yaw==targetYaw) return;
            const float delta=std::remainder(targetYaw-yaw,2.f*PxPi);
            const auto next=fraction==1.f ? pose(to,targetYaw) :
                pose(from+(to-from)*fraction,yaw+fraction*delta);
            body->setKinematicTarget(next);
            if(fraction==1.f) { from=to; yaw=targetYaw; }
        }
    };
    // Indirect storage keeps shape userData valid when slot counts change.
    std::vector<std::unique_ptr<Actor>> slots;
    bool staged=false;

    void reset() {
        // A masked initial frame precedes px_reset. Keep its proxies detached
        // during the stock vehicle spawn and all neutral settle substeps.
        if(!staged) slots.clear();
        staged=false;
    }
    void update(PxPhysics& px,PxMaterial& mat,const PxShape& chassis,
                const float* rows,int count,bool initial,const PxVec3& origin,const float* heights=nullptr) {
        if(initial) slots.clear();
        staged=initial;
        slots.resize(count);
        for(int j=0;j<count;++j) {
            const auto* p=rows+10*j;
            auto& slot=slots[j];
            if(!supported(p[8])) {
                slot.reset();
                continue;
            }
            const auto kind=TRAFFIC_CAR+PxU32(p[8])-1;
            const float height=heights?heights[j]:0.f;
            if(!slot || slot->tag.word0!=kind || slot->halfLength!=p[6] || slot->halfWidth!=p[7] ||
               slot->capsuleHeight!=height) {
                auto fresh=std::make_unique<Actor>();
                fresh->create(px,mat,chassis,p,kind,PxU32(j),origin,height);
                slot=std::move(fresh);
            } else slot->target(p,origin);
        }
    }
    void advance(PxScene& scene,float fraction) {
        for(auto& slot:slots) if(slot) {
            if(!slot->body->getScene()) scene.addActor(*slot->body);
            slot->advance(fraction);
        }
    }
};
