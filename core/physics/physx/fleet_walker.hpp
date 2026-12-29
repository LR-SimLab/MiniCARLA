// Host for the UE4.26 default character floor routines. All queries run
// synchronously between fetchResults and the next simulate, in local cm.
// Ground detection never emits a vehicle collision or teleports to a BEV cell.
namespace carla426::walker {
using FVector=PxVec3;
constexpr float KINDA_SMALL_NUMBER=1.e-4f;
inline float xy2(const FVector& p){return p.x*p.x+p.y*p.y;}
struct FMath {
    static float Abs(float x){return PxAbs(x);}
    static float Square(float x){return x*x;}
    static float Max(float x,float y){return PxMax(x,y);}
    static float Min(float x,float y){return PxMin(x,y);}
    static float Clamp(float x,float lo,float hi){return PxClamp(x,lo,hi);}
};
struct FCollisionShape {
    struct {float Radius,HalfHeight;} Capsule;
    static FCollisionShape MakeCapsule(float r,float h){return {{r,h}};}
    bool IsNearlyZero()const{return Capsule.Radius<KINDA_SMALL_NUMBER;}
};
struct FHitResult {
    bool bBlockingHit=false,bStartPenetrating=false;
    float Time,PenetrationDepth=0.f,Distance=0.f;
    FVector Location{0.f},ImpactPoint{0.f},ImpactNormal{0.f},Normal{0.f};
    FVector TraceStart{0.f},TraceEnd{0.f};
    PxU32 kind=0,owner=0,face=0xffffffffu;
    explicit FHitResult(float t=1.f):Time(t){}
    bool IsValidBlockingHit() const {return bBlockingHit && !bStartPenetrating;}
    void Reset(float time,bool){*this=FHitResult(time);}
};
struct FFindFloorResult {
    bool bBlockingHit=false,bWalkableFloor=false,bLineTrace=false;
    float FloorDist=0.f,LineDist=0.f;
    FHitResult HitResult;
    void Clear(){*this=FFindFloorResult();}
    bool IsWalkableFloor() const{return bBlockingHit && bWalkableFloor;}
    float GetDistanceToFloor() const{return bLineTrace?LineDist:FloorDist;}
    void SetFromSweep(const FHitResult&,float,bool);
    void SetFromLineTrace(const FHitResult&,float,float,bool);
};
struct FStepDownResult {
    bool bComputedFloor=false;
    FFindFloorResult FloorResult;
};
struct Movement {
    PxScene& scene;
    FVector location;
    float radius,height;
    bool walking,blocked=false,penetrating=false;
    bool bJustTeleported=false,bForceNextFloorCheck=false;
    PxQuat componentRotation{PxIdentity};
    FFindFloorResult CurrentFloor;
    FHitResult firstObstacle;
    // Diagnostics are per invocation. Never feed a saved hit back into movement.
    FHitResult stepHit;
    FVector stepOld{0.f},stepBegin{0.f},stepGoal{0.f};
    float stepBase=0.f;
    int stepExit=0;
    bool stepTried=false;
    Movement(PxScene& s,FVector p,float r,float h,bool ground):
        scene(s),location(p),radius(r),height(h),walking(ground){}
    bool IsMovingOnGround() const {return walking;}
    void getSize(float& r,float& h) const {r=radius;h=height;}
    bool FloorSweepTest(FHitResult&,FVector,FVector,FCollisionShape,
                        const FVector* delta=nullptr,bool neverIgnore=false) const;
    bool lineTrace(FHitResult&,FVector,FVector) const;
    void SafeMoveUpdatedComponent(FVector,FHitResult&);
    bool MoveUpdatedComponent(FVector,FHitResult*,bool neverIgnore=false);
    bool encroached(FVector,float) const;
    bool resolveOverlap(const FHitResult&);
    bool CanStepUp(const FHitResult& hit) const {return hit.IsValidBlockingHit() && walking;}
    bool StepUp(const FVector&,const FVector&,const FHitResult&,FStepDownResult*);
    FVector ComputeSlideVector(const FVector&,float,const FVector&,const FHitResult&) const;
    float SlideAlongSurface(const FVector&,float,const FVector&,FHitResult&,bool);
    float baseSlide(const FVector&,float,const FVector&,FHitResult&,bool);
    void TwoWallAdjust(FVector&,const FHitResult&,const FVector&) const;
    void baseWall(FVector&,const FHitResult&,const FVector&) const;
    bool IsWalkable(const FHitResult&) const;
    bool IsWithinEdgeTolerance(const FVector&,const FVector&,float) const;
    void ComputeFloorDist(const FVector&,float,float,FFindFloorResult&,float,const FHitResult*) const;
    void FindFloor(const FVector&,FFindFloorResult&,bool,const FHitResult* =nullptr) const;
    bool IsValidLandingSpot(const FVector&,const FHitResult&) const;
    void AdjustFloorHeight();
    FVector NewFallVelocity(const FVector&,const FVector&,float) const;
    FVector ComputeGroundMovementDelta(const FVector&,const FHitResult&,bool) const;
    float GetSimulationTimeStep(float,int) const;
    void enable(FVector&);
    void fall(float,FVector&);
    void groundMove(const FVector&,FHitResult&,FStepDownResult*);
    void advance(float,FVector&,const FVector&);
};
#include "character.inl"

struct CapsuleQuery final : PxQueryFilterCallback {
    PxQueryFilterData data{PxQueryFlag::eSTATIC|PxQueryFlag::eDYNAMIC|PxQueryFlag::ePREFILTER};
    PxQueryHitType::Enum preFilter(const PxFilterData&,const PxShape* shape,
                                  const PxRigidActor*,PxHitFlags&) override {
        const PxFilterData component(0,walkerBlock,walkerTouch,0);
        const auto hit=spawn::query(component,shape->getQueryFilterData(),walkerChannel);
        return hit==spawn::ECollisionQueryHitType::Block?PxQueryHitType::eBLOCK:PxQueryHitType::eNONE;
    }
    PxQueryHitType::Enum postFilter(const PxFilterData&,const PxQueryHit& candidate) override {
        // Only blocking shapes pass the pre-filter. Initial blockers must
        // remain in the touch buffer until movement can rank the normals.
        const auto& hit=static_cast<const PxSweepHit&>(candidate);
        const auto type=sweepPostFilter(hit.hadInitialOverlap(),ECollisionQueryHitType::Block);
        return type==ECollisionQueryHitType::Block ? PxQueryHitType::eBLOCK :
            type==ECollisionQueryHitType::Touch ? PxQueryHitType::eTOUCH : PxQueryHitType::eNONE;
    }
};
struct ComponentHits final: PxSweepCallback {
    std::vector<PxSweepHit> initial;
    explicit ComponentHits(PxSweepHit* buffer,PxU32 n):PxSweepCallback(buffer,n){}
    PxAgain processTouches(const PxSweepHit* buffer,PxU32 count) override {
        initial.insert(initial.end(),buffer,buffer+count);
        return true;
    }
};
static void traceHit(FHitResult& dst,const PxLocationHit& src,FVector start,FVector end,float distance) {
    dst.TraceStart=start;
    dst.TraceEnd=end;
    dst.bBlockingHit=true;
    dst.bStartPenetrating=src.hadInitialOverlap();
    dst.Distance=dst.bStartPenetrating?0.f:src.distance;
    dst.Time=dst.Distance/distance;
    dst.Location=start+(end-start)*dst.Time;
    dst.ImpactPoint=(src.flags&PxHitFlag::ePOSITION) && src.position.isFinite()?src.position:start;
    const auto fallback=-horizontal::safeNormal(end-start);
    const auto normal=(src.flags&PxHitFlag::eNORMAL) && src.normal.isFinite()
        ?(dst.bStartPenetrating?src.normal:horizontal::safeNormal(src.normal)):fallback;
    dst.Normal=dst.ImpactNormal=normal.magnitudeSquared()>0.f?normal:fallback;
    const auto tag=shapeTag(src.shape);
    dst.kind=tag.word0;dst.owner=tag.word1;dst.face=src.faceIndex;
    if(dst.bStartPenetrating) dst.PenetrationDepth=PxAbs(src.distance);
}
static void capsuleHit(FHitResult& hit,const PxSweepHit& block,FVector start,FVector end,float length) {
    traceHit(hit,block,start,end,length);
    if(hit.bStartPenetrating) return;
    const auto d=end-start;
    switch(block.shape->getGeometryType()) {
    case PxGeometryType::eTRIANGLEMESH: hit.ImpactNormal=FindTriMeshOpposingNormal(block,d,hit.Normal);break;
    case PxGeometryType::eCONVEXMESH: hit.ImpactNormal=FindConvexMeshOpposingNormal(block,d,hit.Normal);break;
    case PxGeometryType::eBOX: hit.ImpactNormal=FindBoxOpposingNormal(block,d,hit.Normal);break;
    default: break;
    }
}
bool Movement::FloorSweepTest(FHitResult& hit,FVector start,FVector end,FCollisionShape shape,
                              const FVector* delta,bool neverIgnore) const {
    const auto d=end-start;
    const float length=d.magnitude();
    if(length<KINDA_SMALL_NUMBER) return false;
    const auto& c=shape.Capsule;
    const PxCapsuleGeometry capsule(c.Radius,PxMax(0.f,c.HalfHeight-c.Radius));
    // UWorld::ComponentSweepMulti composes the component and body setup
    // rotations. A floor query instead uses an identity FCollisionShape.
    const PxTransform pose(start,delta?rotation426::product(componentRotation,ShapeBasis):CapsuleRotator);
    CapsuleQuery filter;
    // SceneQuery.cpp GetHitFlags: FloorSweepTest is a single sweep.
    // The component movement path also requests the opposing face index.
    PxHitFlags flags=PxHitFlag::ePOSITION|PxHitFlag::eNORMAL|PxHitFlag::eDISTANCE|PxHitFlag::eMTD;
    if(!delta) {
        PxSweepBuffer hits;
        if(!scene.sweep(capsule,pose,d/length,length,hits,flags,filter.data,&filter) ||
           !hits.hasBlock) return false;
        capsuleHit(hit,hits.block,start,end,length);
        return true;
    }
    filter.data.flags|=PxQueryFlag::ePOSTFILTER;
    flags|=PxHitFlag::eFACE_INDEX;
    PxSweepHit scratch[8];
    ComponentHits hits(scratch,8);
    scene.sweep(capsule,pose,d/length,length,hits,flags,filter.data,&filter);
    if(hits.initial.empty() && !hits.hasBlock) return false;
    std::vector<FHitResult> candidates;
    candidates.reserve(hits.initial.size()+size_t(hits.hasBlock));
    const auto append=[&](const PxSweepHit& raw) {
        candidates.emplace_back();
        capsuleHit(candidates.back(),raw,start,end,length);
        PullBackHit(candidates.back(),start,end,length);
    };
    // Initial touches all have Time=0. A non-initial blocking hit is last.
    for(const auto& raw:hits.initial) append(raw);
    if(hits.hasBlock) append(hits.block);
    const auto chosen=selectMoveHit(candidates,*delta,neverIgnore);
    if(chosen<0) return false;
    hit=candidates[chosen];
    return true;
}
bool Movement::encroached(FVector position,float inflation) const {
    CapsuleQuery filter;
    PxOverlapBuffer overlaps;
    filter.data.flags|=PxQueryFlag::eANY_HIT;
    const PxCapsuleGeometry capsule(radius+inflation,(height+inflation)-(radius+inflation));
    return scene.overlap(capsule,PxTransform(position,rotation426::product(componentRotation,CapsuleRotator)),
                         overlaps,filter.data,&filter) && overlaps.hasBlock;
}
bool Movement::lineTrace(FHitResult& hit,FVector start,FVector end) const {
    const auto d=end-start;
    const float length=d.magnitude();
    if(length<KINDA_SMALL_NUMBER) return false;
    CapsuleQuery filter;
    PxRaycastBuffer hits;
    if(!scene.raycast(start,d/length,length,hits,PxHitFlag::eDEFAULT,filter.data,&filter) ||
       !hits.hasBlock) return false;
    traceHit(hit,hits.block,start,end,length);
    return true;
}
bool Movement::MoveUpdatedComponent(FVector delta,FHitResult* out,bool neverIgnore) {
    FHitResult temp;
    FHitResult& hit=out?*out:temp;
    hit.Reset(1.f,false);
    const auto start=location,end=start+delta;
    const auto dsq=(end-start).magnitudeSquared();
    const float minDistSq=FMath::Square(4.f*KINDA_SMALL_NUMBER);
    if(dsq<=minDistSq) return false;
    if(FloorSweepTest(hit,start,end,FCollisionShape::MakeCapsule(radius,height),&delta,neverIgnore)){
        if(hit.bStartPenetrating) penetrating=true;
        if(xy2(delta)>0.f && !firstObstacle.bBlockingHit) firstObstacle=hit;
        location=start+hit.Time*(end-start);
        if((location-start).magnitudeSquared()<=minDistSq){location=start;hit.Time=0.f;}
    } else location=end;
    return location!=start;
}
void Movement::SafeMoveUpdatedComponent(FVector delta,FHitResult& hit) {
    MoveUpdatedComponent(delta,&hit,true);
    if(hit.bStartPenetrating) {
        bJustTeleported|=resolveOverlap(hit);
        if(bJustTeleported) MoveUpdatedComponent(delta,&hit);
    }
}
void Movement::advance(float dt,FVector& velocity,const FVector& delta) {
    if(!walking) {
        fall(dt,velocity);
        return;
    }
    FindFloor(location,CurrentFloor,false);
    if(CurrentFloor.IsWalkableFloor() && xy2(delta)>0.f) {
        FHitResult hit;
        FStepDownResult step;
        groundMove(delta,hit,&step);
        if(step.bComputedFloor) CurrentFloor=step.FloorResult;
        else FindFloor(location,CurrentFloor,false);
    }
    walking=CurrentFloor.IsWalkableFloor();
    if(walking) AdjustFloorHeight();
}
} // namespace carla426::walker

// Input [xyz global m,radius cm,halfheight cm,direction xyz,command cm/s,
//        max walk cm/s,accel cm/s2,braking cm/s2,seconds,yaw deg].
// State [local xyz cm,vz cm/s,walking,origin cm x3,valid,vx vy cm/s,optional yaw deg].
// Output [xyz global m,vxyz m/s,blocked,overlap,floor cm,optional hit diagnostics].
API int px_fleet_character_result_size(){return 56;}
API int px_fleet_character_state_size(){return 12;}
// ActorTransformSetter publishes a WorldObserver transform at the next
// snapshot. Keep local centimetres for the eventual SetDefaultMovementMode.
// FCarlaActor::SetActorGlobalTransform -> SetActorRelativeTransform.
API int px_fleet_character_place(Batch* b,const float* p,int n,float* state,int ns,float* result,int nr) {
    if(!b || b->n!=1 || !p || !state || !result || n!=9 || ns!=12 || nr!=6) return -1;
    auto& w=b->worlds[0];
    if(!w.native() || !w.scene) return -2;
    for(int i=0;i<n;++i) if(!std::isfinite(p[i])) return -3;
    const auto origin=w.worldOrigin;
    const auto local=PxVec3(p[0],p[1],p[2])*100.f-origin;
    const auto old=PxVec3(p[6],p[7],p[8])*100.f-origin;
    rotation426::ComponentPose component;
    component.location=old;
    component.set(local,rotation426::quaternion(p[3],p[4],p[5]));
    const auto global=(component.location+origin)*.01f;
    if(!global.isFinite()) return -4;
    const auto r=component.RelativeRotationCache.CachedRotator;
    for(int i=0;i<3;++i) {
        state[i]=component.location[i];state[5+i]=origin[i];result[i]=global[i];
    }
    state[3]=state[4]=state[9]=state[10]=0.f;
    state[8]=-1.f;
    state[11]=r.Yaw;
    result[3]=r.Pitch;result[4]=r.Yaw;result[5]=r.Roll;
    return 0;
}
API int px_fleet_character_step(Batch* b,const float* p,int n,float* state,int ns,float* result,int nr) {
    if(!b || b->n!=1 || !p || !state || !result || n!=14 ||
       (ns!=11 && ns!=px_fleet_character_state_size()) ||
       (nr!=22 && nr!=px_fleet_character_result_size())) return -1;
    auto& w=b->worlds[0];
    if(!w.native() || !w.scene) return -2;
    for(int i=0;i<n;++i) if(!std::isfinite(p[i])) return -3;
    for(int i=0;i<ns;++i) if(!std::isfinite(state[i])) return -3;
    if(!(p[3]>0.f && p[4]>=p[3] && p[4]<200.f && p[8]>=0.f && p[9]>0.f &&
         p[10]>0.f && p[11]>=0.f && p[12]>0.f && p[12]<=.1f)) return -3;
    auto origin=w.worldOrigin;
    const auto start=state[8]==0.f ? PxVec3(p[0],p[1],p[2])*100.f-origin :
        PxVec3(state[0],state[1],state[2])+(PxVec3(state[5],state[6],state[7])-origin);
    PxVec3 v(0.f,0.f,state[3]);
    carla426::walker::Movement m(*w.scene,start,p[3],p[4],state[4]!=0.f);
    float yaw=p[13];
    if(ns>11) {
        if(state[8]) yaw=state[11];
        else {
            rotation426::ComponentPose component;
            component.set(start,rotation426::quaternion(0.f,p[13],0.f));
            yaw=component.RelativeRotationCache.CachedRotator.Yaw;
        }
    }
    m.componentRotation=rotation426::quaternion(0.f,yaw,0.f);
    // FWalkerActor::SetActorSimulatePhysics re-enters the default
    // movement mode once, before the next character tick.
    if(state[8]<=0.f) m.enable(v);
    PxVec3 acceleration(0.f);
    const auto delta=carla426::walker::inputDelta(PxVec3(state[9],state[10],0.f),
        PxVec3(p[5],p[6],p[7]),p[8],p[9],p[10],p[11],p[12],&acceleration);
    if(!delta.isFinite()) return -4;
    m.advance(p[12],v,delta);
    // PerformMovement runs PhysicsRotation after StartNewPhysics. The new
    // cached component yaw applies to sweeps starting with the next tick.
    if(ns>11) state[11]=carla426::walker::advancingYaw(yaw,acceleration,p[12]);
    const auto diff=(m.location-start)/p[12];
    const auto global=(m.location+origin)*.01f;
    if(!global.isFinite() || !diff.isFinite() || !v.isFinite()) return -4;
    state[0]=m.location.x;state[1]=m.location.y;state[2]=m.location.z;
    state[3]=v.z;state[4]=float(m.walking);
    state[5]=origin.x;state[6]=origin.y;state[7]=origin.z;state[8]=1.f;
    result[0]=global.x;result[1]=global.y;result[2]=global.z;
    state[9]=diff.x;state[10]=diff.y;
    result[3]=diff.x*.01f;result[4]=diff.y*.01f;result[5]=v.z*.01f;
    result[6]=float(m.blocked);result[7]=float(m.penetrating);result[8]=m.CurrentFloor.FloorDist;
    const auto& obstacle=m.firstObstacle;
    result[9]=float(obstacle.kind);result[10]=float(obstacle.owner);
    result[11]=obstacle.face==0xffffffffu?-1.f:float(obstacle.face);
    result[12]=obstacle.Time;
    for(int i=0;i<3;++i) {
        result[13+i]=obstacle.Normal[i];
        result[16+i]=obstacle.ImpactNormal[i];
        result[19+i]=obstacle.ImpactPoint[i]-start[i];
    }
    if(nr>22) {
        const auto& hit=m.stepHit;
        result[22]=float(m.stepExit);result[23]=float(m.stepTried);
        result[24]=float(hit.bBlockingHit);result[25]=float(hit.bStartPenetrating);
        result[26]=hit.face==0xffffffffu?-1.f:float(hit.face);
        result[27]=hit.Time;result[28]=hit.PenetrationDepth;
        result[29]=m.stepBase;
        result[30]=PxSqrt(carla426::walker::xy2(hit.Location-hit.ImpactPoint));
        result[31]=float(m.IsWalkable(hit));
        for(int i=0;i<3;++i) {
            result[32+i]=m.stepOld[i];result[35+i]=m.stepBegin[i];result[38+i]=m.stepGoal[i];
            result[41+i]=hit.Location[i];result[44+i]=hit.ImpactPoint[i];
            result[47+i]=hit.Normal[i];result[50+i]=hit.ImpactNormal[i];
            result[53+i]=start[i];
        }
    }
    return 0;
}
