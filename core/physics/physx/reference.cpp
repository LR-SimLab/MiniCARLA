// Coordinates in the SDK are (right, up, forward). CARLA returns (forward, right, up).
#include <PxPhysicsAPI.h>
#ifdef MINI_FLEET
#include <PxSpatialIndex.h>
#endif
#include <vehicle/PxVehicleUtil.h>
#include <algorithm>
#include <cmath>
#include <memory>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <deque>
#include <tuple>
#include <mutex>
#include <string>
#include <unordered_map>
#include <omp.h>
using namespace physx;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
#ifdef CARLA_LITE_STOCK_DESC
#include <immintrin.h>
#include "vehicle.inl"
#ifdef MINI_SPAWN_AUDIT
#include "audit_mass.inl"
#endif
API const char* px_carla_engine_revision() { return CARLA_UE_PHYSICS_COMMIT; }
#endif

namespace {
struct Wheel {
    float radius, brake, steer, damping, friction, latX, latY, longitudinal;
};
struct Params {
    float mass, length, width, height, wheelbase, track, comHeight, spring, damper;
    float compression, droop, drag, surface, maxRPM, inertia, full, engaged, disengaged;
    float shift, clutch, finalRatio, nGears, nTorque, nSteer;
    float gears[12][3], torque[8][2], steering[8][2];
    Wheel wheel[4];
    float front, wheelMOI, ix, iy, iz, frontSplit, steerRate, rolling, reduced;
    float autoBoxLatency, neutralSettle;
};
static_assert(sizeof(Params) == 135 * sizeof(float));

template<class T> T* check(T* value) {
    if (!value) throw std::runtime_error("PhysX allocation failed");
    return value;
}
// PhysX tolerance scale and Vehicle SDK basis are process-wide.
static bool useCentimetres=false, sdkStarted=false;
static PxTolerancesScale tolerances() {
    PxTolerancesScale scale;
    if(useCentimetres) { scale.length=100.f; scale.speed=1000.f; }
    return scale;
}
struct Runtime {
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    PxFoundation* foundation = check(PxCreateFoundation(PX_FOUNDATION_VERSION,allocator,errors));
    PxPhysics* px = check(PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,tolerances()));
    Runtime() {
#ifdef MINI_FLEET
        if (!PxInitExtensions(*px,nullptr)) throw std::runtime_error("PxInitExtensions");
#endif
        if (!PxInitVehicleSDK(*px)) throw std::runtime_error("PxInitVehicleSDK");
        if(useCentimetres) PxVehicleSetBasisVectors(PxVec3(0,0,1),PxVec3(1,0,0));
        else PxVehicleSetBasisVectors(PxVec3(0,1,0),PxVec3(0,0,1));
        sdkStarted=true;
        PxVehicleSetUpdateMode(PxVehicleUpdateMode::eVELOCITY_CHANGE);
    }
    ~Runtime() {
        PxCloseVehicleSDK();
#ifdef MINI_FLEET
        PxCloseExtensions();
#endif
        px->release();
        foundation->release();
    }
};

Runtime& sdk() {
    static Runtime runtime;
    return runtime;
}

PxVehicleDriveSimData4W drive_data(const Params& p) {
    PxVehicleDriveSimData4W d;
    PxVehicleEngineData engine;
    engine.mMaxOmega=p.maxRPM*PxPi/30;
    engine.mMOI=p.inertia;
    engine.mDampingRateFullThrottle=p.full;
    engine.mDampingRateZeroThrottleClutchEngaged=p.engaged;
    engine.mDampingRateZeroThrottleClutchDisengaged=p.disengaged;
    engine.mTorqueCurve.clear();
    engine.mPeakTorque=0;
    for (int i=0;i<p.nTorque;++i)
        engine.mPeakTorque=std::max(engine.mPeakTorque,p.torque[i][1]);
#ifdef MINI_FLEET
    carla426::EngineCurveInput curve{p.maxRPM,{}};
    for (int i=0;i<p.nTorque;++i) curve.keys[i]={p.torque[i][0],p.torque[i][1]};
    carla426::setupTorqueCurve(curve,int(p.nTorque),engine.mPeakTorque,engine);
#else
    for (int i=0;i<p.nTorque;++i)
        engine.mTorqueCurve.addPair(p.torque[i][0]/p.maxRPM,p.torque[i][1]/engine.mPeakTorque);
#endif
    d.setEngineData(engine);
    PxVehicleGearsData gears;
    gears.mFinalRatio=p.finalRatio;
    gears.mSwitchTime=p.shift;
    gears.mNbRatios=2+int(p.nGears);
    PxVehicleAutoBoxData box;
    box.setLatency(p.autoBoxLatency);
    for (int i=0;i<p.nGears;++i) {
        gears.mRatios[i+2]=p.gears[i][0];
        box.mUpRatios[i+2]=p.gears[i][1];
        box.mDownRatios[i+2]=p.gears[i][2];
    }
    d.setGearsData(gears);
    d.setAutoBoxData(box);
    PxVehicleClutchData clutch;
    clutch.mStrength=p.clutch;
    d.setClutchData(clutch);
    PxVehicleDifferential4WData diff;
    diff.mType=PxVehicleDifferential4WData::eDIFF_TYPE_LS_4WD;
    if(p.reduced) {
        diff.mFrontRearSplit=p.frontSplit;
        diff.mType=p.frontSplit==1 ? PxVehicleDifferential4WData::eDIFF_TYPE_OPEN_FRONTWD :
                   p.frontSplit==0 ? PxVehicleDifferential4WData::eDIFF_TYPE_OPEN_REARWD :
                                      PxVehicleDifferential4WData::eDIFF_TYPE_OPEN_4WD;
    }
    d.setDiffData(diff);
    PxVehicleAckermannGeometryData ack;
    ack.mAccuracy=1;
    ack.mAxleSeparation=p.wheelbase;
    ack.mFrontWidth=ack.mRearWidth=p.track;
    d.setAckermannGeometryData(ack);
    return d;
}

#include "contacts.hpp"
#ifdef MINI_FLEET
struct FleetTrace;
struct ModelWheel {
    float suspension[8], wheel[9], tire[10], travel[3], suspForce[3], tireForce[3], centre[3];
};
struct WheelBoneReference {
    PxVec3 pivot{0.f},scaledCenter{0.f};
    PxQuat bone{PxIdentity};
};
// Wire order is shared with fleet_models.py. No pointers or SDK object memory on disk.
struct ModelData {
    float mass,drag,width,height,nudge[3],com[3],contact,iterations[2],damping[2],maxAngular;
    float steering[4][2],engine[6],curveCount,curve[8][2];
    float nGears,gears[32],up[32],down[32],finalRatio,switchTime,clutch,mode[2];
    float diff[6],diffType,ack[4],load[4],substep[3],minSlip;
    ModelWheel wheels[4];
};
struct ModelAsset {
    ModelData data;
    PxFilterData sim,query,wheelQuery[4];
    std::vector<PxU8> stream;
    std::vector<PxU8> secondStream;
    // The SDK shapes and filters belong to one actor. Only verified cooked
    // meshes are shared with the pre-spawn component overlap query.
    std::shared_ptr<RoadGeometry> hulls[2];
    PxU8 keys[2][32]={};
    float boneSpheres[4][4]={};
    WheelBoneReference wheelBones[4];
    bool hasWheelBones=false;
    bool queryReady=false;
    float secondContact=0.f;
    PxVec3 movementInertiaScale{1.f};
    PxVec3 recordedInertia{0.f};
    PxVec3 recordedInvInertia{0.f};
    bool hasBodyExtra=false;
    // Keep the original two stream/hash slots unchanged. Only larger
    // single-body PhysicsAssets have additional, already decoded meshes.
    struct Hull {
        std::shared_ptr<RoadGeometry> geometry;
        float contact;
    };
    std::vector<Hull> additional;
    std::shared_ptr<RoadGeometry> bikeWheel;
    PxVec3 bikeExtents{0.f};
    carla426::InputRates inputRates;
    int hullCount() const {return secondStream.empty()?1:2+int(additional.size());}
    PxU32 trafficKind() const {return bikeWheel?TRAFFIC_BICYCLE:TRAFFIC_CAR;}
};
struct SceneProp {
    PxRigidDynamic* body=nullptr;
    PxD6Joint* joint=nullptr;
    PxFilterData tag;
    bool dynamic=false;
    ~SceneProp(){
        if(joint) joint->release();
        if(body) body->release();
    }
};
struct ParkedMesh {
    std::shared_ptr<RoadGeometry> simple,complex;
    PxRigidStatic* body=nullptr;
    PxFilterData tag;
    ~ParkedMesh(){if(body) body->release();}
};
// Only calibration survives UWheeledVehicleMovementComponent::OnDestroyPhysicsState.
// The SDK drive and its constraints belong to one physics registration.
struct PausedDrive {
    struct FreeWheels {
        void operator()(PxVehicleWheelsSimData* p) const {p->free();}
    };
    std::unique_ptr<PxVehicleWheelsSimData,FreeWheels> wheels;
    PxVehicleDriveSimData4W drive;
    PxTransform bone{PxIdentity};
    PxVec3 component{0.f};
    explicit PausedDrive(const PxVehicleDrive4W& source):
        wheels(check(PxVehicleWheelsSimData::allocate(4))),drive(source.mDriveSimData) {
        *wheels=source.mWheelsSimData;
    }
};
#endif
struct World {
    bool fleetMember=false;
    // LargeMapManager stores the world origin in UE centimetres. The public
    // CARLA API remains in global metres, even for a rebased PxScene.
    PxVec3 worldOrigin=PxVec3(0.f);
    bool spawned=false;
    bool native() const {return fleetMember || (contacts && contacts->nativeCM);}
#ifdef MINI_FLEET
    PxVec3 spawnOrigin=PxVec3(0.f);
    PxVec3 toRootTranslation=PxVec3(0.f);
    std::vector<std::unique_ptr<World>> fleet;
    std::vector<ModelAsset> models;
    std::shared_ptr<RoadGeometry> spawnWheel;
    std::shared_ptr<RoadGeometry> driveWheel;
    PxVec3 driveWheelExtents=PxVec3(0.f);
    PxMaterial* driveWheelMaterial=nullptr;
    std::unique_ptr<PxVehicleWheelsSimData,PausedDrive::FreeWheels> cloneSetup;
    PxVec3 spawnExtents=PxVec3(0.f);
    std::vector<std::unique_ptr<SceneProp>> sceneProps;
    std::unique_ptr<SceneProp> openDoor;
    std::vector<std::unique_ptr<ParkedMesh>> parkedMeshes;
    PxMaterial* defaultPhysical=nullptr;
    PxMaterial* bikeWheelMaterial=nullptr;
    int bikeRegistrationStart=0;
    bool hybridOff=false;
    std::unique_ptr<PausedDrive> paused;
    int modelId=0;
    int heroBoneModel=0;
    // Kinematic PhysicsAsset bones get the last completed wheel state at
    // TG_PrePhysics. Store this independently of the rigid actor and never
    // add kinematic bodies to the driving scene for component-only queries.
    struct WheelFrame {
        bool valid=false;
        PxVec3 location{0.f};
        PxQuat rotation{PxIdentity};
        carla426::WheelOffset offsets[4]{};
    } wheelFrame;
    void captureWheelFrame() {
        if(!native() || !body || !body->getScene()) return;
        wheelFrame.location=rootComponent.location;
        wheelFrame.rotation=rootRotation;
        if(car && !hybridOff) {
            for(PxU32 i=0;i<4;++i) {
                const carla426::WheelView view{*car,wheel_state,i};
                wheelFrame.offsets[i].read(&view);
            }
        }
        wheelFrame.valid=true;
    }
    void prePhysicsBones() {
        if(!heroBoneModel) return;
        captureWheelFrame();
        for(auto& v:fleet) if(v && v->joinAfter<0) v->captureWheelFrame();
    }
    PxVec3 movementInertiaScale{1.f};
    PxVec3 recordedInertia{0.f};
    PxVec3 recordedInvInertia{0.f};
#ifdef MINI_SPAWN_AUDIT
    // Read only. Preserve each boundary before the following setter overwrites
    // the local mass transform. Keep the solver's first two frames separately.
    struct BirthAudit {
        PxQuat poses[8]{};
        PxVec3 inverse{0.f};
        int steps=0;
        float drag[10][8]={};
    } birthAudit;
#endif
    void setupMovementMass() {
        carla426::vehicleMass(body,vehicleMass,movementInertiaScale);
#ifdef MINI_SPAWN_AUDIT
        if(!hybridOff) birthAudit.inverse=body->getMassSpaceInvInertiaTensor();
#endif
        // Runtime captures store the original binary32 inverse, not a
        // rounded kg m^2 display value. Only apply a final tensor when
        // the reconstructed principal inertia differs from the capture.
        if(!recordedInvInertia.isZero() &&
           body->getMassSpaceInvInertiaTensor()!=recordedInvInertia) {
            body->setMassSpaceInertiaTensor(recordedInertia);
            if(body->getMassSpaceInvInertiaTensor()!=recordedInvInertia)
                throw std::runtime_error("Cannot restore original vehicle inertia");
        }
    }
    float dragWidth=0,dragHeight=0;
    PxFilterData fleetTag;
    PxU32 actorId=0;
    float fleetControl[3]={};
    bool handbrake=false;
    float settleFrameSeconds=.01f;
    PxU32 controlGear=PxVehicleGearsData::eNEUTRAL;
    PxU32 manualTarget=PxVehicleGearsData::eGEARSRATIO_COUNT;
    void processGear() {
        // DefaultMovementComponent::ProcessControl (unchanged reverse state)
        // and UWheeledVehicleMovementComponent::SetTargetGear(..., true).
        // The next normal command restores automatic mode without forcing
        // another ratio or resetting the SDK's shift timers.
        auto& drive=car->mDriveDynData;
        const bool manual=manualTarget!=PxVehicleGearsData::eGEARSRATIO_COUNT;
        drive.setUseAutoGears(!manual);
        if(manual && drive.getTargetGear()!=manualTarget)
            drive.forceGearChange(manualTarget);
        controlGear=drive.getCurrentGear();
        manualTarget=PxVehicleGearsData::eGEARSRATIO_COUNT;
    }
    bool fleetStaged=false;
    bool awaitingScene=false;
    // Setup commands are one-shot, ordered by completed synchronous ticks.
    // A pending actor is detached from both simulation and vehicle queries.
    int joinAfter=-1,moveAfter=-1,brakeAfter=-1;
    PxVec3 setupLocation=PxVec3(0.f);
    void addStagedBody() {
        if(!awaitingScene || body->getScene())
            throw std::runtime_error("Invalid delayed vehicle creation");
        scene->addActor(*body);
        awaitingScene=false;
        joinAfter=-1;
    }
    void positionAfter(int completed) {
        if(moveAfter!=completed) return;
        moveAfter=-1;
        // FCarlaActor::SetActorGlobalLocation uses TeleportPhysics. Keep
        // wheel, engine, suspension and velocities accumulated before the move.
        body->setGlobalPose(PxTransform(setupLocation-worldOrigin,rootRotation));
    }
    void setupCommands(int completed) {
        for(auto& v:fleet) if(v && v->joinAfter<0) v->positionAfter(completed);
        positionAfter(completed);
        bool changed=false;
        for(auto& v:fleet) if(v && v->joinAfter==completed) {
            v->addStagedBody();
            changed=true;
        }
        if(changed) prepareManager();
    }
    std::vector<float> birthFrames;
    template<class T> struct Array : std::vector<T> {
        int Num() const {return int(this->size());}
        T* GetData() {return this->data();}
    };
    Array<World*> Vehicles;
    Array<PxVehicleWheels*> PRaycastVehicles;
    Array<PxVehicleWheelQueryResult> PRaycastVehiclesWheelsStates;
    Array<PxRaycastQueryResult> WheelRaycastQueryResults;
    Array<PxRaycastHit> fleetHits;
    PxBatchQuery* WheelRaycastBatchQuery=nullptr;
    carla426::MovementInput pending;
    carla426::InputRates inputRates;
    void prepareManager() {
        Vehicles.clear();
        PRaycastVehicles.clear();
        PRaycastVehiclesWheelsStates.clear();
        auto add=[&](World* v) {
            Vehicles.push_back(v);
            PRaycastVehicles.push_back(v->car);
            PRaycastVehiclesWheelsStates.push_back(v->wheel_report);
        };
        add(this);
        // A fixed-fleet trace is armed before reset. Register the immediate
        // participants now, without putting future bodies in the scene.
        for(auto& v:fleet) if(v && v->joinAfter<0 && !v->hybridOff) add(v.get());
        const auto n=PxU32(4*Vehicles.size());
        if(WheelRaycastQueryResults.size()>=n && WheelRaycastBatchQuery) return;
        if(WheelRaycastBatchQuery) WheelRaycastBatchQuery->release();
        WheelRaycastBatchQuery=nullptr;
        WheelRaycastQueryResults.resize(n);
        fleetHits.resize(n);
        PxBatchQueryDesc q(n,0,0);
        q.preFilterShader=groundFilter;
        q.queryMemory.userRaycastResultBuffer=WheelRaycastQueryResults.data();
        q.queryMemory.userRaycastTouchBuffer=fleetHits.data();
        q.queryMemory.raycastTouchBufferSize=n;
        WheelRaycastBatchQuery=check(scene->createBatchQuery(q));
    }
    void TickVehicle(float dt) {
        carla426::updateControls(car,cmSteer,dt,pending.SteeringInput,pending.ThrottleInput,pending.BrakeInput,
                                 pending.HandbrakeInput,&inputRates);
#ifdef MINI_SPAWN_AUDIT
        const float speed=car->computeForwardSpeed();
        const float resistance=carla426::auditAssembly>=5?
            carla426::precise::drag(speed,drag,dragWidth,dragHeight):
            carla426::modelDragCm(speed,drag,dragWidth,dragHeight);
        const PxVec3 direction=(carla426::auditAssembly==2 || carla426::auditAssembly==3)?
            rotation426::rotatePosition(rootRotation,PxVec3(1,0,0)):frameForward;
        if(birthAudit.steps<10) {
            const auto velocity=body->getLinearVelocity();
            auto* out=birthAudit.drag[birthAudit.steps++];
            out[0]=speed;out[1]=resistance;
            for(int i=0;i<3;++i){out[2+i]=direction[i];out[5+i]=velocity[i];}
        }
        if(resistance!=0) body->addForce(-direction*resistance);
#else
        const float resistance=carla426::modelDragCm(car->computeForwardSpeed(),drag,dragWidth,dragHeight);
        if(resistance!=0) body->addForce(-frameForward*resistance);
#endif
    }
#endif
    std::unique_ptr<ContactScene> contacts;
    PxDefaultCpuDispatcher* dispatcher=nullptr;
    PxScene* scene=nullptr;
    PxMaterial* material=nullptr;
    PxRigidStatic* plane=nullptr;
    PxRigidDynamic* body=nullptr;
    PxVehicleDrive4W* car=nullptr;
    PxVehicleDrivableSurfaceToTireFrictionPairs* friction=nullptr;
    PxBatchQuery* query=nullptr;
    PxRaycastQueryResult rays[4];
    PxRaycastHit hits[4];
    PxSweepQueryResult sweeps[4];
    PxSweepHit sweepHits[4];
    bool usesSweeps() const { return contacts && contacts->sweepWheels[0]; }
    const PxLocationHit* rawBlock(int j) const {
        if(usesSweeps()) return sweeps[j].hasBlock ? &sweeps[j].block : nullptr;
        return rays[j].hasBlock ? &rays[j].block : nullptr;
    }
    PxWheelQueryResult wheel_state[4];
    PxVehicleWheelQueryResult wheel_report{wheel_state,4};
    PxFixedSizeLookupTable<8> steer;
    float offset=0, drag=0, steerRate=0, rolling=0, neutralSettle=0;
    bool airborne=false;
    float spawnHeight=0, settleSeconds=0;
#ifdef CARLA_LITE_STOCK_DESC
    std::vector<float> settleSteps;
    int settlePerFrame=1;
    PxFixedSizeLookupTable<8> cmSteer;
    PxMassProperties chassisMass;
    PxVec3 frameForward{1,0,0};
    PxQuat toRoot{PxIdentity},rootRotation{PxIdentity};
    float spawnPitch=0.f,spawnRoll=0.f;
    float spawnYaw=0.f;
    bool explicitSpawnYaw=false;
    rotation426::ComponentPose rootComponent{};
    void syncRoot() {
        if(!native()) return;
#ifdef MINI_FLEET
        // A kinematic skeletal component owns the pose. Physics cannot
        // drive it back through the cached offset of a previous body.
        if(hybridOff) return;
#endif
        if(!body->getScene() || body->isSleeping())return;
        const auto pose=body->getGlobalPose();
        auto p=pose.p;
#ifdef MINI_FLEET
        p+=rotation426::rotatePosition(pose.q,toRootTranslation);
#endif
        rootComponent.sync(p,rotation426::product(pose.q,toRoot));
        rootRotation=rootComponent.rotation();
        frameForward=rotation426::forward(rootRotation);
    }
    float vehicleMass=0.f;
    void spawnNative(const float* pose);
#ifdef CARLA_LITE_TEST_SCENE_DESC
    void (*inspectBirth)(World&,int,void*)=nullptr;
    void* birthData=nullptr;
#endif
#endif
    // Batch owns all route samples; each world tracks a connected window.
    const float* route=nullptr;
    int routeCount=0, segment=0;
    PxVec3 sample(int i) const {
        const float* p=route+9*i;
        return PxVec3(p[1],p[2]-offset,p[0]);
    }
    PxVec3 updateGround(const PxVec3& position) {
        // Closest 3D point on the connected polyline. Avoid global XY lookups
        // at bridges and crossings. End tangents extend beyond the route.
        float best=PX_MAX_F32, fraction=0;
        const int start=std::max(0,segment-5), end=std::min(routeCount-2,segment+10);
        PxVec3 anchor(0);
        for(int i=start;i<=end;++i) {
            const PxVec3 a=sample(i), delta=sample(i+1)-a;
            const float len2=delta.magnitudeSquared();
            const float t=len2>1e-8f?PxClamp((position-a).dot(delta)/len2,0.f,1.f):0.f;
            const PxVec3 point=a+delta*t;
            const float d2=(position-point).magnitudeSquared();
            if(d2<best) { best=d2; segment=i; anchor=point; fraction=t; }
        }
        const float* p=route+9*segment;
        const float* next=p+9;
        const float dyaw=std::remainder(next[3]-p[3],2*PxPi);
        const float heading=p[3]+fraction*dyaw;
        float pitch=p[8]+fraction*(next[8]-p[8]);
        // Six-column custom routes may only supply height, with zero-padded pitch.
        if(p[8]==0 && next[8]==0 && next[2]!=p[2]) {
            const float horizontal=std::hypot(next[0]-p[0],next[1]-p[1]);
            if(horizontal>1e-4f) pitch=std::atan2(next[2]-p[2],horizontal);
        }
        const float sn=std::sin(pitch);
        const PxVec3 normal(-sn*std::sin(heading),std::cos(pitch),-sn*std::cos(heading));
        // Only the ground is repositioned. All vehicle motion comes from SDK
        // rigid-body integration and the following four suspension raycasts.
        auto ground=PxTransformFromPlaneEquation(PxPlane(anchor,normal));
        ground.p=anchor;
        plane->setGlobalPose(ground);
        return normal;
    }
    // PCM is immutable after scene creation. Move the same vehicle and road
    // plane only when changing between default and UE scene settings.
    bool ueSettings=false;
    void configureScene(PxPhysics& px,bool ue) {
        if(scene && ue==ueSettings) return;
        PxSceneDesc desc(px.getTolerancesScale());
#ifdef CARLA_LITE_STOCK_DESC
        static_assert(offsetof(PxSceneDesc,sceneQueryUpdateMode)==172 &&
                      offsetof(PxSceneDesc,maxBiasCoefficient)==196 &&
                      offsetof(PxSceneDesc,wakeCounterResetValue)==208 && sizeof(PxSceneDesc)==288,
                      "CARLA 0.9.15 Win64 scene layout mismatch");
#ifdef CARLA_LITE_TEST_SCENE_DESC
        CARLA_LITE_TEST_SCENE_DESC(desc);
#endif
#endif
        desc.gravity=PxVec3(0,ue?-9.80f:-9.81f,0);
#ifdef CARLA_LITE_STOCK_DESC
        if(ue) carla426::configure(desc);
#else
        if(ue) desc.flags.clear(PxSceneFlag::eENABLE_PCM);
#endif
        // Dispatch synchronously inside each OpenMP lane, with no nested thread pool.
        if(!dispatcher) dispatcher=check(PxDefaultCpuDispatcherCreate(0));
        desc.cpuDispatcher=dispatcher;
        desc.filterShader=contactFilter;
        auto* fresh=check(px.createScene(desc));
#ifdef CARLA_LITE_STOCK_DESC
        if(fresh->getSceneQueryUpdateMode()!=desc.sceneQueryUpdateMode ||
           fresh->getContactReportStreamBufferSize()!=desc.contactReportStreamBufferSize ||
           fresh->getCCDMaxPasses()!=desc.ccdMaxPasses ||
           fresh->getWakeCounterResetValue()!=desc.wakeCounterResetValue) {
            fresh->release();
            throw std::runtime_error("Unexpected CARLA PhysX scene configuration");
        }
#endif
        PxBatchQueryDesc q(4,4,0);
        q.postFilterShader=sweepBlock;
        q.queryMemory.userSweepResultBuffer=sweeps;
        q.queryMemory.userSweepTouchBuffer=sweepHits;
        q.queryMemory.sweepTouchBufferSize=4;
        q.preFilterShader=groundFilter;
        q.queryMemory.userRaycastResultBuffer=rays;
        q.queryMemory.userRaycastTouchBuffer=hits;
        q.queryMemory.raycastTouchBufferSize=4;
        auto* next=fresh->createBatchQuery(q);
        if(!next) {fresh->release();throw std::runtime_error("batch query");}
        if(scene) {
            query->release();
            scene->removeActor(*body);
            scene->removeActor(*plane);
            scene->release();
            fresh->addActor(*plane);
            fresh->addActor(*body);
        }
        scene=fresh;
        query=next;
        ueSettings=ue;
    }
    void init(PxPhysics& px,const Params& p) {
        configureScene(px,false);
        material=check(px.createMaterial(0.7f,0.7f,0));
        plane=check(PxCreatePlane(px,PxPlane(0,1,0,0),*material));
        scene->addActor(*plane);
#ifdef MINI_FLEET
        // All 33 chassis and the construction components resolve to CARLA's
        // DefaultPhysicalMaterial. Keep unexplored road materials separate.
        defaultPhysical=check(px.createMaterial(.7f,.7f,.3f));
        friction=check(PxVehicleDrivableSurfaceToTireFrictionPairs::allocate(4,2));
        const PxMaterial* mat[]={material,defaultPhysical};
        PxVehicleDrivableSurfaceType surface[]={{0},{1}};
        friction->setup(4,2,mat,surface);
#else
        friction=check(PxVehicleDrivableSurfaceToTireFrictionPairs::allocate(4,1));
        const PxMaterial* mat[]={material};
        PxVehicleDrivableSurfaceType surface[]={{0}};
        friction->setup(4,1,mat,surface);
#endif
        body=check(px.createRigidDynamic(PxTransform(PxIdentity)));
        auto* box=check(PxRigidActorExt::createExclusiveShape(*body,
            PxBoxGeometry(p.width/2,p.height/2,p.length/2),*material));
        box->setLocalPose(PxTransform(PxVec3(0,p.height/2+0.15f,0)));
        box->setFlag(PxShapeFlag::eSCENE_QUERY_SHAPE,false);
        body->setMass(p.mass);
        body->setMassSpaceInertiaTensor(PxVec3(p.height*p.height+p.length*p.length,
            p.width*p.width+p.length*p.length,p.height*p.height+p.width*p.width)*(p.mass/12));
        if(p.reduced) body->setMassSpaceInertiaTensor(PxVec3(p.iy,p.iz,p.ix));
        body->setCMassLocalPose(PxTransform(PxVec3(0,p.comHeight,0)));
        auto* w=check(PxVehicleWheelsSimData::allocate(4));
        for (int i=0;i<4;++i) {
            const auto& a=p.wheel[i];
            PxVehicleWheelData wheel;
            wheel.mRadius=a.radius;
            wheel.mMass=20;
            wheel.mWidth=0.22f;
            wheel.mMOI=p.wheelMOI>0 ? p.wheelMOI : wheel.mMass*a.radius*a.radius/2;
            wheel.mDampingRate=a.damping;
            wheel.mMaxSteer=a.steer*PxPi/180;
            wheel.mMaxBrakeTorque=a.brake;
            PxVehicleTireData tire;
            tire.mType=i;
            tire.mLatStiffX=a.latX;
            tire.mLatStiffY=a.latY;
            tire.mLongitudinalStiffnessPerUnitGravity=a.longitudinal;
            friction->setTypePairFriction(0,i,p.surface*a.friction);
#ifdef MINI_FLEET
            friction->setTypePairFriction(1,i,p.surface*a.friction);
#endif
            PxVehicleSuspensionData suspension;
            const float rear=p.wheelbase-p.front;
            suspension.mSprungMass=p.mass*(i<2 ? rear : p.front)/(2*p.wheelbase);
            suspension.mMaxCompression=p.compression;
            suspension.mMaxDroop=p.droop;
            suspension.mSpringStrength=p.spring;
            suspension.mSpringDamperRate=p.damper;
            w->setWheelData(i,wheel);
            w->setTireData(i,tire);
            w->setSuspensionData(i,suspension);
            w->setSuspTravelDirection(i,PxVec3(0,-1,0));
            PxVec3 center((i%2 ? 0.5f : -0.5f)*p.track,a.radius-p.comHeight,(i<2 ? p.front : -rear));
            w->setWheelCentreOffset(i,center);
            center.y=-0.3f;
            w->setSuspForceAppPointOffset(i,center);
            w->setTireForceAppPointOffset(i,center);
            w->setWheelShapeMapping(i,-1);
            w->setSceneQueryFilterData(i,PxFilterData(0,0,0,0));
        }
        car=check(PxVehicleDrive4W::allocate(4));
        car->setup(&px,body,*w,drive_data(p),0);
        w->free();
        scene->addActor(*body);
#ifdef CARLA_LITE_STOCK_DESC
        car->mWheelsDynData.setTireForceShaderFunction(carla426::PTireShader);
        for(int i=0;i<4;i++)
            car->mWheelsDynData.setTireForceShaderData(i,&car->mWheelsSimData.getTireData(i));
        for(int i=0;i<p.nSteer;++i) {
            steer.addPair(carla426::KmHToCmS(p.steering[i][0])/100.f,
                          carla426::FMath::Clamp(p.steering[i][1],0.f,1.f));
            cmSteer.addPair(carla426::KmHToCmS(p.steering[i][0]),
                          carla426::FMath::Clamp(p.steering[i][1],0.f,1.f));
        }
        drag=p.drag;
#else
        for(int i=0;i<p.nSteer;++i) steer.addPair(p.steering[i][0]/3.6f,p.steering[i][1]);
        steerRate=p.steerRate;
        rolling=p.rolling;
        drag=0.5f*1.225f*p.drag*p.width*p.height;
#endif
        neutralSettle=p.neutralSettle;
    }
    ~World() {
#ifdef MINI_FLEET
        openDoor.reset();
        if(WheelRaycastBatchQuery) WheelRaycastBatchQuery->release();
        parkedMeshes.clear();
        sceneProps.clear();
        fleet.clear();
#endif
        contacts.reset();
        if(query) query->release();
        if(car) car->free();
        if(body) body->release();
        if(fleetMember) return; // scene, materials and friction table belong to the host
        if(plane) plane->release();
        if(friction) friction->release();
#ifdef MINI_FLEET
        if(defaultPhysical) defaultPhysical->release();
        if(driveWheelMaterial) driveWheelMaterial->release();
        if(bikeWheelMaterial) bikeWheelMaterial->release();
#endif
        if(material) material->release();
        if(scene) scene->release();
        if(dispatcher) dispatcher->release();
    }
    void spawnGear() {
        car->mDriveDynData.forceGearChange(neutralSettle>0 ? PxVehicleGearsData::eNEUTRAL :
                                                           PxVehicleGearsData::eFIRST);
        car->mDriveDynData.setAutoBoxSwitchTime(settleSeconds>0?0.f:neutralSettle);
        car->mDriveDynData.setUseAutoGears(true);
#ifdef MINI_FLEET
        controlGear=car->mDriveDynData.getCurrentGear();
#endif
    }
    void reset(const float* pose,float slope) {
#ifdef MINI_FLEET
        if(!fleetStaged) {
            if(contacts) contacts->listeners.clear();
            fleet.clear();
        }
        sceneProps.clear();
        parkedMeshes.clear();
        fleetStaged=false;
        birthFrames.clear();
        pending={};
#endif
        offset=useCentimetres ? 0.f : pose[2];
        if(contacts) contacts->reset(offset);
        car->setToRestState();
        if(contacts) contacts->resetSweepWheels();
        segment=0;
#ifdef CARLA_LITE_STOCK_DESC
        if(native()) spawnNative(pose);
        else
#endif
        {
            const PxVec3 start(pose[1],0,pose[0]);
            if(route) {
                const auto normal=updateGround(start);
                const auto horizontal=PxVec3(std::sin(pose[3]),0,std::cos(pose[3]));
                slope=std::atan2(-normal.dot(horizontal),normal.y);
            }
            const auto rot=PxQuat(pose[3],PxVec3(0,1,0))*PxQuat(-slope,PxVec3(1,0,0));
            if(!route)
                plane->setGlobalPose(PxTransformFromPlaneEquation(PxPlane(start,rot.rotate(PxVec3(0,1,0)))));
            body->setGlobalPose(PxTransform(start+PxVec3(0,spawnHeight,0),rot));
        }
        spawnGear();
#ifdef MINI_FLEET
        if(!fleetMember && !fleet.empty()) {
            // Only the hero exists before the first ScenarioRunner request.
            // No future actor may occupy a broadphase handle or rigid ID.
            for(auto& v:fleet) if(v && v->awaitingScene && v->joinAfter<0) v->addStagedBody();
            prepareManager();
        }
#endif
        for(auto& w:wheel_state) w=PxWheelQueryResult();
        airborne=false;
        if(settleSeconds>0 && !fleetMember) {
            const float neutral[3]={};
#ifdef CARLA_LITE_STOCK_DESC
#ifdef CARLA_LITE_TEST_SCENE_DESC
            int birthStep=0;
            if(inspectBirth) inspectBirth(*this,birthStep,birthData);
#endif
            int inFrame=0;
#ifdef MINI_FLEET
            int completed=0;
#endif
            for(float h:settleSteps) {
#ifdef MINI_FLEET
                // A parked actor can receive apply_control before the first
                // setup tick. UE interpolates once per frame, not per substep.
                if(!inFrame) {
                    setupCommands(completed);
                    prePhysicsBones();
                    for(auto& v:fleet) if(v && v->joinAfter<0 && !v->hybridOff) {
                        const bool hand=v->handbrake && v->brakeAfter<=completed;
                        if(v->manualTarget!=PxVehicleGearsData::eGEARSRATIO_COUNT ||
                           !v->car->mDriveDynData.getUseAutoGears()) {
                            v->processGear();
                            v->pending.PreTick(settleFrameSeconds,v->fleetControl,hand,&v->inputRates);
                        } else if(hand) v->pending.PreTick(settleFrameSeconds,neutral,true,&v->inputRates);
                    }
                }
#endif
                tick(neutral,h,true);
                if(++inFrame==settlePerFrame) {
                    syncRoot();
#ifdef MINI_FLEET
                    ++completed;
                    for(auto& v:fleet) if(v && v->joinAfter<0) v->syncRoot();
                    if(!fleet.empty()) {
                        auto append=[&](const World* a) {
                            const auto offset=birthFrames.size();
                            birthFrames.resize(offset+8,0.f);
                            if(!a || a->joinAfter>=0) return;
                            a->read(birthFrames.data()+offset);
                            birthFrames[offset+7]=a->body->getLinearVelocity().z*.01f;
                        };
                        append(this);
                        for(auto& v:fleet) append(v.get());
                    }
#endif
                    inFrame=0;
                }
#ifdef CARLA_LITE_TEST_SCENE_DESC
                if(inspectBirth) inspectBirth(*this,++birthStep,birthData);
#endif
            }
#else
            const int ticks=int(std::lround(settleSeconds/.01f));
            for(int j=0;j<ticks;++j) tick(neutral,.01f);
#endif
            contacts->beginFrame();
        }
    }
    void tick(const float* a,float h,bool neutralBirth=false) {
#ifdef MINI_FLEET
        if(!fleet.empty()) {
            contacts->prepareRays(plane->getGlobalPose());
            if(trace) traceBefore();
            stockFleetUpdate(*this,h);
            if(trace) traceRestore();
            std::copy_n(WheelRaycastQueryResults.data(),4,rays);
            for(auto* v:Vehicles)
                v->airborne=!v->body->isSleeping() && PxVehicleIsInAir(v->wheel_report);
            scene->simulate(h);
            scene->fetchResults(true);
            if(trace) traceAfter(h);
            return;
        }
#endif
        PxVehicleWheels* vehicles[]={car};
        if(route && !(contacts && contacts->groundDisabled)) updateGround(body->getGlobalPose().p);
        if(contacts) contacts->prepareRays(plane->getGlobalPose());
        if(usesSweeps()) PxVehicleSuspensionSweeps(query,1,vehicles,4,sweeps,1);
        else PxVehicleSuspensionRaycasts(query,1,vehicles,4,rays);
#ifdef CARLA_LITE_STOCK_DESC
        const bool cm=native();
#ifdef MINI_FLEET
        if(cm) carla426::updateControls(car,cmSteer,h,pending.SteeringInput,pending.ThrottleInput,pending.BrakeInput);
        else
#endif
        carla426::updateControls(car,cm?cmSteer:steer,h,a[0],a[1],a[2]);
        const auto forward=cm?frameForward:body->getGlobalPose().q.rotate(PxVec3(0,0,1));
        const auto speed=car->computeForwardSpeed();
        const auto resistance=cm?carla426::dragCm(speed,drag):carla426::dragForceN(speed,drag);
        if(resistance!=0) body->addForce(-forward*resistance);
#else
        const PxVehiclePadSmoothingData smooth={{6,6,6,steerRate,steerRate},{10,10,10,5,5}};
        PxVehicleDrive4WRawInputData input;
        input.setAnalogSteer(a[0]);
        input.setAnalogAccel(a[1]);
        input.setAnalogBrake(a[2]);
        PxVehicleDrive4WSmoothAnalogRawInputsAndSetAnalogInputs(smooth,steer,input,h,ueSettings?false:airborne,*car);
        const PxVec3 v=body->getLinearVelocity();
        const auto forward=body->getGlobalPose().q.rotate(PxVec3(0,0,1));
        const float u=v.dot(forward);
        if(std::abs(u)>0.01f) body->addForce(forward*(-drag*u*std::abs(u)));
        if(rolling>0 && !airborne && std::abs(u)>0.01f) {
            const auto resistance=std::min(9.81f*rolling,std::abs(u)/h);
            body->addForce(forward*(-std::copysign(resistance,u)*body->getMass()));
        }
#endif
#ifdef MINI_FLEET
        if(trace) traceBefore();
#endif
        PxVehicleUpdates(h,scene->getGravity(),*friction,1,vehicles,&wheel_report);
#ifdef MINI_FLEET
        if(trace) traceRestore();
#endif
        if(contacts) contacts->poseWheels(wheel_state);
        airborne=!body->isSleeping() && PxVehicleIsInAir(wheel_report);
        scene->simulate(h);
        scene->fetchResults(true);
#ifdef MINI_FLEET
        if(trace) traceAfter(h);
#endif
    }
    void read(float* s) const {
        auto t=body->getGlobalPose();
        if(native()) {
            const auto v=body->getLinearVelocity();
#ifdef MINI_FLEET
            // USkeletalMeshComponent::GetComponentTransformFromBodyInstance
            // returns TransformToRoot * BodyTransform. A teleported kinematic
            // actor is authored by the TM and has no rigid-to-component sync.
            if(hybridOff && paused) t.p=paused->component;
            else if(spawned) t.p=rootComponent.location;
#endif
            const auto global=t.p+worldOrigin;
            s[0]=global.x*.01f; s[1]=global.y*.01f; s[2]=global.z*.01f;
#ifdef CARLA_LITE_STOCK_DESC
            s[3]=float(double(rotation426::yaw(rootRotation))*(3.14159265358979323846/180.0));
#endif
            s[4]=v.x*.01f; s[5]=v.y*.01f;
#ifdef MINI_FLEET
            s[6]=rotation426::observerYawRate(body->getAngularVelocity().z);
#else
            const float yawDeg=body->getAngularVelocity().z*(180.f/PxPi);
            s[6]=float(double(yawDeg)*(3.14159265358979323846/180.0));
#endif
            return;
        }
        auto f=t.q.rotate(PxVec3(0,0,1));
        auto v=body->getLinearVelocity();
        s[0]=t.p.z; s[1]=t.p.x; s[2]=t.p.y+offset; s[3]=std::atan2(f.x,f.z);
        s[4]=v.z; s[5]=v.x; s[6]=body->getAngularVelocity().y;
    }
#ifdef MINI_FLEET
    std::shared_ptr<FleetTrace> trace;
    void traceBefore();
    void traceRestore();
    void traceAfter(float dt);
#endif
};
struct Batch {
    int n,threads,steps;
    float frameSeconds;
    std::vector<float> durations;
    std::vector<float> samples, suspensionHistory;
    void clearHistory(int i) {
        auto* start=suspensionHistory.data()+i*steps*36;
        std::fill(start,start+steps*36,0.f);
        for(int j=1;j<steps*36;j+=9) start[j]=-1;
    }
    std::unique_ptr<World[]> worlds;
    Batch(int n,int threads,int steps,float dt,const Params& p):
        n(n),threads(threads),steps(steps),frameSeconds(dt),durations(steps,dt/steps),suspensionHistory(size_t(n)*steps*36),worlds(new World[n]) {
#ifdef CARLA_LITE_STOCK_DESC
        carla426::PhysicsFrame frame(dt);
        // Preserve explicitly requested non-UE step counts for SDK diagnostics.
        if(frame.NumSubsteps==PxU32(steps) && frame.DeltaSeconds==dt)
            for(auto& duration:durations) duration=frame.next();
#endif
        auto& runtime=sdk();
        for(int i=0;i<n;i++) worlds[i].init(*runtime.px,p);
    }
};
}
API int px_abi_size() { return sizeof(Params); }
API Batch* px_create(int n,int threads,int steps,float dt,const Params* p) {
    try { return new Batch(n,threads,steps,dt,*p); } catch (...) {return nullptr;}
}
API void px_destroy(Batch* b) { delete b; }
#include "calibration.hpp"
#ifdef CARLA_LITE_STOCK_DESC
#include "ue_scene.hpp"
#ifdef MINI_FLEET
#include "fleet_wheels.hpp"
#include "fleet.hpp"
#include "fleet_rates.hpp"
#include "fleet_hybrid.hpp"
#include "fleet_assets.hpp"
#include "fleet_parked.hpp"
#include "fleet_spawn.hpp"
#include "fleet_signals.hpp"
#include "walker_input.hpp"
#include "fleet_walker.hpp"
#include "fleet_props.hpp"
#include "fleet_doors.hpp"
#include "fleet_trace.inl"
#endif
#endif
API int px_vehicle_iterations(Batch* b,int low,int high) {
    if(!b || low<1 || high<1 || low>64 || high>64) return -1;
    for(int i=0;i<b->n;++i)
        b->worlds[i].car->mWheelsSimData.setSubStepCount(5.f,PxU32(low),PxU32(high));
    return 0;
}
static int installContactScene(Batch* b,const float* solids,int ns,const float* curbs,int nc,int wheels,
                               const float* roads,int nr,const float* clip,bool ue) {
    auto clear=[&](){
#ifdef MINI_FLEET
        for(int i=0;i<b->n;++i) {
            b->worlds[i].sceneProps.clear();
            b->worlds[i].parkedMeshes.clear();
            b->worlds[i].fleet.clear();
        }
#endif
        for(int i=0;i<b->n;++i) {
            auto& w=b->worlds[i];
            w.contacts.reset();
            w.spawnHeight=w.settleSeconds=0;
            b->clearHistory(i);
            for(auto& q:w.wheel_state) q=PxWheelQueryResult();
        }
    };
    clear();
    try {
        auto& runtime=sdk();
        for(int i=0;i<b->n;++i) {
            auto& w=b->worlds[i];
            w.configureScene(*runtime.px,ue);
            if(wheels<0) continue;
            w.contacts=std::make_unique<ContactScene>(*w.scene,*w.body,*w.car);
            w.contacts->ue=ue;
            w.contacts->install(*runtime.px,*runtime.foundation,*w.plane,*w.material,
                                solids,ns,curbs,nc,wheels!=0,w.offset,roads,nr,clip);
        }
        return 0;
    } catch(...) {clear();return -1;}
}
API int px_contact_scene(Batch* b,const float* solids,int ns,const float* curbs,int nc,int wheels,
                         const float* roads,int nr,const float* clip) {
    return installContactScene(b,solids,ns,curbs,nc,wheels,roads,nr,clip,false);
}
namespace {
int cookGeometry(CookedGeometry& out,Runtime& rt,const float* vertices,int nv,const int* triangles,int nt,
                 const float* hullPoints,const int* hullSizes,int nh,PxU8* stream,int bytes,bool tilesOnly) {
    // The (x,y,z)->(y,z,x) permutation has positive determinant. Preserve
    // the source winding, including downward-facing and vertical triangles.
    out.anchor=PxVec3(vertices[1],vertices[2],vertices[0]);
    std::vector<PxVec3> points;
    points.reserve(tilesOnly?0:nv);
    for(int i=0;!tilesOnly && i<nv;++i) {
        const float* p=vertices+size_t(i)*3;
        points.push_back(PxVec3(p[1],p[2],p[0])-out.anchor);
    }
    PxTriangleMeshDesc desc;
    desc.points.data=points.data();
    desc.points.stride=sizeof(PxVec3);
    desc.points.count=nv;
    desc.triangles.data=triangles;
    desc.triangles.stride=3*sizeof(PxU32);
    desc.triangles.count=nt;
    PxCookingParams params(rt.px->getTolerancesScale());
    params.suppressTriangleMeshRemapTable=false;
    params.meshPreprocessParams|=PxMeshPreprocessingFlag::eDISABLE_CLEAN_MESH;
    auto releaseCooking=[](PxCooking* p){p->release();};
    std::unique_ptr<PxCooking,decltype(releaseCooking)> cooking(
        check(PxCreateCooking(PX_PHYSICS_VERSION,*rt.foundation,params)),releaseCooking);
    if(!tilesOnly) {
        out.mesh.reset(check(cooking->createTriangleMesh(desc,rt.px->getPhysicsInsertionCallback())));
        if(out.mesh->getNbTriangles()!=PxU32(nt) || !out.mesh->getTrianglesRemap()) return -1;
    }
    if(stream) {
        PxDefaultMemoryInputData input(stream,bytes);
        out.vehicle.reset(check(rt.px->createConvexMesh(input)));
        if(input.tell()!=PxU32(bytes)) return -2;
    }
    out.hulls.reserve(nh);
    out.hullAnchors.reserve(nh);
    for(int j=0;j<nh;++j) {
        const int count=hullSizes[j];
        const PxVec3 first(hullPoints[1],hullPoints[2],hullPoints[0]);
        out.hullAnchors.push_back(first);
        points.clear();
        for(int k=0;k<count;++k,hullPoints+=3)
            points.push_back(PxVec3(hullPoints[1],hullPoints[2],hullPoints[0])-first);
        PxConvexMeshDesc hull;
        hull.points.data=points.data();
        hull.points.stride=sizeof(PxVec3);
        hull.points.count=count;
        hull.flags=PxConvexFlag::eCOMPUTE_CONVEX;
        out.hulls.emplace_back(check(cooking->createConvexMesh(hull,rt.px->getPhysicsInsertionCallback())));
    }
    return 0;
}
}

static int installMesh(Batch* b,const float* vertices,int nv,const int* triangles,int nt,
                      int wheels,int doubleSided,const float* clip,
                      const float* solids,int ns,const float* curbs,int nc,
                      const float* hullPoints,const int* hullSizes,int nh,
                      PxU8* stream,int bytes,const float* chassis,int ue,bool queryOnly,
                      const PxU8* verifiedHash=nullptr) {
    // Some B2D corridors have only original NXS tiles. Install the chassis
    // first, then attach all native streams via px_ue_tile without duplicating
    // a triangle or cooking a placeholder surface.
    bool tilesOnly=false;
#ifdef CARLA_LITE_STOCK_DESC
    tilesOnly=nt==0 && ue && !queryOnly && !clip && stream && bytes>0 && !wheels;
#endif
    if(!b || !vertices || nv<3 || nt>=(1<<24) || (!tilesOnly && (!triangles || nt<1))) return -1;
    try {
        auto& rt=sdk();
        if(nh<0 || (nh && (!hullPoints || !hullSizes)) || (stream && (bytes<1 || !chassis))) return -1;
        for(int i=0;i<nt*3;++i) if(triangles[i]<0 || triangles[i]>=nv) return -1;
        for(int j=0;j<nh;++j) if(hullSizes[j]<4) return -1;

        // The Python loader hashes the actual validated contiguous buffers, including
        // hull boundaries. The cooking flags are fixed above and the SDK cannot change
        // its tolerances during its lifetime. Never share a shape or a mutable actor.
        static std::mutex mutex;
        static std::unordered_map<std::string,std::weak_ptr<const CookedGeometry>> cache;
        std::shared_ptr<const CookedGeometry> geometry;
        int reused=0;
        {
            std::unique_lock<std::mutex> lock(mutex,std::defer_lock);
            std::string key;
            if(verifiedHash) {
                const int spec[]={nv,nt,nh,bytes,ue,wheels,doubleSided,queryOnly,tilesOnly,useCentimetres};
                key.assign(reinterpret_cast<const char*>(verifiedHash),32);
                key.append(reinterpret_cast<const char*>(spec),sizeof(spec));
                lock.lock();
                auto it=cache.find(key);
                if(it!=cache.end()) geometry=it->second.lock();
            }
            if(geometry) {
                reused=geometry->count();
            } else {
                auto built=std::make_shared<CookedGeometry>();
                int rc=cookGeometry(*built,rt,vertices,nv,triangles,nt,hullPoints,hullSizes,nh,stream,bytes,tilesOnly);
                if(rc) return rc;
                geometry=std::move(built);
                if(verifiedHash) {
                    if(cache.size()>=512) for(auto it=cache.begin();it!=cache.end();) {
                        if(it->second.expired()) it=cache.erase(it);
                        else ++it;
                    }
                    cache[key]=geometry;
                }
            }
        }
        auto& g=*geometry;
        if(queryOnly) {
            for(int i=0;i<b->n;++i) {
                auto& w=b->worlds[i];
                if(!w.contacts || (!w.contacts->terrain && !w.contacts->nativeTilesOnly) || w.contacts->queryMesh) return -1;
                if(verifiedHash) w.contacts->cookedQuery=geometry;
                w.contacts->attachMesh(*rt.px,*w.material,*g.mesh,g.anchor,doubleSided!=0,true);
            }
            return reused;
        }
        if(installContactScene(b,solids,ns,curbs,nc,wheels,nullptr,0,clip,ue!=0)) return -1;
        for(int i=0;i<b->n;++i) {
            auto& w=b->worlds[i];
            w.contacts->nativeTilesOnly=tilesOnly;
            if(verifiedHash) w.contacts->cooked=geometry;
            if(g.mesh) w.contacts->attachMesh(*rt.px,*w.material,*g.mesh,g.anchor,doubleSided!=0);
            for(int j=0;j<nh;++j)
                w.contacts->attachHull(*rt.px,*w.material,*g.hulls[j],g.hullAnchors[j],j);
            if(g.vehicle) w.contacts->attachVehicle(*w.material,*g.vehicle,chassis);
        }
        return reused;
    } catch(...) {
        px_contact_scene(b,nullptr,0,nullptr,0,-1,nullptr,0,nullptr);
        return -1;
    }
}
// The legacy entry points still return zero on success. The keyed variants
// return the number of SDK meshes reused from a live registration, or <0.
API int px_mesh_scene_shared(Batch* b,const float* vertices,int nv,const int* triangles,int nt,
                      int wheels,int doubleSided,const float* clip,
                      const float* solids,int ns,const float* curbs,int nc,
                      const float* hullPoints,const int* hullSizes,int nh,
                      PxU8* stream,int bytes,const float* chassis,int ue,const PxU8* hash,int length) {
    if(!hash || length!=32) return -1;
    return installMesh(b,vertices,nv,triangles,nt,wheels,doubleSided,clip,solids,ns,curbs,nc,
                       hullPoints,hullSizes,nh,stream,bytes,chassis,ue,false,hash);
}
API int px_query_mesh_shared(Batch* b,const float* vertices,int nv,const int* triangles,int nt,
                             const PxU8* hash,int length) {
    if(!hash || length!=32) return -1;
    return installMesh(b,vertices,nv,triangles,nt,0,0,nullptr,nullptr,0,nullptr,0,
                       nullptr,nullptr,0,nullptr,0,nullptr,1,true,hash);
}
API int px_mesh_scene_ex(Batch* b,const float* vertices,int nv,const int* triangles,int nt,
                      int wheels,int doubleSided,const float* clip,
                      const float* solids,int ns,const float* curbs,int nc,
                      const float* hullPoints,const int* hullSizes,int nh,
                      PxU8* stream,int bytes,const float* chassis,int ue) {
    return installMesh(b,vertices,nv,triangles,nt,wheels,doubleSided,clip,solids,ns,curbs,nc,
                       hullPoints,hullSizes,nh,stream,bytes,chassis,ue,false);
}
API int px_disable_ground(Batch* b) {
    if(!b) return -1;
    for(int i=0;i<b->n;++i) {
        auto* c=b->worlds[i].contacts.get();
        if(!c || (!c->terrain && !c->nativeTilesOnly) || !c->ground || c->maskGround) return -1;
    }
    for(int i=0;i<b->n;++i) b->worlds[i].contacts->disableGround();
    return 0;
}
API int px_spawn_settle(Batch* b,float height,float time) {
    if(!b || !(height>=0 && height<=5 && time>0 && time<=5)) return -1;
    for(int i=0;i<b->n;++i) if(!b->worlds[i].contacts) return -1;
    for(int i=0;i<b->n;++i) {
        b->worlds[i].spawnHeight=height;
        b->worlds[i].settleSeconds=time;
#ifdef CARLA_LITE_STOCK_DESC
        b->worlds[i].settleSteps.assign(int(std::lround(time/.01f)),.01f);
#ifdef MINI_FLEET
        b->worlds[i].settleFrameSeconds=.01f;
        b->worlds[i].settlePerFrame=1;
#endif
#endif
    }
    return 0;
}
#ifdef CARLA_LITE_STOCK_DESC
API int px_ue_filters(Batch* b,const PxU32* words,int count) {
    if(!b || !words || count!=36) return -1;
    try {
        for(int i=0;i<b->n;++i) {
            if(!b->worlds[i].contacts) return -1;
            b->worlds[i].contacts->applyFilters(words);
        }
        return 0;
    } catch(...) {return -1;}
}
API int px_spawn_frames(Batch* b,float height,int ticks,float dt) {
    if(!b || ticks<1 || ticks>500 || !(height>=0 && height<=5 && dt>0 && ticks*dt<=5)) return -1;
    carla426::PhysicsFrame frame(dt);
    if(frame.DeltaSeconds!=dt) return -1;
    for(int i=0;i<b->n;++i) if(!b->worlds[i].contacts) return -1;
    try {
        std::vector<float> steps;
        for(int j=0;j<ticks;++j) {
            auto current=frame;
            for(PxU32 k=0;k<frame.NumSubsteps;++k) steps.push_back(current.next());
        }
        for(int i=0;i<b->n;++i) {
            auto& w=b->worlds[i];
            w.settleSteps=steps;
            w.settlePerFrame=int(frame.NumSubsteps);
#ifdef MINI_FLEET
            w.settleFrameSeconds=frame.DeltaSeconds;
#endif
            w.spawnHeight=height;
            w.settleSeconds=ticks*dt;
        }
        return 0;
    } catch(...) {return -1;}
}
API void px_step_durations(Batch* b,float* out) {
    std::copy(b->durations.begin(),b->durations.end(),out);
}
#endif
API int px_query_mesh(Batch* b,const float* vertices,int nv,const int* triangles,int nt) {
    return installMesh(b,vertices,nv,triangles,nt,0,0,nullptr,nullptr,0,nullptr,0,
                       nullptr,nullptr,0,nullptr,0,nullptr,1,true);
}
API int px_mesh_scene(Batch* b,const float* vertices,int nv,const int* triangles,int nt,
                      int wheels,int doubleSided,const float* clip) {
    return px_mesh_scene_ex(b,vertices,nv,triangles,nt,wheels,doubleSided,clip,
                            nullptr,0,nullptr,0,nullptr,nullptr,0,nullptr,0,nullptr,0);
}
// Read one trusted Wheel_Shape CVXM. In both pinned Vehicle SDK versions
// PxVehicleWheels4SuspensionSweeps overwrites convex scale and consumes the
// wheel pose directly. Bake the UE->SDK basis and SI scale into vertices.
API int px_sweep_wheels(Batch* b,PxU8* stream,int bytes) {
    if(!stream || bytes<128) return -1;
    for(int i=0;i<b->n;++i) {
        auto& c=b->worlds[i].contacts;
        if(!c || c->tires[0] || c->sweepWheels[0]) return -1;
    }
    try {
        auto& rt=sdk();
        PxDefaultMemoryInputData input(stream,bytes);
        auto release=[](PxConvexMesh* p){p->release();};
        using Convex=std::unique_ptr<PxConvexMesh,decltype(release)>;
        Convex source(check(rt.px->createConvexMesh(input)),release);
        if(input.tell()!=PxU32(bytes)) return -1;
        std::vector<PxVec3> vertices;
        for(PxU32 j=0;j<source->getNbVertices();++j) {
            const auto& v=source->getVertices()[j];
            vertices.emplace_back(v.y*(.23f/24.f),v.z*(.355f/32.f),v.x*(.355f/32.f));
        }
        PxConvexMeshDesc d;
        d.points.data=vertices.data();
        d.points.count=PxU32(vertices.size());
        d.points.stride=sizeof(PxVec3);
        d.flags=PxConvexFlag::eCOMPUTE_CONVEX;
        auto freeCooking=[](PxCooking* c){c->release();};
        std::unique_ptr<PxCooking,decltype(freeCooking)> cooking(
            check(PxCreateCooking(PX_PHYSICS_VERSION,*rt.foundation,PxCookingParams(rt.px->getTolerancesScale()))),
            freeCooking);
        Convex wheel(check(cooking->createConvexMesh(d,rt.px->getPhysicsInsertionCallback())),release);
        for(int i=0;i<b->n;++i) {
            auto& w=b->worlds[i];
            w.contacts->attachSweepWheels(*w.material,*wheel);
        }
        return 0;
    } catch(...) {
        px_contact_scene(b,nullptr,0,nullptr,0,-1,nullptr,0,nullptr);
        return -1;
    }
}
API int px_contact_events(Batch* b,int index,float* out,int capacity) {
    if(index<0 || index>=b->n) return -1;
    const auto& c=b->worlds[index].contacts;
    if(!c) return 0;
    if(c->overflow) return -1;
    int size=int(c->events.size());
    if(out && size>0 && size<=capacity)
        std::memcpy(out,c->events.data(),size*sizeof(ContactScene::Event));
    return size;
}
#ifdef MINI_COLLISION
// Test a pending ScenarioRunner vehicle against the live ego convex shape
// and the active traffic bodies before assigning a slot. This is independent
// of the sensor, suspension raycasts and the post-solver notification path.
API int px_vehicle_spawn_blocker(Batch* b,const float* p) {
    if(!b || b->n!=1 || !p) return -1;
    const auto& w=b->worlds[0];
    const auto& c=w.contacts;
    if(!c || !c->nativeCM || !c->nativeBody) return -2;
    for(int i=0;i<7;++i) if(!std::isfinite(p[i])) return -3;
    if(p[4]<=0 || p[5]<=0 || (p[6]!=1 && p[6]!=3)) return -3;
    const float hh=p[6]==1?75.f:90.f;
    const PxBoxGeometry box(100.f*p[4],100.f*p[5],hh);
    const auto t=TrafficProxies::Actor::pose(PxVec3(100*p[0],100*p[1],100*p[2]+hh)-w.worldOrigin,p[3]);
    auto occupied=[&](const PxRigidDynamic& body,const PxShape& shape) {
        return PxGeometryQuery::overlap(box,t,shape.getGeometry().any(),
                                       body.getGlobalPose()*shape.getLocalPose());
    };
    if(occupied(*w.body,*c->nativeBody)) return 1;
#ifdef MINI_FLEET
    for(const auto& prop:w.sceneProps) if(prop) {
        for(PxU32 j=0;j<prop->body->getNbShapes();++j) {
            PxShape* shape=nullptr;
            if(prop->body->getShapes(&shape,1,j)!=1) return -4;
            if(shape->getFlags().isSet(PxShapeFlag::eSIMULATION_SHAPE) && occupied(*prop->body,*shape))
                return 2+int(prop->tag.word1);
        }
    }
    for(const auto& v:w.fleet) if(v) {
        // The disabled template box still occupies a slot on the cloned actor.
        const auto count=v->body->getNbShapes();
        for(PxU32 j=0;j<count;++j) {
            PxShape* shape=nullptr;
            if(v->body->getShapes(&shape,1,j)!=1) return -4;
            if(shape->getGeometryType()==PxGeometryType::eCONVEXMESH &&
               shape->getSimulationFilterData().word1 && occupied(*v->body,*shape))
                return 2+int(v->fleetTag.word1);
        }
    }
#endif
    for(const auto& slot:c->traffic.slots) {
        if(!slot || !slot->body || !slot->body->getScene()) continue;
        PxShape* s=nullptr;
        if(slot->body->getShapes(&s,1)!=1) return -4;
        if(occupied(*slot->body,*s)) return 2+int(slot->tag.word1);
    }
    return 0;
}
API int px_carla_hits(Batch* b,int index,float* out,int capacity) {
    if(index<0 || index>=b->n) return -1;
    const auto& c=b->worlds[index].contacts;
    if(!c || !c->nativeCM || c->overflow) return -1;
    const int n=int(c->sensor.hits.size());
    if(out && n>0 && n<=capacity)
        std::memcpy(out,c->sensor.hits.data(),n*sizeof(MiniCollisionSensor::Hit));
    return n;
}
API int px_carla_pair_info(Batch* b,int index,PxU32* out,int capacity) {
    if(!b || index<0 || index>=b->n) return -1;
    const auto& c=b->worlds[index].contacts;
    if(!c || !c->nativeCM || c->overflow || c->sensor.hits.size()!=c->sensor.dispatch.size())return -1;
    const auto& info=c->sensor.dispatch;
    static_assert(sizeof(MiniCollisionSensor::PairInfo)==3*sizeof(PxU32));
    if(out && !info.empty() && capacity>=int(info.size()))
        std::memcpy(out,info.data(),info.size()*sizeof(MiniCollisionSensor::PairInfo));
    return int(info.size());
}
#endif
static void recordSuspension(const World& world,float* out) {
        for(int j=0;j<4;++j) {
            auto& w=world.wheel_state[j];
            auto* dst=out+j*9;
            std::fill(dst,dst+9,0.f);
            dst[1]=-1;
            if(w.isInAir || !w.tireContactShape) continue;
            const auto tag=shapeTag(w.tireContactShape);
            dst[0]=tag.word0==TERRAIN_MESH?3.f:tag.word0==CURB?2.f:1.f;
            if(tag.word0==TERRAIN_MESH) {
                const auto* hit=world.rawBlock(j);
                if(hit && hit->shape==w.tireContactShape)
                    dst[1]=float(world.contacts->sourceFace(hit->faceIndex,tag.word1==1,tag.word2));
            } else if(w.tireContactActor!=world.plane) dst[1]=float(tag.word1);
            if(world.native()) {
                const auto global=w.tireContactPoint+world.worldOrigin;
                for(int k=0;k<3;++k) {dst[2+k]=global[k]*.01f;dst[5+k]=w.tireContactNormal[k];}
                dst[8]=w.suspSpringForce*.01f;
                continue;
            }
            dst[2]=w.tireContactPoint.z;dst[3]=w.tireContactPoint.x;dst[4]=w.tireContactPoint.y+world.offset;
            dst[5]=w.tireContactNormal.z;dst[6]=w.tireContactNormal.x;dst[7]=w.tireContactNormal.y;
            dst[8]=w.suspSpringForce;
        }
}
API void px_suspension_contacts(Batch* b,float* out) {
    for(int i=0;i<b->n;++i) recordSuspension(b->worlds[i],out+36*i);
}
API void px_suspension_substeps(Batch* b,float* out) {
    std::memcpy(out,b->suspensionHistory.data(),b->suspensionHistory.size()*sizeof(float));
}
API void px_body_motion(Batch* b,float* out) {
    for(int i=0;i<b->n;++i) {
        auto* actor=b->worlds[i].body;
        const auto q=actor->getGlobalPose().q;
        const auto ang=actor->getAngularVelocity();
        auto* dst=out+i*6;
        if(b->worlds[i].contacts && b->worlds[i].contacts->nativeCM) {
#ifdef MINI_FLEET
            // WorldObserver uses the component's world transform. The mass
            // pose and the cached skeletal root need not have the same angles.
            const auto rot=rotation426::angles(b->worlds[i].rootRotation);
            dst[0]=float(double(rot.Roll)*(3.14159265358979323846/180.0));
            dst[1]=float(double(rot.Pitch)*(3.14159265358979323846/180.0));
#else
            dst[0]=std::atan2(-q.getBasisVector1().z,q.getBasisVector2().z);
            dst[1]=std::asin(PxClamp(q.getBasisVector0().z,-1.f,1.f));
#endif
            dst[2]=ang.x;dst[3]=ang.y;dst[4]=ang.z;
            dst[5]=actor->getLinearVelocity().z*.01f;
            continue;
        }
        dst[0]=std::atan2(-q.getBasisVector0().y,q.getBasisVector1().y);
        dst[1]=std::asin(PxClamp(q.getBasisVector2().y,-1.f,1.f));
        dst[2]=ang.z;dst[3]=ang.x;dst[4]=ang.y;
        dst[5]=actor->getLinearVelocity().y;
    }
}
API int px_routes(Batch* b,const float* points,int count,const int* ranges) {
    if(count<2 || count>=(1<<24)) return -1;
    for(int i=0;i<b->n;++i) {
        const int first=ranges[2*i], len=ranges[2*i+1];
        if(first<0 || first>=count || len<0 || len==1 || len>count-first) return -1;
    }
    try { b->samples.assign(points,points+9*count); }
    catch(...) { return -1; }
    for(int i=0;i<b->n;++i) {
        auto& w=b->worlds[i];
        w.routeCount=ranges[2*i+1];
        w.route=w.routeCount ? b->samples.data()+9*ranges[2*i] : nullptr;
        w.segment=0;
    }
    return 0;
}
API void px_reset(Batch* b,const unsigned char* mask,const float* poses,const float* slopes,float* out) {
    for(int i=0;i<b->n;i++) {
        if(mask[i]) {
            b->worlds[i].reset(poses+4*i,slopes[i]);
            b->clearHistory(i);
        }
        b->worlds[i].read(out+7*i);
    }
}
#ifdef CARLA_LITE_STOCK_DESC
// World metres, road Z, radians, m/s, planar half extents, semantic kind,
// extra. Slot indices are persistent actor identities until absent or reset.
API int px_traffic_capsules(Batch* b,const float* rows,int slots,const unsigned char* resetMask,const float* heights) {
    if(!b || slots<0 || slots>1024 || (!rows && slots)) return -1;
    for(int i=0;i<b->n;++i) {
        if(resetMask && !resetMask[i]) continue;
        auto& c=b->worlds[i].contacts;
        if(!c || !c->nativeCM || !c->nativeBody) return -2;
        for(int j=0;j<slots;++j) {
            const auto* p=rows+10*(i*slots+j);
            if(heights) {
                const float h=heights[i*slots+j];
                if(h!=0 && (p[8]!=2.f || p[6]!=p[7] || !(h>p[6] && h<10.f))) return -5;
            }
            if(!TrafficProxies::supported(p[8])) continue;
            for(int k=0;k<8;++k) if(!std::isfinite(p[k])) return -3;
            if(!(p[6]>0 && p[7]>0)) return -3;
        }
    }
    try {
        for(int i=0;i<b->n;++i) {
            if(resetMask && !resetMask[i]) continue;
            auto& w=b->worlds[i];
            w.contacts->traffic.update(*sdk().px,*w.material,*w.contacts->nativeBody,
                                       slots ? rows+10*i*slots : nullptr,slots,resetMask!=nullptr,w.worldOrigin,
                                       heights ? heights+i*slots : nullptr);
        }
        return 0;
    } catch(...) {return -4;}
}
API int px_traffic_actors(Batch* b,const float* rows,int slots,const unsigned char* resetMask) {
    return px_traffic_capsules(b,rows,slots,resetMask,nullptr);
}
#endif
API void px_step(Batch* b,const float* a,float* out) {
    const int n=b->n;
    #pragma omp parallel for num_threads(b->threads) schedule(static)
    for(int i=0;i<n;++i) {
        auto& w=b->worlds[i];
        if(w.contacts) w.contacts->beginFrame();
#ifdef MINI_FLEET
        w.prePhysicsBones();
        w.pending.PreTick(b->frameSeconds,a+3*i);
        for(auto& v:w.fleet) if(v && !v->hybridOff) {
            // CARLA DefaultMovementComponent::ProcessControl samples current
            // gear before the physics update and publishes it with this input.
            v->processGear();
            v->pending.PreTick(b->frameSeconds,v->fleetControl,v->handbrake,&v->inputRates);
        }
#endif
        for(int k=0;k<b->steps;++k) {
            if(w.contacts) w.contacts->substep=k;
#ifdef CARLA_LITE_STOCK_DESC
            if(w.contacts && !w.contacts->traffic.slots.empty())
                w.contacts->traffic.advance(*w.scene,float(k+1)/b->steps);
#endif
            w.tick(a+3*i,b->durations[k]);
            recordSuspension(w,b->suspensionHistory.data()+36*(i*b->steps+k));
        }
#ifdef CARLA_LITE_STOCK_DESC
        w.syncRoot();
#ifdef MINI_FLEET
        for(auto& v:w.fleet) if(v) v->syncRoot();
#endif
#endif
        b->worlds[i].read(out+7*i);
    }
}


// Internal symbol of the pinned static PhysX3Vehicle library. Keep this declaration
// synchronized with PhysXVehicle/src/PxVehicleSuspLimitConstraintShader.h.
namespace physx {
void PxVehicleComputeTireForceDefault(const void*,PxF32,PxF32,PxF32,PxF32,
        PxF32,PxF32,PxF32,PxF32,PxF32,PxF32,PxF32,PxF32,PxF32&,PxF32&,PxF32&,PxF32&);
}
API int px_tire(int n,const float* inputs,float* out) {
    try {
        sdk(); // initializes slip thresholds
        PxVehicleTireData tire;
        tire.mLatStiffX=2.f;
        tire.mLatStiffY=18.f;
        tire.mLongitudinalStiffnessPerUnitGravity=10000.f;
        // setTireData builds the reciprocal longitudinal stiffness cache.
        auto* wheels=check(PxVehicleWheelsSimData::allocate(4));
        wheels->setTireData(0,tire);
        const auto calibrated=wheels->getTireData(0);
        wheels->free();
        for(int i=0;i<n;++i) {
            const float* a=inputs+5*i;
            float torque,align;
#ifdef CARLA_LITE_STOCK_DESC
            carla426::PTireShader(&calibrated,a[4],a[0],std::atan(a[1]),0,
#else
            PxVehicleComputeTireForceDefault(&calibrated,a[4],a[0],std::atan(a[1]),0,
#endif
                0,.34f,1/.34f,a[3],a[2]/a[3],a[2],9.81f,1/9.81f,
                torque,out[2*i],out[2*i+1],align);
        }
        return 0;
    } catch (...) {return -1;}
}

API void px_wheel_steer_deg(Batch* b,float* out) {
    for(int i=0;i<b->n;++i)
        for(int j=0;j<4;++j)
            out[4*i+j]=b->worlds[i].wheel_state[j].steerAngle*(180.f/PxPi);
}

API void px_telemetry(Batch* b,float* out) {
    for(int i=0;i<b->n;i++) {
        const auto& world=b->worlds[i];
        const auto& drive=world.car->mDriveDynData;
        auto* dst=out+26*i;
        dst[0]=drive.getEngineRotationSpeed()*30/PxPi;
        dst[1]=float(drive.getCurrentGear())-1;
        for(int j=0;j<4;++j) {
            const auto& w=world.wheel_state[j];
            dst[2+j]=world.car->mWheelsDynData.getWheelRotationSpeed(j);
            const float scale=world.contacts && world.contacts->nativeCM?.01f:1.f;
            dst[6+j]=w.suspJounce*scale;
            dst[10+j]=w.suspSpringForce*scale;
            dst[14+j]=w.longitudinalSlip;
            dst[18+j]=w.lateralSlip;
            dst[22+j]=float(!w.isInAir);
        }
    }
}

#include "snapshot.hpp"
#include <cstring>
API int px_profile(Batch* b,int id,char* out,int capacity) {
    if(id<0 || id>=b->n) return -1;
    try {
        const auto& w=b->worlds[id];
        const auto s=carla_lite::vehicle_snapshot(*w.car,w.contacts && w.contacts->nativeCM?.01f:1.f);
        if(s.empty() || s.size()>=size_t(capacity)) return -1;
        std::memcpy(out,s.c_str(),s.size()+1);
        return 0;
    } catch (...) {return -1;}
}
