// Scene-local calibration. Wire order is CARLA XYZ (forward, right, up), SI.
// Keep the original Params ABI and the no-calibration initialization unchanged.
namespace {
struct MeasuredWheel {
    float stiffness, damper, compression, droop, sprung, width, moi, mass, radius;
    float center[3], suspension[3], tire[3];
    float handbrake;
};
struct MeasuredVehicle {
    float inertia[3], com[3], differential[7], ackermann[4], threshold,low,high;
    float friction[4], filter[4], minSlip;
    float iterations[2], damping[2], maxAngular, contactOffset;
    MeasuredWheel wheel[4];
};
static_assert(sizeof(MeasuredVehicle)==111*sizeof(float),"calibration ABI");
PxVec3 sdkVector(const float* p) {return PxVec3(p[1],p[2],p[0]);}

bool validCalibration(const MeasuredVehicle& v) {
    const auto* d=v.differential;
    const auto* a=v.ackermann;
    if(sdkVector(v.inertia).minElement()<=0 || d[0]<0 ||
       d[0]>=PxVehicleDifferential4WData::eMAX_NB_DIFF_TYPES || d[0]!=std::floor(d[0])) return false;
    for(int i=1;i<=3;++i) if(d[i]<0 || d[i]>1 || d[i+3]<1) return false;
    if(a[0]<0 || a[0]>1 || a[1]<=0 || a[2]<=0 || a[3]<=0) return false;
    if(v.threshold<0 || v.low<1 || v.low>64 || v.low!=std::floor(v.low) ||
       v.high<1 || v.high>64 || v.high!=std::floor(v.high)) return false;
    for(float mu:v.friction) if(mu<0) return false;
    if(v.minSlip<=0 || v.filter[0]<0 || v.filter[1]<0 || v.filter[2]<=v.filter[0] ||
       v.filter[3]<=0 || v.filter[3]<v.filter[1]) return false;
    for(float n:v.iterations) if(n<1 || n>255 || n!=std::floor(n)) return false;
    if(v.damping[0]<0 || v.damping[1]<0 || v.maxAngular<=0 || v.contactOffset<=0) return false;
    for(const auto& w:v.wheel) {
        if(w.stiffness<=0 || w.damper<0 || w.compression<0 || w.droop<0 ||
           w.compression+w.droop<=0 || w.sprung<=0 || w.width<=0 || w.moi<=0 ||
           w.mass<=0 || w.radius<=0 || w.handbrake<0 || sdkVector(w.center).isZero() ||
           sdkVector(w.suspension).isZero() || sdkVector(w.tire).isZero()) return false;
    }
    return true;
}

void calibrate(World& world,const MeasuredVehicle& v,int mask) {
    auto& c=*world.contacts;
    auto& drive=c.car.mDriveSimData;
    if(!c.nativeBody) c.saveVehicle();
    c.savedDiff=drive.getDiffData();
    c.savedAck=drive.getAckermannGeometryData();
    c.calibrated=true;
    const auto* d=v.differential;
    auto diff=c.savedDiff;
    diff.mType=static_cast<PxVehicleDifferential4WData::Enum>(int(d[0]));
    diff.mFrontRearSplit=d[1];
    diff.mFrontLeftRightSplit=d[2];
    diff.mRearLeftRightSplit=d[3];
    diff.mCentreBias=d[4];
    diff.mFrontBias=d[5];
    diff.mRearBias=d[6];
    if(mask&4) drive.setDiffData(diff);
    auto ack=c.savedAck;
    ack.mAccuracy=v.ackermann[0];
    ack.mAxleSeparation=v.ackermann[1];
    ack.mFrontWidth=v.ackermann[2];
    ack.mRearWidth=v.ackermann[3];
    if(mask&8) drive.setAckermannGeometryData(ack);
    if(mask&2) c.body.setCMassLocalPose(PxTransform(sdkVector(v.com)));
    if(mask&1) c.body.setMassSpaceInertiaTensor(sdkVector(v.inertia));
    auto& data=c.car.mWheelsSimData;
    c.savedThreshold=data.getThresholdLongSpeed();
    c.savedLow=data.getLowForwardSpeedSubStepCount();
    c.savedHigh=data.getHighForwardSpeedSubStepCount();
    if(mask&16) data.setSubStepCount(v.threshold,PxU32(v.low),PxU32(v.high));
    c.pairs=world.friction;
    c.savedFilter=data.getTireLoadFilterData();
    c.savedMinSlip=data.getMinLongSlipDenominator();
    if(mask&64) {
        auto filter=c.savedFilter;
        filter.mMinNormalisedLoad=v.filter[0];
        filter.mMinFilteredNormalisedLoad=v.filter[1];
        filter.mMaxNormalisedLoad=v.filter[2];
        filter.mMaxFilteredNormalisedLoad=v.filter[3];
        data.setTireLoadFilterData(filter);
    }
    if(mask&128) data.setMinLongSlipDenominator(v.minSlip);
    c.body.getSolverIterationCounts(c.savedPositionIters,c.savedVelocityIters);
    c.savedLinearDamping=c.body.getLinearDamping();
    c.savedAngularDamping=c.body.getAngularDamping();
    c.savedMaxAngular=c.body.getMaxAngularVelocity();
    if(mask&256) c.body.setSolverIterationCounts(PxU32(v.iterations[0]),PxU32(v.iterations[1]));
    if(mask&512) {
        c.body.setLinearDamping(v.damping[0]);
        c.body.setAngularDamping(v.damping[1]);
    }
    if(mask&1024) c.body.setMaxAngularVelocity(v.maxAngular);
    if(mask&2048) (c.nativeBody?c.nativeBody:c.chassis)->setContactOffset(v.contactOffset);
    for(int j=0;j<4;++j) {
        c.savedFriction[j]=c.pairs->getTypePairFriction(0,j);
        if(mask&32) c.pairs->setTypePairFriction(0,j,v.friction[j]);
#ifdef MINI_FLEET
        if(mask&32) c.pairs->setTypePairFriction(1,j,v.friction[j]);
#endif
        const auto& m=v.wheel[j];
        auto w=data.getWheelData(j);
        if(auto* shape=c.tires[j]) {
            auto g=shape->getGeometry().convexMesh();
            g.scale.scale.x*=m.width/w.mWidth;
            g.scale.scale.y*=m.radius/w.mRadius;
            g.scale.scale.z*=m.radius/w.mRadius;
            g.convexMesh->acquireReference();
            shape->setGeometry(g);
            g.convexMesh->release();
            c.configureShape(*shape);
        }
        w.mMass=m.mass;
        w.mRadius=m.radius;
        w.mWidth=m.width;
        w.mMOI=m.moi;
        w.mMaxHandBrakeTorque=m.handbrake;
        data.setWheelData(j,w);
        auto s=data.getSuspensionData(j);
        s.mSpringStrength=m.stiffness;
        s.mSpringDamperRate=m.damper;
        s.mMaxCompression=m.compression;
        s.mMaxDroop=m.droop;
        s.mSprungMass=m.sprung;
        // Recomputes rest loads and reciprocals with the new wheel mass.
        data.setSuspensionData(j,s);
        data.setWheelCentreOffset(j,sdkVector(m.center));
        data.setSuspForceAppPointOffset(j,sdkVector(m.suspension));
        data.setTireForceAppPointOffset(j,sdkVector(m.tire));
    }
    c.resetSweepWheels();
}
}

API int px_calibration_details(Batch* b,int index,float* dst,int count) {
    if(!b || index<0 || index>=b->n || !dst || count!=22) return -1;
    const auto& w=b->worlds[index].car->mWheelsSimData;
    dst[0]=w.getThresholdLongSpeed();
    dst[1]=float(w.getLowForwardSpeedSubStepCount());
    dst[2]=float(w.getHighForwardSpeedSubStepCount());
    for(int j=0;j<4;++j) {
        dst[3+j]=b->worlds[index].friction->getTypePairFriction(0,j);
        dst[12+j]=w.getWheelData(j).mMaxHandBrakeTorque;
    }
    const auto& f=w.getTireLoadFilterData();
    dst[7]=f.mMinNormalisedLoad;
    dst[8]=f.mMinFilteredNormalisedLoad;
    dst[9]=f.mMaxNormalisedLoad;
    dst[10]=f.mMaxFilteredNormalisedLoad;
    dst[11]=w.getMinLongSlipDenominator();
    const auto& world=b->worlds[index];
    PxU32 pos,vel;
    world.body->getSolverIterationCounts(pos,vel);
    dst[16]=float(pos);
    dst[17]=float(vel);
    dst[18]=world.body->getLinearDamping();
    dst[19]=world.body->getAngularDamping();
    dst[20]=world.body->getMaxAngularVelocity();
    PxShape* shape=nullptr;
    if(world.contacts) shape=world.contacts->nativeBody?world.contacts->nativeBody:world.contacts->chassis;
    else world.body->getShapes(&shape,1);
    if(!shape) return -1;
    dst[21]=shape->getContactOffset();
    if(world.contacts && world.contacts->nativeCM) {
        dst[0]*=.01f; dst[11]*=.01f; dst[21]*=.01f;
        for(int j=0;j<4;++j) dst[12+j]*=.0001f;
    }
    return 0;
}

API void px_query_friction(Batch* b,float* dst) {
    for(int i=0;i<b->n;++i)
        for(int j=0;j<4;++j) *dst++=b->worlds[i].wheel_state[j].tireFriction;
}

API int px_vehicle_calibration(Batch* b,const float* values,int count,int mask) {
    if(!b || !values || count!=111 || mask<0 || mask>4095) return -1;
    for(int i=0;i<count;++i) if(!std::isfinite(values[i])) return -1;
    MeasuredVehicle v;
    std::memcpy(&v,values,sizeof(v));
    if(!validCalibration(v)) return -1;
    for(int i=0;i<b->n;++i) {
        const auto* c=b->worlds[i].contacts.get();
        if(!c || c->calibrated) return -2;
        if((mask&2048) && v.contactOffset<=(c->nativeBody?c->nativeBody:c->chassis)->getRestOffset())
            return -1;
        for(int j=0;j<4;++j) {
            const auto& m=v.wheel[j];
            // The sweep CVXM dimensions are baked in px_sweep_wheels.
            if(c->sweepWheels[j] && (std::abs(m.width-.23f)>1e-6f ||
                                     std::abs(m.radius-.355f)>1e-6f)) return -3;
            if(c->tires[j]) {
                auto g=c->tires[j]->getGeometry().convexMesh();
                const auto& w=c->car.mWheelsSimData.getWheelData(j);
                g.scale.scale.x*=m.width/w.mWidth;
                g.scale.scale.y*=m.radius/w.mRadius;
                g.scale.scale.z*=m.radius/w.mRadius;
                if(!g.isValid()) return -1;
            }
        }
    }
    for(int i=0;i<b->n;++i) calibrate(b->worlds[i],v,mask);
    return 0;
}
