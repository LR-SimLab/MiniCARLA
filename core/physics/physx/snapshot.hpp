#pragma once
// Include from an authorized UE4 project or an independent PhysX 3.4 client.
// The caller must hold the required scene read access while collecting the snapshot.
#include <PxPhysicsAPI.h>
#include <iomanip>
#include <locale>
#include <sstream>

namespace carla_lite {
inline std::string vehicle_snapshot(const physx::PxVehicleWheels& vehicle,
                                    float metres_per_length_unit) {
    using namespace physx;
    const float scale=metres_per_length_unit, scale2=scale*scale;
    if (!(scale>0) || vehicle.getVehicleType()!=PxVehicleTypes::eDRIVE4W ||
        vehicle.mWheelsSimData.getNbWheels()!=4 || !vehicle.getRigidDynamicActor()) return {};
    const auto& drive=static_cast<const PxVehicleDrive4W&>(vehicle).mDriveSimData;
    const auto& body=*vehicle.getRigidDynamicActor();
    const auto& diff=drive.getDiffData();
    const auto& ack=drive.getAckermannGeometryData();
    const auto& wheelData=vehicle.mWheelsSimData;
    const auto& engine=drive.getEngineData();
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o<<std::setprecision(9);
    const auto vec=[&o](PxVec3 v){o<<"["<<v.x<<","<<v.y<<","<<v.z<<"]";};
    o<<"{\"format\":\"carla-lite.physx.1\",\"sdk\":["<<PX_PHYSICS_VERSION_MAJOR
     <<","<<PX_PHYSICS_VERSION_MINOR<<","<<PX_PHYSICS_VERSION_BUGFIX
     <<"],\"metres_per_length_unit\":"<<scale<<",\"mass_kg\":"<<body.getMass()
     <<",\"mass_space_inertia_kg_m2\":";
    vec(body.getMassSpaceInertiaTensor()*scale2);
    const auto cm=body.getCMassLocalPose();
    o<<",\"com_m\":"; vec(cm.p*scale);
    o<<",\"com_xyzw\":["<<cm.q.x<<","<<cm.q.y<<","<<cm.q.z<<","<<cm.q.w<<"]"
     <<",\"engine_moi_kg_m2\":"<<engine.mMOI*scale2
     <<",\"peak_torque_Nm\":"<<engine.mPeakTorque*scale2
     <<",\"max_omega_rad_s\":"<<engine.mMaxOmega
     <<",\"auto_box_latency_s\":"<<drive.getAutoBoxData().getLatency()
     <<",\"differential\":{\"type\":"<<int(diff.mType)
     <<",\"front_rear_split\":"<<diff.mFrontRearSplit
     <<",\"front_left_right_split\":"<<diff.mFrontLeftRightSplit
     <<",\"rear_left_right_split\":"<<diff.mRearLeftRightSplit
     <<",\"centre_bias\":"<<diff.mCentreBias<<",\"front_bias\":"<<diff.mFrontBias
     <<",\"rear_bias\":"<<diff.mRearBias<<"}"
     <<",\"ackermann\":{\"accuracy\":"<<ack.mAccuracy<<",\"wheelbase_m\":"<<ack.mAxleSeparation*scale
     <<",\"front_track_m\":"<<ack.mFrontWidth*scale<<",\"rear_track_m\":"<<ack.mRearWidth*scale
     <<"},\"wheels\":[";
    for(PxU32 i=0;i<4;i++) {
        const auto& w=wheelData.getWheelData(i);
        const auto& t=wheelData.getTireData(i);
        const auto& s=wheelData.getSuspensionData(i);
        if(i) o<<",";
        o<<"{\"mass_kg\":"<<w.mMass<<",\"moi_kg_m2\":"<<w.mMOI*scale2
         <<",\"radius_m\":"<<w.mRadius*scale<<",\"width_m\":"<<w.mWidth*scale
         <<",\"sprung_mass_kg\":"<<s.mSprungMass<<",\"spring_N_m\":"<<s.mSpringStrength
         <<",\"damper_Ns_m\":"<<s.mSpringDamperRate<<",\"max_compression_m\":"<<s.mMaxCompression*scale
         <<",\"max_droop_m\":"<<s.mMaxDroop*scale<<",\"camber_rest_rad\":"<<s.mCamberAtRest
         <<",\"camber_compressed_rad\":"<<s.mCamberAtMaxCompression
         <<",\"camber_droop_rad\":"<<s.mCamberAtMaxDroop
         <<",\"tire_type\":"<<t.mType<<",\"long_stiff_per_g\":"<<t.mLongitudinalStiffnessPerUnitGravity
         <<",\"lat_stiff_x\":"<<t.mLatStiffX<<",\"lat_stiff_y\":"<<t.mLatStiffY
         <<",\"center_from_com_m\":"; vec(wheelData.getWheelCentreOffset(i)*scale);
        o<<",\"travel_direction\":"; vec(wheelData.getSuspTravelDirection(i));
        o<<",\"suspension_force_offset_m\":"; vec(wheelData.getSuspForceAppPointOffset(i)*scale);
        o<<",\"tire_force_offset_m\":"; vec(wheelData.getTireForceAppPointOffset(i)*scale);
        o<<"}";
    }
    o<<"]}";
    return o.str();
}
} // namespace carla_lite
