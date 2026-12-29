#pragma once
// Include after PxPhysicsAPI and the Win64 intrinsics. The private build
// generates walker_input.inl from the pinned UE CharacterMovement sources.
namespace carla426::walker {
namespace horizontal {
using FVector = physx::PxVec3;
struct FMath {
    static float Abs(float v) { return physx::PxAbs(v); }
    static float Square(float v) { return v*v; }
    static float Max(float a,float b) { return physx::PxMax(a,b); }
    static float Min(float a,float b) { return physx::PxMin(a,b); }
    static float Clamp(float a,float lo,float hi) { return physx::PxClamp(a,lo,hi); }
    static float InvSqrt(float);
};

struct Input {
    FVector Velocity, Acceleration{0.f};
    float MaxWalkSpeed, MaxAcceleration, BrakingDecelerationWalking;
    float AnalogInputModifier = 0.f;
    float GetMaxSpeed() const { return MaxWalkSpeed; }
    float GetMinAnalogSpeed() const { return 0.f; }
    bool IsMovingOnGround() const { return true; }
    bool IsFalling() const { return false; }
    bool HasValidData() const { return true; }
    bool HasAnimRootMotion() const { return false; }
    bool IsExceedingMaxSpeed(float) const;
    FVector ConstrainInputAcceleration(const FVector&) const;
    FVector ScaleInputAcceleration(const FVector&) const;
    float ComputeAnalogInputModifier() const;
    float GetMaxAcceleration() const;
    float GetSimulationTimeStep(float,int) const;
    void ApplyVelocityBraking(float,float,float);
    void CalcVelocity(float,float,bool,float);
    FVector displacement(const FVector&,float);
};
#include "walker_input.inl"
} // namespace horizontal

// Grounded WalkerControl, no animation or requested path. The scene host
// handles sweeps and feeds back actual velocity after impact. Use UE cm/s.
inline physx::PxVec3 inputDelta(physx::PxVec3 previousVelocityCmS,
                               physx::PxVec3 controlDirection,
                               float commandCmS,float maxWalkSpeedCmS,
                               float maxAccelCmS2,float brakingCmS2,float dt,
                               physx::PxVec3* acceleration=nullptr) {
    horizontal::Input state{previousVelocityCmS,physx::PxVec3(0.f),
                            maxWalkSpeedCmS,maxAccelCmS2,brakingCmS2};
    const auto delta=state.displacement(controlDirection * (commandCmS/maxWalkSpeedCmS), dt);
    if(acceleration) *acceleration=state.Acceleration;
    return delta;
}
} // namespace carla426::walker
