// Optional Drive4W movement CDO extension. Keep the existing ModelData ABI
// and the original UE constructor defaults for models without overrides.
// Rows are throttle, brake, handbrake, steering. Each carries rise, fall.
API int px_fleet_input_rates(Batch* b,int id,const float* values,int count) {
    if(!b || b->n!=1 || !values || count!=8 || id<1) return -1;
    auto& w=b->worlds[0];
    if(size_t(id)>w.models.size() || w.models[id-1].stream.empty() ||
       !w.fleet.empty() || w.spawnWheel || id<w.bikeRegistrationStart) return -2;
    for(int i=0;i<count;++i)
        if(!std::isfinite(values[i]) || values[i]<0.f) return -3;
    auto& rates=w.models[id-1].inputRates;
    rates.ThrottleInputRate={values[0],values[1]};
    rates.BrakeInputRate={values[2],values[3]};
    rates.HandbrakeInputRate={values[4],values[5]};
    rates.SteeringInputRate={values[6],values[7]};
    return 0;
}

// Inspect the UE frame ramp independently of the SDK's speed-dependent
// steering filter. This call never advances the scene or changes a control.
API int px_fleet_movement_input(Batch* b,int slot,int id,float* out,int count) {
    if(!b || b->n!=1 || !out || count!=4 || slot<0 || id<=0 ||
       size_t(slot)>=b->worlds[0].fleet.size()) return -1;
    const auto& v=b->worlds[0].fleet[slot];
    if(!v || v->actorId!=PxU32(id)) return -2;
    const auto& input=v->pending;
    out[0]=input.ThrottleInput;
    out[1]=input.BrakeInput;
    out[2]=input.HandbrakeInput;
    out[3]=input.SteeringInput;
    return 0;
}
