"""Compile the pinned CARLA 0.9.15 Traffic Manager decisions against a small offline host."""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
TM=ROOT/'.sources/carla/LibCarla/source/carla/trafficmanager'
HASH={
    'RandomGenerator.h':'1fc269c0eca93d42312b0fb13fff1c82da4cfffe2fda8b9ea7a72463ce1e7275',
    'ALSM.cpp':'650784fbffa91fe513665aa8b244037fa5394b38d09e8f16ed39862c1f174ee3',
    'SimpleWaypoint.cpp':'a4f49d33e1694742015e4e2d5b6c0c532946c5c50501c8a395dc6924f10cb3e6',
    'InMemoryMap.cpp':'151b12ba634be638df86e310970059fc5ebd45301f2528a62143d3f65b10c9e1',
    'TrackTraffic.cpp':'b37d835eb24e0b3988c2d6c471f91b25c4f954bd0bf4fa6051aa47f78ff76212',
    'CollisionStage.h':'1c301b76302058a3b7c11720d01be58a8b29dc7acc3781da4448f0408de07b21',
    'MotionPlanStage.cpp':'1eab3ced509971b5faa8507c09ed546e165f68ad5cf37d59c0411e953c9380ed',
    'CollisionStage.cpp':'c6ca756d0e1f8162107c1253e8c21f4c6b4a81454173f7720215eebfb799e850',
    'Constants.h':'76324d5af981e19acbf95c2858fef1113879aed3f7276779b15d13a09e92a2d7',
    'LocalizationUtils.cpp':'aac54fc2567cdbdc851834308d1e18b33ed1e137a0fd3750de8af81500f288c7',
    'LocalizationStage.cpp':'0e16f60ee5749b485a77d9553ff48fdeac75d0dd8e0a3ebbf2af07eb97cb9b7e',
    'PIDController.h':'e54c4c440dc5515419072379b9c9579b02b92b5157c8afa21d37eb7484da54b8',
    'TrafficLightStage.cpp':'1d1c269ba3b440b1144b224cb9a778a3ee31fbbb420d4d0cca2f985d66f8b0b6',
    'TrafficManager.cpp':'aabdc422a45cc9b1f479afbd045bcf262cab953f34a8b6808d6582e13f0699b2',
    'DataStructures.h':'c80271a21a72a3a76d3906034642bfe5e18ab8677b0dbfa06d3657aa3fe47bf5',
    '../geom/Math.cpp':'a4f53927f19671cb6341513009d6abe864ea1992bfe4d73a282a3a4ac4d93e00',
    '../geom/Math.h':'98eb551dd99c4a97886ce59f2e6a5fc76cd08944d2b367dfda17a339b08233d6'
}


def section(source,start,end):
    i=source.index(start)
    return source[i:source.index(end,i)]


def occupancy(text):
    grid=section(text['SimpleWaypoint.cpp'],'GeoGridId SimpleWaypoint::GetGeodesicGridId()',
                 'GeoGridId SimpleWaypoint::GetJunctionId()')
    nearest=section(text['InMemoryMap.cpp'],'SimpleWaypointPtr InMemoryMap::GetWaypoint(',
                    'NodeList InMemoryMap::GetWaypointsInDelta')
    alsm=text['ALSM.cpp']
    corners=section(alsm,'std::vector<cg::Location> corners =', "else if (type_id.front() == 'w')")
    walker=section(alsm[alsm.index('std::vector<cg::Location> corners ='):],
                   'SimpleWaypointPtr nearest_waypoint = local_map->GetWaypoint(actor_location);',
                   'track_traffic.UpdateUnregisteredGridPosition')
    return '\n'.join([
        grid.replace('SimpleWaypoint::GetGeodesicGridId()',
                     'GridId(JunctionID junction, GeoGridId geodesic_grid_id)')
            .replace('waypoint->IsJunction()', 'junction >= 0').replace('waypoint->GetJunctionId()', 'junction'),
        '#ifdef CARLA_TM_BOOST',
        nearest.replace('InMemoryMap::','').replace('rtree.query(', 'network->rtree.query('),
        'void RegisterUnmanaged(ActorId actor_id,const Actor& actor){',
        'auto actor_location=actor.p, extent=actor.extent, heading_vector=actor.dir;',
        'std::vector<SimpleWaypointPtr> nearest_waypoints;',
        'if(actor.type==ActorType::Vehicle){',
        corners.replace('local_map->',''), 'else {', walker.replace('local_map->',''),
        'passing.UpdateUnregisteredGridPosition(actor_id, nearest_waypoints); }',
        '#endif'])


def junction(text):
    """Original junction code over one frame's exported, directed waypoint buffers."""
    localization=text['LocalizationStage.cpp']
    track=text['TrackTraffic.cpp']
    motion=text['MotionPlanStage.cpp']
    entry=section(localization,'// Determine if the vehicle is at the entrance','// Purge waypoints too far')
    # Metadata reports a single predecessor's junction flag or -1 if not unique.
    prev=section(entry,'std::vector<SimpleWaypointPtr> last_passed_waypoints','if (is_at_junction_entrance')
    entry=entry.replace(prev,prev[prev.index('if (last_passed_waypoints.size()'):].replace(
        'last_passed_waypoints.size() == 1','front_waypoint->previous_junction >= 0').replace(
        'last_passed_waypoints.front()->CheckJunction()','front_waypoint->previous_junction'))
    entry=entry.replace('local_map->GetMapName() == "Carla/Maps/Town03"','town03')
    extend=section(localization,'void LocalizationStage::ExtendAndFindSafeSpace','void LocalizationStage::RemoveActor')
    extend=extend.replace('LocalizationStage::','').replace('next_waypoints.size() > 1','current_waypoint->next_count > 1')
    extend=extend.replace('Buffer &waypoint_buffer) {',
        'Buffer &waypoint_buffer,JunctionEntries& vehicles_at_junction_entrance) {')
    update=section(localization,'ExtendAndFindSafeSpace(actor_id, is_at_junction_entrance','// Updating geodesic grid position')
    update=update.replace('output_array.at(index)','localizations[actor_id]')
    update=update.replace('is_at_junction_entrance, waypoint_buffer);',
                          'is_at_junction_entrance, waypoint_buffer, vehicles_at_junction_entrance);')
    return '\n'.join([
        section(text['DataStructures.h'],'struct LocalizationData','using LocalizationFrame'),
        'using SimpleWaypointPair=std::pair<SimpleWaypointPtr,SimpleWaypointPtr>;',
        'using NodeList=std::vector<SimpleWaypointPtr>;',
        'using JunctionEntries=std::unordered_map<ActorId,SimpleWaypointPair>;',
        'std::unordered_map<ActorId,LocalizationData> localizations,road_decisions;',
        'JunctionEntries vehicles_at_junction_entrance,road_junctions;',
        'struct TrackTraffic { using ActorIdSet=std::unordered_set<ActorId>;',
        'using WaypointIdSet=std::unordered_set<uint64_t>;',
        'std::unordered_map<ActorId,WaypointIdSet> waypoint_occupied;',
        'std::unordered_map<uint64_t,ActorIdSet> waypoint_overlap_tracker;',
        'std::unordered_map<GeoGridId,ActorIdSet> grid_to_actors;',
        'std::unordered_map<ActorId,std::unordered_set<GeoGridId>> actor_to_grids;',
        section(track,'void TrackTraffic::UpdateUnregisteredGridPosition','bool TrackTraffic::IsGeoGridFree').replace('TrackTraffic::',''),
        section(track,'ActorIdSet TrackTraffic::GetOverlappingVehicles','void TrackTraffic::Clear').replace('TrackTraffic::',''),
        '} passing;',
        section(text['LocalizationUtils.cpp'],'void PushWaypoint(','void PopWaypoint('),
        extend.replace('PushWaypoint(actor_id, track_traffic','PushWaypoint(actor_id, passing'),
        'void Localize(ActorId actor_id,Buffer& waypoint_buffer,bool town03){',
        'const auto vehicle_location=simulation_state.GetLocation(actor_id);',
        'bool is_at_junction_entrance=false; if(!waypoint_buffer.empty()){',
        entry,update,'}',
        section(motion,'bool MotionPlanStage::SafeAfterJunction','std::pair<bool, float> MotionPlanStage::CollisionHandling')
        .replace('track_traffic.GetPassingVehicles','passing.GetPassingVehicles')
        .replace('ActorIdSet ', 'TrackTraffic::ActorIdSet ')])


def road_buffers(text):
    """BA disables lane changes. Keep LocalizationStage's ordinary road branch."""
    src=text['LocalizationStage.cpp']
    # This is the true PBVT. Junction pointers here refer to the retained
    # map, not the packed path scratchpad rebuilt by the host each step.
    output=section(src,'ExtendAndFindSafeSpace(actor_id, is_at_junction_entrance','// Updating geodesic grid position')
    output=output.replace('output_array.at(index)','road_decisions[actor_id]')
    output=output.replace('vehicles_at_junction_entrance','road_junctions')
    output=output.replace('is_at_junction_entrance, waypoint_buffer);',
                          'is_at_junction_entrance, waypoint_buffer, road_junctions);')
    begin=section(src,'// Clear buffer if vehicle is too far','// Assign a lane change.')
    # The host exposes the single predecessor flag, not a client waypoint.
    prev=section(begin,'std::vector<SimpleWaypointPtr> last_passed_waypoints','if (is_at_junction_entrance')
    begin=begin.replace(prev,prev[prev.index('if (last_passed_waypoints.size()'):].replace(
        'last_passed_waypoints.size() == 1','front_waypoint->previous_junction >= 0').replace(
        'last_passed_waypoints.front()->CheckJunction()','front_waypoint->previous_junction'))
    begin=begin.replace('local_map->GetMapName() == "Carla/Maps/Town03"','town03')
    draws=section(src,'// Apply parameters for keep right rule','const SimpleWaypointPtr front_waypoint = waypoint_buffer.front();\n  const float lane_change_distance')
    fill=section(src,'while (waypoint_buffer.back()->DistanceSquared(waypoint_buffer.front()) <= horizon_square)',
                 '  ExtendAndFindSafeSpace(').rstrip()
    fill=fill[:fill.rindex('}')]
    # On a dead end notify the host, which owns actor retirement.
    fill=fill.replace(section(fill,'if (!parameters.GetOSMMode()', '        break;'),'dead_end=true;\n')
    imported=section(src,'void LocalizationStage::ImportPath(', 'void LocalizationStage::ImportRoute(')
    imported=imported.replace('LocalizationStage::','').replace('track_traffic, waypoint_buffer','passing, waypoint_buffer')
    imported=imported.replace('local_map->','')
    imported=imported.replace(section(imported,'if (!parameters.GetOSMMode()', '        break;'),'dead_end=true;\n')
    imported=imported.replace('const float horizon_square) {','const float horizon_square,bool& dead_end) {')
    # In 0.9.15 the loop reads .front() after removing the final target.
    # No next target is needed then. Bound look-ahead on disconnected graphs.
    imported=re.sub(r'(?m)^(\s+)(latest_imported = imported_path.front\(\);)',
        r'\1if (imported_path.empty()) break;\1\2',imported)
    imported=imported.replace('junction_end_point->GetNextWaypoint().front();',
        'checked_next(junction_end_point);')
    imported=imported.replace('float min_distance =', 'size_t budget=network->map_nodes.size();\n'
        'auto checked_next=[&](SimpleWaypointPtr wp){ auto ns=wp->GetNextWaypoint();'
        'if (ns.empty() || budget--==0) throw std::runtime_error("Invalid junction chain");'
        'return ns.front(); };\n          float min_distance =')
    imported=imported.replace('// We need to generate a path', 'size_t remaining=network->map_nodes.size();\n    // We need to generate a path')
    imported=imported.replace('// Get the latest point we added',
        'if(remaining--==0) throw std::runtime_error("Cyclic imported path");\n      // Get the latest point we added')
    if 'if (imported_path.empty()) break;' not in imported:
        raise RuntimeError('Check upstream import path terminator')
    return '\n'.join([
        section(text['RandomGenerator.h'],'class RandomGenerator','} // namespace traffic_manager'),
        'RandomGenerator random_device{0};',
        '#ifdef CARLA_TM_BOOST',
        section(text['LocalizationUtils.cpp'],'void PopWaypoint(','TargetWPInfo GetTargetWaypoint(')
            .replace('bool front_or_back)', 'bool front_or_back=true)'),
        imported,
        'bool RoadBuffer(ActorId actor_id, Buffer& waypoint_buffer, cg::Location vehicle_location,',
        'cg::Vector3D heading_vector,float vehicle_speed,bool town03){',
        'auto* local_map=this; auto& track_traffic=passing; bool dead_end=false;',
        'const auto horizon_square=HorizonSquared(vehicle_speed);',
        begin,'bool force_lane_change=false,lane_change_direction=false;',draws,
        'auto path=parameters.uploads.find(actor_id); if(path!=parameters.uploads.end()){',
        'auto copy=path->second; ImportPath(copy,waypoint_buffer,actor_id,horizon_square,dead_end);',
        '} else {',fill,'}',
        output,
        'return dead_end; }','#endif'])


def controls(text):
    m=text['MotionPlanStage.cpp']
    l=text['LocalizationStage.cpp']
    lamp=text['TrafficLightStage.cpp']
    pid=text['PIDController.h']
    nav=text['LocalizationUtils.cpp']
    data=text['DataStructures.h']
    fields=section(data,'struct ActuationSignal','} // namespace traffic_manager')
    forward=section(text['../geom/Math.cpp'],'Vector3D Math::GetForwardVector','Vector3D Math::GetRightVector')
    forward=forward.replace('Vector3D Math::GetForwardVector(const Rotation &rotation)',
                            'static cg::Vector3D ForwardVector(float pitch,float yaw)').replace('rotation.','')
    right=section(text['../geom/Math.cpp'],'Vector3D Math::GetRightVector','Vector3D Math::GetUpVector')
    right=right.replace('Vector3D Math::GetRightVector(const Rotation &rotation)',
                        'static cg::Vector3D RightVector(float pitch,float yaw,float roll)').replace('rotation.','')
    assert 'return deg * (Pi<T>() / T(180.0));' in text['../geom/Math.h']
    gains=[s.strip().replace('static const','inline static const') for s in text['Constants.h'].splitlines()
           if 'static const std::vector<float>' in s and '_PARAM =' in s]
    assert len(gains)==4
    for declaration in gains:
        assert declaration.split(' =')[0].split()[-1]+';' in text['TrafficManager.cpp']
    for name in ('urban_longitudinal','urban_lateral','highway_longitudinal','highway_lateral'):
        axis='LONGITUDIAL' if 'longitudinal' in name else 'LATERAL'
        gains.append('const std::vector<float>& '+name+'_parameters='+axis+
                     ('_HIGHWAY' if name.startswith('highway') else '')+'_PARAM;')
    # A zero target can produce -inf, then NaN in PID history. Keep that
    # history in TM. Only the UE SetBrakeInput boundary clamps the signal.
    actuation=section(m,'ActuationSignal actuation_signal','// Constructing the actuation signal.')
    actuation=actuation.replace('traffic_manager::StateEntry','StateEntry')
    response=section(m,'// Target velocity for vehicle.','// Don\'t enter junction')
    lights=section(lamp,'void TrafficLightStage::Update','void TrafficLightStage::Reset')
    lights=lights.replace('TrafficLightStage::Update','LightUpdate').replace('TrafficLightStage::','')
    lights=lights.replace('output_array.at(index) = traffic_light_hazard','light_output.at(index) = traffic_light_hazard')
    return '\n'.join([
        'static float ToRadians(float deg){return deg*(PI/180.f);}',forward,right,
        fields, *gains, 'struct PID { static '+section(pid,'inline ActuationSignal RunStep','} // namespace PID')+'};',
        'std::unordered_map<ActorId,StateEntry> pid_state_map;',
        section(nav,'float DeviationCrossProduct','void PushWaypoint('),lights,
        section(m,'float MotionPlanStage::GetLandmarkTargetVelocity','void MotionPlanStage::RemoveActor'),
        'float HorizonSquared(float vehicle_speed){',
        section(l,'// Speed dependent waypoint horizon length.', 'if (buffer_map.find(actor_id)'),
        'return horizon_square; }',
        'int Purge(CursorView& waypoint_buffer, cg::Location vehicle_location, cg::Vector3D heading_vector){',
        'const auto count=waypoint_buffer.size();',
        section(l,'// Clear buffer if vehicle is too far','// Determine if the vehicle is at the entrance').rsplit(
            'if (!waypoint_buffer.empty()) {',1)[0].replace(
            'PopWaypoint(actor_id, track_traffic, waypoint_buffer);','waypoint_buffer.pop_front();'),
        '} return int(count-waypoint_buffer.size()); }',
        'void Plan(ActorId actor_id,float* dst,const CollisionHazardData& collision_hazard,bool tl_hazard,bool physics){',
        'const auto vehicle_location=simulation_state.GetLocation(actor_id);',
        'const auto vehicle_velocity=simulation_state.GetVelocity(actor_id);',
        'const auto vehicle_heading=simulation_state.GetHeading(actor_id);',
        'const auto vehicle_speed=vehicle_velocity.Length();',
        'const auto vehicle_speed_limit=simulation_state.actors.at(actor_id).target_kmh;',
        'const auto& waypoint_buffer=buffer_map.at(actor_id); StateEntry current_state;',
        response,
        # The no-physics branch emits ApplyTransform via hybrid_source.py.
        # It never writes pid_state_map. Zero speed alone is not an emergency:
        # the stock transform still takes its orientation from buffer.front().
        'const auto& localization=localizations[actor_id];',
        section(m,'bool safe_after_junction =','bool emergency_stop ='),
        'if(!safe_after_junction) blocked_exits.insert(actor_id);',
        section(m,'bool emergency_stop = tl_hazard','if (vehicle_physics_enabled'),
        'if(!physics){',
        'dst[0]=dynamic_target_velocity; dst[1]=float(emergency_stop);',
        'dst[7]=float(tl_hazard); dst[8]=max_turn_target_velocity; dst[9]=max_landmark_target_velocity;',
        'return; }',
        actuation, section(m,'// Updating PID state.','state = current_state;')+'state = current_state;',
        'dst[0]=emergency_stop?0.f:dynamic_target_velocity; dst[1]=float(emergency_stop);',
        'dst[4]=actuation_signal.steer; dst[5]=actuation_signal.throttle; dst[6]=actuation_signal.brake;',
        'dst[7]=float(tl_hazard); dst[8]=max_turn_target_velocity; dst[9]=max_landmark_target_velocity;',
        'dst[10]=angular_deviation; dst[11]=velocity_deviation; }'])


def build(out):
    import decision_vehicle_lights as vl
    from ue_vehicle_source import CPP,MATH,REPO
    clamp='\n'.join((REPO/MATH).read_text(encoding='utf-8-sig').splitlines()[409:414])
    setter='\n'.join((REPO/CPP).read_text(encoding='utf-8-sig').splitlines()[1318:1322])
    if 'T Clamp(' not in clamp or 'RawBrakeInput = FMath::Clamp' not in setter:
        raise ValueError('Unexpected UE control boundary')
    brake=('struct FMath { '+clamp.replace('UE_NODISCARD','').replace('FORCEINLINE','inline')+
           ' }; float RawBrakeInput=0; '+setter.replace('UWheeledVehicleMovementComponent::',''))
    text={}
    for name,sha in HASH.items():
        path=TM/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError('Unexpected original TM source '+name)
        text[name]=path.read_text(encoding='utf8')
    col=text['CollisionStage.cpp']
    m=text['MotionPlanStage.cpp']
    nav=text['LocalizationUtils.cpp']
    methods=[
        nav[nav.index('TargetWPInfo GetTargetWaypoint('):nav.index('} // namespace traffic_manager')],
        col[col.index('void CollisionStage::Update('):col.index('void CollisionStage::RemoveActor(')],
        col[col.index('float CollisionStage::GetBoundingBoxExtention('):col.index('Polygon CollisionStage::GetPolygon(')],
        '#ifdef CARLA_TM_BOOST\n'+section(col,'Polygon CollisionStage::GetPolygon(',
            'GeometryComparison CollisionStage::GetGeometryBetweenActors(').replace(
                'traffic_manager::Polygon','Polygon')+'\n#endif',
        col[col.index('GeometryComparison CollisionStage::GetGeometryBetweenActors('):col.index('} // namespace traffic_manager')],
        m[m.index('std::pair<bool, float> MotionPlanStage::CollisionHandling('):m.index('float MotionPlanStage::GetLandmarkTargetVelocity(')],
        brake,junction(text),occupancy(text),road_buffers(text),controls(text),vl.generate()
    ]
    common='\n'.join(methods).replace('CollisionStage::','').replace('MotionPlanStage::','')
    const=[line for line in text['Constants.h'].splitlines()
           if (line.startswith(('static const float ','static const double ')) and
               (re.search(r'\b'+line.split()[3]+r'\b',common) or line.split()[3]=='MAP_RESOLUTION'))]
    out.parent.mkdir(exist_ok=True,parents=True)
    source=('#define SQUARE(a) ((a) * (a))\n'+'\n'.join(s.replace('static const','static constexpr').replace('WaypointSelection::','')
            for s in const)+'\n'+common+'\n#undef SQUARE\n').encode()
    if not out.exists() or out.read_bytes()!=source:
        out.write_bytes(source)
    # Keep the same type boundary when staging the input rows in Python.
    # Static props stay in PhysX, never in ALSM's vehicle simulation state.
    unregistered=section(text['ALSM.cpp'],'void ALSM::UpdateUnregisteredActorsData()',
                         'void ALSM::UpdateIdleTime(')
    prefixes=re.findall(r"if\s*\(type_id\.front\(\)\s*==\s*'(.)'\)",unregistered)
    if prefixes!=['v','w']:
        raise ValueError("Unexpected unregistered TM actor selection")
    out.with_suffix('.json').write_text(json.dumps(dict(sources={**HASH,**vl.HASH},
        unregistered_type_prefixes=prefixes,
        extracted_sha256=hashlib.sha256(source).hexdigest()),indent=2),encoding='utf8')


if __name__=='__main__':
    build(Path(sys.argv[1]))
