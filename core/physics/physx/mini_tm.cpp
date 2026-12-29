// Offline host for CARLA's original Traffic Manager decisions. No engine, RPC
// or vehicle control on the ego. All candidate states belong to the same tick.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <iterator>
#include <random>
#include <vector>
#ifdef CARLA_TM_BOOST
#define BOOST_ALL_NO_LIB
#include <boost/version.hpp>
#if BOOST_VERSION != 108000
#error "Expected Boost 1.80.0 as in CARLA Util/BuildTools/Setup.bat"
#endif
#include <boost/geometry.hpp>
#include <boost/geometry/geometries/geometries.hpp>
#include <boost/geometry/geometries/point_xy.hpp>
#include <boost/geometry/geometries/polygon.hpp>
#endif

namespace {
using ActorId=uint32_t;
using ActorIdSet=std::vector<ActorId>;
enum class ActorType { Vehicle, Pedestrian };
enum class TLS { Red,Yellow,Green,Off };
using JunctionID=int;
using GeoGridId=JunctionID;
namespace cc {struct Timestamp { double elapsed_seconds=0.; };}
struct Clock {
    cc::Timestamp time;
    const Clock& GetSnapshot()const{return *this;}
    cc::Timestamp GetTimestamp()const{return time;}
};
struct TrafficLightState { bool at_traffic_light=false; TLS tl_state=TLS::Off; };
struct CollisionHazardData { float available_distance_margin; ActorId hazard_actor_id; bool hazard; };
struct GeometryComparison {
    double reference_vehicle_to_other_geodesic,other_vehicle_to_reference_geodesic;
    double inter_geodesic_distance,inter_bbox_distance;
};
struct CollisionLock { double distance_to_lead_vehicle,initial_lock_distance; ActorId lead_vehicle_id; };
namespace cg {
struct Vector3D {
    float x,y,z;
    Vector3D(float a=0,float b=0,float c=0):x(a),y(b),z(c) {}
    Vector3D operator-(Vector3D b) const {return {x-b.x,y-b.y,z-b.z};}
    Vector3D operator+(Vector3D b) const {return {x+b.x,y+b.y,z+b.z};}
    Vector3D operator*(float f) const {return {x*f,y*f,z*f};}
    Vector3D operator/(float f) const {return {x/f,y/f,z/f};}
    float SquaredLength() const {return x*x+y*y+z*z;}
    float Length() const {return std::sqrt(x*x+y*y+z*z);}
    float Distance(Vector3D other)const{return (*this-other).Length();}
    Vector3D MakeSafeUnitVector(float epsilon) const {
        float l=Length();
        return *this*(l>std::max(epsilon,0.f)?1.f/l:1.f);
    }
};
Vector3D operator*(float f,Vector3D v) {return v*f;}
using Location=Vector3D;
struct Math {
    static float Dot(Vector3D a,Vector3D b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
    static float DistanceSquared(Location a,Location b) {return Dot(a-b,a-b);}
};
}
using LocationVector=std::vector<cg::Location>;
using Path=LocationVector;
#ifdef CARLA_TM_BOOST
namespace bg=boost::geometry;
namespace bgi=boost::geometry::index;
using Polygon=bg::model::polygon<bg::model::d2::point_xy<double>>;
using Point2D=bg::model::point<double,2,bg::cs::cartesian>;
#else
using Polygon=LocationVector;

// Adapter for the four 2D polygon distances called by GetGeometryBetweenActors.
// World coordinates are promoted before cross products. Treat boundaries as
// closed rings, including degenerate edges in short terminal waypoint buffers.
namespace bg {
using V=cg::Vector3D;
double cross(V a,V b,V p) {
    return (double(b.x)-a.x)*(double(p.y)-a.y)-(double(b.y)-a.y)*(double(p.x)-a.x);
}
double point2(V p,V a,V b) {
    double x=double(b.x)-a.x,y=double(b.y)-a.y;
    double dx=double(p.x)-a.x,dy=double(p.y)-a.y;
    double len=x*x+y*y,t=len?std::clamp((x*dx+y*dy)/len,0.,1.):0.;
    dx-=t*x;dy-=t*y;
    return dx*dx+dy*dy;
}
bool inside(V p,const Polygon& ring) {
    bool in=false;
    V a=ring.back();
    for(auto b:ring) {
        if((a.y>p.y)!=(b.y>p.y) && (cross(a,b,p)>0)==(b.y>a.y)) in=!in;
        a=b;
    }
    return in;
}
double distance(const Polygon& a,const Polygon& b) {
    if(inside(a.front(),b)||inside(b.front(),a)) return 0.;
    double best=std::numeric_limits<double>::infinity();
    V p=a.back();
    for(auto q:a) {
        V r=b.back();
        for(auto s:b) {
            if(cross(p,q,r)*cross(p,q,s)<0 && cross(r,s,p)*cross(r,s,q)<0) return 0.;
            best=std::min({best,point2(r,p,q),point2(p,r,s)});
            r=s;
        }
        p=q;
    }
    return std::sqrt(best);
}
}

#endif
struct Pose {
    cg::Location location;
    cg::Vector3D right;
    cg::Vector3D GetRightVector()const{return right;}
};
struct Marker {
    cg::Location p;
    int type;
    float value;
    const Marker* GetWaypoint()const{return this;}
    Pose GetTransform()const{return {p,{}};}
    std::string GetType()const{return std::to_string(type);}
    float GetValue()const{return value;}
};
struct WP {
    cg::Location location;
    cg::Vector3D heading;
    bool junction;
    JunctionID junction_id=-1;
    std::vector<const Marker*> landmarks;
    uint64_t id=0;
    int previous_junction=-1,next_count=0;
    const WP *next=nullptr;
    GeoGridId grid=0;
    bool grid_known=false;
    const std::vector<const WP*>* successors=nullptr;
    uint32_t road=0;
    cg::Vector3D right;
    uint32_t GetRoadId()const{return road;}
    GeoGridId GetGeodesicGridId()const{return grid;}
    uint64_t GetId()const{return id;}
    std::vector<const WP*> GetNextWaypoint()const {
        if(successors) return *successors;
        if(next) return {next};
        return {};
    }
    const WP* GetWaypoint()const{return this;}
    const auto& GetAllLandmarksInDistance(float,bool)const{return landmarks;}
    Pose GetTransform()const{return {location,right};}
    JunctionID GetJunctionId()const{return junction_id;}
    cg::Vector3D GetForwardVector() const {return heading;}
    cg::Location GetLocation() const {return location;}
    bool CheckJunction() const {return junction;}
    float DistanceSquared(const WP* p) const {return cg::Math::DistanceSquared(location,p->location);}
};
using SimpleWaypointPtr=const WP*;
using SimpleWaypoint=WP;

// LocalizationStage's purge only reads the front location and advances the
// start. Borrow [x,y,z,yaw,junction] rows for this call, without allocating
// waypoints or touching the unread tail of a long actor path.
struct CursorView {
    const float* row;
    std::size_t remaining;
    bool empty() const {return remaining==0;}
    std::size_t size() const {return remaining;}
    const CursorView* front() const {return this;}
    cg::Location GetLocation() const {return {row[0],row[1],row[2]};}
    void pop_front() {row+=5; --remaining;}
};
using Buffer=std::deque<SimpleWaypointPtr>;
using TargetWPInfo=std::pair<SimpleWaypointPtr,uint64_t>;
struct Host {
    struct Actor {
        cg::Location p;
        cg::Vector3D dir,v,extent;
        ActorType type;
        float lead;
        TrafficLightState light;
        float target_kmh=0, offset=0, ignore_light=0, ignore_sign=0, ignore_vehicle=0;
    };
    struct Input {
        std::unordered_map<ActorId,Actor> actors;
        ActorIdSet ids;
        bool ContainsActor(ActorId id) const {return actors.count(id)!=0;}
        const cg::Location& GetLocation(ActorId id) const {return actors.at(id).p;}
        cg::Vector3D GetHeading(ActorId id) const {return actors.at(id).dir;}
        cg::Vector3D GetVelocity(ActorId id) const {return actors.at(id).v;}
        cg::Vector3D GetDimensions(ActorId id) const {return actors.at(id).extent;}
        ActorType GetType(ActorId id) const {return actors.at(id).type;}
        TrafficLightState GetTLS(ActorId id) const {return actors.at(id).light;}
        bool IsDormant(ActorId)const{return false;}
        float GetPercentageRunningLight(ActorId id) const {return actors.at(id).ignore_light;}
        float GetPercentageRunningSign(ActorId id) const {return actors.at(id).ignore_sign;}
        float GetVehicleTargetVelocity(ActorId id,float)const{return actors.at(id).target_kmh;}
        float GetLaneOffset(ActorId id)const{return actors.at(id).offset;}
        float GetDistanceToLeadingVehicle(ActorId id) const {return actors.at(id).lead;}
        std::unordered_map<ActorId,ActorIdSet> candidates;
        const ActorIdSet& GetOverlappingVehicles(ActorId id) const {
            auto it=candidates.find(id);
            return it==candidates.end()?ids:it->second;
        }
        bool GetCollisionDetection(ActorId,ActorId) const {return true;}
        float GetPercentageIgnoreVehicles(ActorId id) const {return actors.at(id).ignore_vehicle;}
        float GetPercentageIgnoreWalkers(ActorId) const {return 0.f;}
        // Parameters.cpp defaults before any per-vehicle lane-change override.
        float GetKeepRightPercentage(ActorId)const{return -1.f;}
        float GetRandomLeftLaneChangePercentage(ActorId)const{return -1.f;}
        float GetRandomRightLaneChangePercentage(ActorId)const{return -1.f;}
        std::unordered_map<ActorId,Path> uploads;
        std::unordered_set<ActorId> fresh;
        bool GetUploadPath(ActorId id)const{return fresh.count(id)>0;}
        void RemoveUploadPath(ActorId id,bool done){fresh.erase(id); if(done) uploads.erase(id);}
        void UpdateUploadPath(ActorId id,const Path& path){uploads[id]=path;}
    } simulation_state;
    Input &track_traffic=simulation_state,&parameters=simulation_state;
    ActorIdSet &vehicle_id_list=simulation_state.ids;
    std::unordered_map<ActorId,Buffer> buffer_map;
    std::unordered_map<ActorId,LocationVector> geodesic_boundary_map;
    std::unordered_map<uint64_t,GeometryComparison> geometry_cache;
    std::unordered_map<ActorId,CollisionLock> collision_locks;
    std::vector<CollisionHazardData> output_array;
    std::vector<WP> points;
    Clock world;
    cc::Timestamp current_timestamp;
    std::vector<bool> light_output;
    std::unordered_map<ActorId,JunctionID> vehicle_last_junction;
    std::unordered_map<ActorId,cc::Timestamp> vehicle_stop_time;
    std::unordered_map<JunctionID,std::deque<ActorId>> entering_vehicles_map;
    std::vector<Marker> marks;
    std::unordered_set<ActorId> blocked_exits;
#ifdef CARLA_TM_BOOST
    using Point3D=bg::model::point<float,3,bg::cs::cartesian>;
    using SpatialTreeEntry=std::pair<Point3D,SimpleWaypointPtr>;
    // Grid entries and successor lists point inside this allocation. Keep the
    // entire graph alive together. A published graph has no mutable owners.
    struct Network {
        Network()=default;
        Network(const Network&)=delete;
        Network& operator=(const Network&)=delete;
        std::vector<WP> map_nodes;
        std::vector<std::vector<const WP*>> links;
        std::unordered_map<uint64_t,const WP*> grid_lookup;
        bgi::rtree<SpatialTreeEntry,bgi::rstar<16>> rtree;
    };
    using NetworkRef=std::shared_ptr<const Network>;
    NetworkRef network=std::make_shared<Network>();
    std::weak_ptr<Network> builder;
    std::unordered_map<ActorId,Buffer> roads;
    void clear_routes() {
        roads.clear(); vehicles_at_junction_entrance.clear(); localizations.clear();
        road_junctions.clear();road_decisions.clear();
        passing.waypoint_occupied.clear(); passing.waypoint_overlap_tracker.clear();
        passing.grid_to_actors.clear(); passing.actor_to_grids.clear();
        parameters.uploads.clear(); parameters.fresh.clear();
    }
    NetworkRef* pin_network() {
        if(network->links.empty()) return nullptr;
        builder.reset();
        return new NetworkRef(network);
    }
    int bind_network(const NetworkRef& shared) {
        if(!shared || shared->links.empty()) return -1;
        clear_routes();
        builder.reset();
        network=shared;
        return 0;
    }
    int set_grid(int n,const float* xyz,const uint64_t* ids,const int* grids) {
        if(n<0 || (n && (!xyz || !ids || !grids))) return -1;
        auto graph=std::make_shared<Network>();
        auto& map_nodes=graph->map_nodes;
        auto& grid_lookup=graph->grid_lookup;
        map_nodes.resize(n);
        grid_lookup.reserve(n);
        for(int i=0;i<n;++i){
            auto& wp=map_nodes[i];
            wp.id=ids[i];
            wp.grid=GridId(grids[2*i],grids[2*i+1]);
            auto inserted=grid_lookup.emplace(wp.id,&wp);
            auto& match=inserted.first->second;
            if(!inserted.second && match && match->grid!=wp.grid) match=nullptr;
            auto p=xyz+3*i;
            wp.location={p[0],p[1],p[2]};
            graph->rtree.insert(std::make_pair(Point3D(p[0],p[1],p[2]),&wp));
        }
        clear_routes();
        network=graph;
        builder=graph;
        return 0;
    }
    int set_links(int n,int width,const int* rows) {
        auto graph=builder.lock();
        if(!graph) return -4; // new grid required to edit a published map
        auto& map_nodes=graph->map_nodes;
        if(!rows || n<1 || size_t(n)!=map_nodes.size() || width<5 || width>1024) return -1;
        std::vector<std::vector<const WP*>> next(n);
        for(int i=0;i<n;++i){
            auto r=rows+i*width;
            if(r[2]<-1 || r[2]>1 || r[3]<0 || r[3]>width-5) return -2;
            next[i].reserve(r[3]);
            for(int j=0;j<r[3];++j){
                if(r[4+j]<0 || r[4+j]>=n) return -3;
                next[i].push_back(&map_nodes[r[4+j]]);
            }
        }
        clear_routes();
        graph->links.swap(next);
        for(int i=0;i<n;++i){
            auto r=rows+i*width;
            auto& w=map_nodes[i];
            w.junction=bool(r[0]); w.junction_id=r[1];
            w.previous_junction=r[2]; w.next_count=r[3];
            w.road=uint32_t(r[width-1]);
            w.successors=&graph->links[i];
        }
        return 0;
    }
    int set_rotations(int n,const float* pyr) {
        auto graph=builder.lock();
        if(!graph) return -4;
        if(n<1 || size_t(n)!=graph->map_nodes.size() || !pyr) return -1;
        for(size_t i=0;i<3u*size_t(n);++i)
            if(!std::isfinite(pyr[i])) return -2;
        // Match SimpleWaypoint::GetForwardVector and the target Transform's
        // right vector. Compute both once for the entire shared road graph.
        for(int i=0;i<n;++i) {
            auto& wp=graph->map_nodes[i];
            const auto a=pyr+3*i;
            wp.heading=ForwardVector(a[0],a[1]);
            wp.right=RightVector(a[0],a[1],a[2]);
        }
        return 0;
    }
    void update_grid() {
        if(network->rtree.empty()) return;
        for(auto id:vehicle_id_list){
            auto it=buffer_map.find(id);
            if(it==buffer_map.end()){
                RegisterUnmanaged(id,simulation_state.actors.at(id));
                continue;
            }
            const auto& buffer=it->second;
            if(std::all_of(buffer.begin(),buffer.end(),[](SimpleWaypointPtr p){return p->grid_known;}))
                passing.UpdateGridPosition(id,buffer);
        }
        for(const auto& entry:buffer_map){
            auto id=entry.first;
            if(!passing.actor_to_grids.count(id)) continue;
            auto overlapping=passing.GetOverlappingVehicles(id);
            auto& candidates=simulation_state.candidates[id];
            // ALSM assigns even an unregistered hero the three occupied
            // waypoints of its body. Do not bypass TrackTraffic for that ID.
            // Preserve visibility for legacy inputs without grid metadata.
            for(auto other:vehicle_id_list)
                if(!passing.actor_to_grids.count(other) || overlapping.count(other))
                    candidates.push_back(other);
        }
    }
#endif
#ifndef CARLA_TM_BOOST
    static Polygon GetPolygon(const LocationVector& v) {return v;}
#endif
    #include "tm.inl"
#ifdef CARLA_TM_BOOST
    int road_plan(ActorId id,const float* state,int town03,int* out,int cap) {
        if(network->links.empty() || !id || !state || !out || cap<=0) return -1;
        for(int k=0;k<6;k++) if(!std::isfinite(state[k])) return -2;
        auto& buffer=roads[id];
        bool ended=RoadBuffer(id,buffer,{state[0],state[1],state[2]},
                              ForwardVector(state[3],state[4]),state[5],town03!=0);
        if(buffer.empty() || int(buffer.size())>cap) return -3;
        int n=0;
        for(auto wp:buffer) out[n++]=int(wp-network->map_nodes.data());
        out[cap]=int(ended);
        return n;
    }
#endif

    int step(const float* rows,int n,const float* path,int total,float* out,
             const float* meta=nullptr,const float* landmarks=nullptr,int count=0,double elapsed=0.,
             const float* orientation=nullptr,const float* physics=nullptr,
             const float* ignore_vehicle=nullptr,const uint64_t* nodes=nullptr,bool town03=false,
             int* junction_status=nullptr,const uint8_t* options=nullptr,
             const uint8_t* automatic=nullptr,const uint32_t* masks=nullptr,
             const float* weather=nullptr,uint32_t* next_masks=nullptr) {
        if(!rows || !out || n<1 || n>2048 || total<0 || total>1000000 || (total && !path)) return -1;
        ClearCycleCache();
        simulation_state.actors.clear();
        blocked_exits.clear();
        localizations.clear();
        vehicles_at_junction_entrance.clear();
        passing.waypoint_occupied.clear();
        passing.waypoint_overlap_tracker.clear();
        passing.grid_to_actors.clear();
        passing.actor_to_grids.clear();
        simulation_state.candidates.clear();
        vehicle_id_list.clear();buffer_map.clear();
        output_array.assign(n,{});
        if(count<0 || count>1000000 || (count&&!landmarks) || !std::isfinite(elapsed)) return -9;
        world.time.elapsed_seconds=elapsed;
        light_output.assign(n,false);
        points.resize(total);
        for(int j=0;j<total;++j) {
            const float* p=path+5*j;
            for(int k=0;k<5;++k) if(!std::isfinite(p[k])) return -2;
            points[j]={{p[0],p[1],p[2]},{std::cos(p[3]),std::sin(p[3]),0},p[4]>0,
                       p[4]>0 && p[4]<16777216.f ? int(p[4])-1 : -1};
            points[j].right={-points[j].heading.y,points[j].heading.x,0.f};
            if(nodes){
                auto node=nodes+3*j;
                if(node[1]>2 || node[2]>65535) return -14;
                points[j].id=node[0];
#ifdef CARLA_TM_BOOST
                auto it=network->grid_lookup.find(node[0]);
                if(node[0] && it!=network->grid_lookup.end() && it->second){
                    points[j].grid=it->second->grid;
                    points[j].grid_known=true;
                }
#endif
                points[j].previous_junction=int(node[1])-1;
                points[j].next_count=int(node[2]);
            }
        }
        for(int j=0;j<n;++j) {
            auto a=rows+j*14;
            if(physics && physics[j]!=0.f && physics[j]!=1.f) return -13;
            for(int k=0;k<14;++k) if(!std::isfinite(a[k])) return -3;
            if(a[0]<0||a[0]>16777215||a[7]<=0||a[8]<=0||a[11]<0||a[12]<0||
               a[11]+a[12]>total||a[13]<0) return -4;
            const ActorId id=ActorId(a[0]);
            if(simulation_state.ContainsActor(id)) return -5;
            vehicle_id_list.push_back(id);
            simulation_state.actors[id]={{a[1],a[2],a[3]},{std::cos(a[4]),std::sin(a[4]),0},
                {a[5],a[6],0},{a[7],a[8],0},a[9]==2?ActorType::Pedestrian:ActorType::Vehicle,a[13]};
            if(orientation){
                auto r=orientation+3*j;
                if(!std::isfinite(r[0])||!std::isfinite(r[1])||!std::isfinite(r[2]))return -12;
                auto& actor=simulation_state.actors[id];
                actor.dir=ForwardVector(r[0],r[1]);
                actor.v.z=r[2];
            }
            if(a[12]>0) {
                auto& buffer=buffer_map[id];
                auto& actor=simulation_state.actors[id];
                if(meta){
                    const auto m=meta+5*j;
                    for(int k=0;k<5;k++) if(!std::isfinite(m[k])) return -10;
                    if(m[2]<0 || m[2]>3) return -10;
                    actor.light={m[1]>0,TLS(int(m[2]))};
                    actor.target_kmh=a[10]*3.6f;
                    actor.offset=m[0];actor.ignore_light=m[3];actor.ignore_sign=m[4];
                    if(ignore_vehicle) {
                        if(ignore_vehicle[j]!=0.f && ignore_vehicle[j]!=100.f) return -15;
                        actor.ignore_vehicle=ignore_vehicle[j];
                    }
                }
                const float horizon=HorizonSquared(actor.v.Length());
                // A PBVT produced by LocalizationStage has already been
                // pruned and extended. Re-applying the fill horizon here
                // discarded its retained tail and changed the collision
                // geodesic. Keep the packed poses and original full order.
                bool planned=false;
#ifdef CARLA_TM_BOOST
                if(nodes && road_decisions.count(id)){
                    const auto& original=roads.at(id);
                    if(original.size()!=size_t(a[12]))return -17;
                    for(size_t k=0;k<original.size();++k) {
                        auto& point=points[size_t(a[11])+k];
                        const auto* wp=original[k];
                        if(wp->GetId()!=point.GetId())return -17;
                        if(wp->right.SquaredLength()>0.f) {
                            point.heading=wp->heading;
                            point.right=wp->right;
                        }
                    }
                    planned=true;
                }
#endif
                for(int k=0;k<int(a[12]);++k) {
                    buffer.push_back(&points[int(a[11])+k]);
                    if(!planned && meta && buffer.back()->DistanceSquared(buffer.front())>horizon &&
                       !buffer.back()->CheckJunction()) break;
                }
                if(buffer.empty()) return -6;
                if(nodes && buffer.front()->GetId()){
                    const int first=int(a[11]), end=first+int(a[12]);
                    // The host supplies only verified, directed graph sequences.
                    // Do not invent a continuation at a branch or a truncated exit.
                    for(int k=first;k<end;k++){
                        if(!points[k].GetId()) return -16;
                        if(k+1<end && points[k].next_count==1) points[k].next=&points[k+1];
                    }
                    for(auto point:buffer) passing.UpdatePassingVehicle(point->GetId(),id);
                    if(planned)localizations[id]=road_decisions.at(id);
                    else Localize(id,buffer,town03);
                }
            }
        }
#ifdef CARLA_TM_BOOST
        if(nodes && orientation && meta) update_grid();
        for(auto it=roads.begin();it!=roads.end();) {
            if(!buffer_map.count(it->first) || !road_decisions.count(it->first)) {
                parameters.RemoveUploadPath(it->first,true);
                road_junctions.erase(it->first);
                it=roads.erase(it);
            }
            else ++it;
        }
        road_decisions.clear();
#endif
        if(meta){
            marks.resize(count);
            for(int i=0;i<count;i++){
                auto row=landmarks+6*i;
                for(int j=0;j<6;j++) if(!std::isfinite(row[j])) return -11;
                if(row[0]<0 || row[0]>=float(n) || row[4]<0 || row[4]>16777215) return -11;
                int j=int(row[0]);
                if(!buffer_map.count(vehicle_id_list[j])) return -11;
                marks[i]={{row[1],row[2],row[3]},int(row[4]),row[5]};
                points[int(rows[14*j+11])].landmarks.push_back(&marks[i]);
            }
            // A vehicle born with physics disabled may join a junction queue
            // without ever owning a PID entry. Retire both namespaces.
            for(auto it=vehicle_last_junction.begin();it!=vehicle_last_junction.end();){
                const auto previous=(it++)->first;
                if(!buffer_map.count(previous)) RemoveActor(previous);
            }
            for(auto it=pid_state_map.begin();it!=pid_state_map.end();){
                if(buffer_map.count(it->first)){++it;continue;}
                it=pid_state_map.erase(it);
            }
        }
        for(auto it=collision_locks.begin();it!=collision_locks.end();) {
            if(!buffer_map.count(it->first)||!simulation_state.ContainsActor(it->second.lead_vehicle_id))
                it=collision_locks.erase(it);
            else ++it;
        }
        for(int j=0;j<n;++j) if(buffer_map.count(vehicle_id_list[j])) Update(j);
        ClearCycleCache();
        for(int j=0;j<n;++j) {
            const auto id=vehicle_id_list[j];
            auto dst=out+(meta?12:4)*j;
            if(meta) std::fill(dst,dst+12,0.f);
            dst[0]=rows[14*j+10];dst[1]=0;dst[2]=dst[3]=-1;
            if(!buffer_map.count(id)) continue;
            const auto& h=output_array[j];
            if(meta){
                LightUpdate(j);
                Plan(id,dst,h,light_output[j],!physics || physics[j]>0.f);
                VehicleLightUpdate(j,!physics || physics[j]>0.f,dst[6],points.data(),
                                   options,automatic,masks,weather,next_masks);
                if(junction_status) {
                    const auto& loc=localizations.at(id);
                    junction_status[j]=!buffer_map.at(id).front()->GetId() ? -1 :
                        !loc.is_at_junction_entrance ? 0 :
                        !(loc.junction_end_point && loc.safe_point) ? 1 :
                        blocked_exits.count(id) ? 3 : 2;
                }
                // Leave the stock PID entry intact. Clamp only at the
                // movement-component boundary, retaining a raw NaN flag.
                if(std::isnan(dst[6])) {
                    SetBrakeInput(dst[6]);
                    dst[6]=RawBrakeInput;
                    dst[11]=-std::numeric_limits<float>::max();
                }
            }else{
                auto res=CollisionHandling(h,false,simulation_state.GetVelocity(id),simulation_state.GetHeading(id),dst[0]);
                dst[0]=res.first?0.f:std::max(0.f,res.second);
                dst[1]=res.first?1.f:0.f;
            }
            if(h.hazard) {dst[2]=float(h.hazard_actor_id);dst[3]=h.available_distance_margin;}
        }
        return 0;
    }
};
}
#define API extern "C" __declspec(dllexport)
API Host* tm_create() {try {return new Host();}catch(...){return nullptr;}}
API void tm_destroy(Host* h) {delete h;}
// Optional readback after a complete Tick. Uses only const lookups, never
// forces generation of a path, candidate or collision lock. IDs stay exact.
API int tm_inspect(const Host* h,ActorId id,double* state,uint64_t* ids,int cap) {
    if(!h || !state || !ids || cap<2)return -1;
    try {
        if(!h->simulation_state.ContainsActor(id))return -2;
        const auto& neighbors=h->simulation_state.GetOverlappingVehicles(id);
        if(neighbors.size()>size_t(cap-2))return -3;
        std::fill_n(state,18,0.);
        ids[0]=ids[1]=0;
        const auto path=h->buffer_map.find(id);
        if(path!=h->buffer_map.end() && !path->second.empty()){
            const auto& buf=path->second;
            const auto& front=*buf.front();
            state[0]=double(buf.size());
            state[1]=front.grid_known;
            state[2]=front.grid;
            state[3]=front.location.x;state[4]=front.location.y;state[5]=front.location.z;
            const auto& tail=buf.back()->location;
            state[11]=tail.x;state[12]=tail.y;state[13]=tail.z;
            ids[0]=front.GetId();ids[1]=buf.back()->GetId();
        }
#ifdef CARLA_TM_BOOST
        const auto original=h->roads.find(id);
        if(original!=h->roads.end() && !original->second.empty()){
            const auto& tail=original->second.back()->location;
            state[14]=double(original->second.size());
            state[15]=tail.x;state[16]=tail.y;state[17]=tail.z;
        }
#endif
        const auto lock=h->collision_locks.find(id);
        if(lock!=h->collision_locks.end()){
            state[6]=lock->second.lead_vehicle_id;
            state[7]=lock->second.distance_to_lead_vehicle;
            state[8]=lock->second.initial_lock_distance;
        }
        const auto& actor=h->simulation_state.actors.at(id);
        state[9]=actor.target_kmh;
        state[10]=actor.lead;
        std::copy(neighbors.begin(),neighbors.end(),ids+2);
        return int(neighbors.size());
    } catch(...) {return -4;}
}
#ifdef CARLA_TM_BOOST
API int tm_set_grid(Host* h,int n,const float* xyz,const uint64_t* ids,const int* grids) {
    try{return h?h->set_grid(n,xyz,ids,grids):-7;}catch(...){return -8;}
}
API int tm_set_links(Host* h,int n,int width,const int* rows) {
    try{return h?h->set_links(n,width,rows):-7;}catch(...){return -8;}
}
API int tm_set_rotations(Host* h,int n,const float* pyr) {
    try{return h?h->set_rotations(n,pyr):-7;}catch(...){return -8;}
}
// Opaque, library-local lifetime token. Each bound Host retains its own
// reference, and may outlive the publishing Host and the token.
API Host::NetworkRef* tm_pin_network(Host* h) {
    try{return h?h->pin_network():nullptr;}catch(...){return nullptr;}
}
API int tm_bind_network(Host* h,const Host::NetworkRef* shared) {
    try{return h && shared?h->bind_network(*shared):-7;}catch(...){return -8;}
}
API void tm_release_network(Host::NetworkRef* shared) {delete shared;}
API int tm_road_plan(Host* h,ActorId id,const float* state,int town03,int* out,int count) {
    try{return h?h->road_plan(id,state,town03,out,count-1):-7;}catch(...){return -8;}
}
API int tm_upload_path(Host* h,ActorId id,const float* xyz,int count) {
    if(!h || !id || !xyz || count<1 || count>100000) return -1;
    try {
        Path path;
        for(int i=0;i<count;++i){
            const auto p=xyz+3*i;
            if(!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) return -2;
            path.push_back({p[0],p[1],p[2]});
        }
        h->parameters.uploads[id]=std::move(path);
        h->parameters.fresh.insert(id);
        return 0;
    }catch(...){return -8;}
}
#endif
API int tm_update(Host* h,const float* a,int n,const float* p,int m,float* out) {
    try {return h?h->step(a,n,p,m,out):-7;}catch(...){return -8;}
}
API int tm_control(Host* h,const float* a,int n,const float* p,int m,const float* meta,
                   const float* landmarks,int count,double elapsed,float* out) {
    if(!h||!meta)return -7;
    try{return h->step(a,n,p,m,out,meta,landmarks,count,elapsed);}catch(...){return -8;}
}
API int tm_cursor(Host* h,const float* path,int n,float x,float y,float z,float yaw) {
    if(!h || n<0 || n>1000000 || (n&&!path)) return -1;
    try {
        CursorView buffer{path,static_cast<std::size_t>(n)};
        return h->Purge(buffer,{x,y,z},{std::cos(yaw),std::sin(yaw),0});
    }catch(...){return -8;}
}
// Additional orientation row per vehicle: pitch [deg], yaw [deg], vertical velocity [m/s].
API int tm_control3d(Host* h,const float* a,int n,const float* p,int m,const float* meta,
                     const float* landmarks,int count,double elapsed,const float* orientation,float* out) {
    if(!h||!meta||!orientation)return -7;
    try{return h->step(a,n,p,m,out,meta,landmarks,count,elapsed,orientation);}catch(...){return -8;}
}
// One 0/1 flag per actor. Physics-disabled cars still take part in collision,
// localization and light decisions, but do not advance the upstream PID.
API int tm_control_hybrid(Host* h,const float* a,int n,const float* p,int m,const float* meta,
                         const float* landmarks,int count,double elapsed,const float* orientation,
                         const float* physics,float* out) {
    if(!h||!meta||!orientation||!physics)return -7;
    try{return h->step(a,n,p,m,out,meta,landmarks,count,elapsed,orientation,physics);}catch(...){return -8;}
}

// Full per-actor settings. Node rows contain 64-bit IDs, predecessor flag
// (0 absent/ambiguous, 1 outside, 2 junction), and successor count.
API int tm_control_fleet(Host* h,const float* a,int n,const float* p,int m,const float* meta,
                         const float* landmarks,int count,double elapsed,const float* orientation,
                         const float* physics,const float* ignore_vehicle,const uint64_t* nodes,
                         int town03,int* status,float* out) {
    if(!h||!meta||!orientation||!physics||!ignore_vehicle||!nodes||!status)return -7;
    try{return h->step(a,n,p,m,out,meta,landmarks,count,elapsed,orientation,physics,
                       ignore_vehicle,nodes,town03!=0,status);}catch(...){return -8;}
}

// The light stage runs after MotionPlanStage. All actors see one pre-batch
// snapshot. The caller publishes the changed states on the following tick.
API int tm_control_fleet_lights(Host* h,const float* a,int n,const float* p,int m,const float* meta,
                         const float* landmarks,int count,double elapsed,const float* orientation,
                         const float* physics,const float* ignore_vehicle,const uint64_t* nodes,
                         int town03,int* status,float* out,const uint8_t* options,
                         const uint8_t* automatic,const uint32_t* masks,const float* weather,
                         uint32_t* next_masks) {
    if(!h||!meta||!orientation||!physics||!ignore_vehicle||!nodes||!status||!options||
       !automatic||!masks||!weather||!next_masks||masks==next_masks)return -7;
    try{return h->step(a,n,p,m,out,meta,landmarks,count,elapsed,orientation,physics,
                       ignore_vehicle,nodes,town03!=0,status,options,automatic,masks,
                       weather,next_masks);}catch(...){return -8;}
}
