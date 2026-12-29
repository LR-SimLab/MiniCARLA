// Narrow C interface to the pinned, local CARLA 0.9.15 road library.
// All positions use CARLA world metres. Rotations are pitch, yaw, roll in degrees.
#include "precompiled.h"
#include "carla/geom/Rotation.h"
#include "carla/geom/BoundingBox.h"
#include "carla/opendrive/OpenDriveParser.h"
#include "carla/road/Junction.h"
#include <array>
#include <cstdio>
#include <cstring>
#include <unordered_map>

#ifdef _WIN32
#define ROAD_API extern "C" __declspec(dllexport)
#else
#define ROAD_API extern "C" __attribute__((visibility("default")))
#endif

namespace carla {
namespace client {
// Only these fields are used by the methods from the upstream Waypoint.cpp.
// They are initialized just as in the client, without a simulator connection.
struct Waypoint {
    road::element::Waypoint _waypoint;
    std::pair<const road::element::RoadInfoMarkRecord *,
              const road::element::RoadInfoMarkRecord *> _mark_record;
    boost::optional<road::element::LaneMarking> GetRightLaneMarking() const;
    boost::optional<road::element::LaneMarking> GetLeftLaneMarking() const;
    road::element::LaneMarking::LaneChange GetLaneChange() const;
};
#include "lane_change.inl"
} // namespace client
} // namespace carla

namespace {
using Map=carla::road::Map;
using Point=Map::Waypoint;
using Mark=carla::road::element::LaneMarking;
constexpr int width=22;
thread_local char message[512]{};

void fail(const char* why) noexcept {
    std::snprintf(message,sizeof(message),"%s",why);
}

template<class F>
int query(F f) noexcept {
    message[0]=0;
    try { return f(); }
    catch(const std::exception& e) { fail(e.what()); }
    catch(...) { fail("Unhandled LibCarla exception"); }
    return -1;
}

void require(bool ok,const char* why) {
    if(!ok) throw std::invalid_argument(why);
}

void mark(double* out,const boost::optional<Mark>& m) {
    if(!m) {
        std::fill_n(out,4,-1.);
        return;
    }
    out[0]=static_cast<int>(m->type);
    out[1]=static_cast<int>(m->color);
    out[2]=static_cast<int>(m->lane_change);
    out[3]=m->width;
}

void pack(const Map& map,const Point& p,double* out) {
    const auto t=map.ComputeTransform(p);
    const carla::client::Waypoint wp{p,map.GetMarkRecord(p)};
    out[0]=t.location.x;
    out[1]=t.location.y;
    out[2]=t.location.z;
    out[3]=t.rotation.pitch;
    out[4]=t.rotation.yaw;
    out[5]=t.rotation.roll;
    out[6]=p.road_id;
    out[7]=p.lane_id;
    out[8]=p.s;
    out[9]=map.GetLaneWidth(p);
    out[10]=map.IsJunction(p.road_id)?map.GetJunctionId(p.road_id):-1;
    out[11]=p.section_id;
    out[12]=static_cast<int32_t>(map.GetLaneType(p));
    out[13]=static_cast<int>(wp.GetLaneChange());
    mark(out+14,wp.GetRightLaneMarking());
    mark(out+18,wp.GetLeftLaneMarking());
}

int optional(const Map& map,const boost::optional<Point>& p,double* out) {
    if(p) {
        pack(map,*p,out);
        return 1;
    }
    std::fill_n(out,width,std::numeric_limits<double>::quiet_NaN());
    return 0;
}

template<class T>
T identifier(double x) {
    require(x>=std::numeric_limits<T>::lowest() && x<=std::numeric_limits<T>::max() &&
            std::trunc(x)==x,"Invalid waypoint identifier");
    return static_cast<T>(x);
}

float scalar(double x) {
    require(std::abs(x)<=std::numeric_limits<float>::max(),"Invalid CARLA float");
    return static_cast<float>(x);
}

Point unpack(const Map& map,const double* row) {
    // Preserve the original double s and the exact section on a boundary.
    // Map::GetWaypoint(road, lane, float s) intentionally has a different ABI.
    Point wp{identifier<uint32_t>(row[6]),identifier<uint32_t>(row[11]),
             identifier<int32_t>(row[7]),row[8]};
    require(wp.lane_id!=0 && std::isfinite(wp.s),"Invalid waypoint");
    const auto& lane=map.GetLane(wp);
    require(wp.s>=lane.GetDistance()-1e-8 &&
            wp.s<=lane.GetDistance()+lane.GetLength()+1e-8,"Waypoint outside lane section");
    return wp;
}
} // namespace

ROAD_API const char* road_error() noexcept {return message;}
ROAD_API int road_abi() noexcept {return 1;}
ROAD_API int road_width() noexcept {return width;}

// Same float arguments and results as the Python Transform getters. No map
// or simulator is needed. Both directions share one Python/native transition.
ROAD_API int road_directions(float pitch,float yaw,float roll,float* out) noexcept {
    if(!out || !std::isfinite(pitch) || !std::isfinite(yaw) || !std::isfinite(roll)) return -1;
    const carla::geom::Rotation rotation{pitch,yaw,roll};
    const auto forward=rotation.GetForwardVector();
    const auto right=rotation.GetRightVector();
    out[0]=forward.x; out[1]=forward.y; out[2]=forward.z;
    out[3]=right.x; out[4]=right.y; out[5]=right.z;
    return 0;
}

// Preserve LibCarla's vertex order (including repeated XY) and float
// transform operations. BasicAgent passes this order directly to Polygon.
ROAD_API int road_box_vertices(const float* b,const float* pose,float* out) noexcept {
    if(!b || !pose || !out) return -1;
    for(int i=0;i<9;++i) if(!std::isfinite(b[i])) return -1;
    for(int i=0;i<6;++i) if(!std::isfinite(pose[i])) return -1;
    if(b[3]<0 || b[4]<0 || b[5]<0) return -1;
    using namespace carla::geom;
    const BoundingBox box{Location{b[0],b[1],b[2]},Vector3D{b[3],b[4],b[5]},Rotation{b[6],b[7],b[8]}};
    const Transform tf{Location{pose[0],pose[1],pose[2]},Rotation{pose[3],pose[4],pose[5]}};
    for(const auto& vertex:box.GetWorldVertices(tf)) {
        *out++=vertex.x; *out++=vertex.y; *out++=vertex.z;
    }
    return 0;
}

// The owner must retain the handle until all readers have completed.
ROAD_API const Map* road_open(const char* xml,int nbytes) noexcept {
    message[0]=0;
    try {
        require(xml && nbytes>0 && !std::memchr(xml,0,nbytes),"Expected OpenDRIVE XML bytes");
        if(nbytes>=3 && !std::memcmp(xml,"\xef\xbb\xbf",3)) {xml+=3; nbytes-=3;}
        auto map=carla::opendrive::OpenDriveParser::Load(std::string(xml,nbytes));
        require(bool(map),"LibCarla could not parse OpenDRIVE");
        return new Map(std::move(*map));
    } catch(const std::exception& e) {fail(e.what());}
    catch(...) {fail("Unhandled LibCarla loading exception");}
    return nullptr;
}
ROAD_API void road_close(const Map* map) noexcept {delete map;}

// project=0 preserves GetWaypoint's lane-boundary test. Masks use CARLA's
// int32 lane flags, e.g. Driving=2 and Any=-2. A miss fills the row with NaNs.
ROAD_API int road_nearest(const Map* map,const double* xyz,int n,int32_t lane_mask,
                          int project,double* out) noexcept {
    return query([&] {
        require(map && n>=0 && (!n || (xyz && out)) && (project==0 || project==1),
                "Invalid nearest batch");
        for(int i=0;i<n;++i,xyz+=3,out+=width) {
            const carla::geom::Location pos(scalar(xyz[0]),scalar(xyz[1]),scalar(xyz[2]));
            optional(*map,project?map->GetClosestWaypointOnRoad(pos,lane_mask):
                                  map->GetWaypoint(pos,lane_mask),out);
        }
        return 0;
    });
}

ROAD_API int road_xodr(const Map* map,uint32_t road,int32_t lane,double s,double* out) noexcept {
    return query([&] {
        require(map && out && lane!=0,"Invalid OpenDRIVE query");
        return optional(*map,map->GetWaypoint(road,lane,scalar(s)),out);
    });
}

// Copy the bounds created by LibCarla's MapBuilder, not the min/max of the
// returned driving lanes. No Junction pointer leaves the map.
ROAD_API int road_junction_bounds(const Map* map,int32_t id,double* out) noexcept {
    return query([&] {
        require(map && id>=0 && out,"Invalid junction query");
        const auto* j=map->GetJunction(id);
        require(j!=nullptr,"Unknown junction");
        const auto b=j->GetBoundingBox();
        out[0]=b.location.x; out[1]=b.location.y; out[2]=b.location.z;
        out[3]=b.extent.x; out[4]=b.extent.y; out[5]=b.extent.z;
        out[6]=b.rotation.pitch; out[7]=b.rotation.yaw; out[8]=b.rotation.roll;
        return 0;
    });
}

// Capacity and return value count PAIRS. The map enumerates lane sections
// directly, so there is no graph traversal, sorting or endpoint deduplication.
ROAD_API int road_junction_pairs(const Map* map,int32_t id,int32_t mask,
                                 double* out,int cap) noexcept {
    return query([&] {
        require(map && id>=0 && (mask>0 || mask==-2) && cap>=0 && (!cap || out),
                "Invalid junction lane query");
        require(map->GetJunction(id)!=nullptr,"Unknown junction");
        const auto pairs=map->GetJunctionWaypoints(id,static_cast<carla::road::Lane::LaneType>(mask));
        require(pairs.size()<=std::numeric_limits<int>::max(),"Too many junction lanes");
        const int n=static_cast<int>(pairs.size());
        if(n<=cap) {
            for(const auto& pair:pairs) {
                pack(*map,pair.first,out);
                pack(*map,pair.second,out+width);
                out+=2*width;
            }
        }
        return n;
    });
}

// Capacity counts directed edges. No partial output on a count-only query
// or a short buffer. Keep CARLA's map iteration, terminal lanes and fan-out.
ROAD_API int road_topology(const Map* map,double* out,int cap) noexcept {
    return query([&] {
        require(map && cap>=0 && (!cap || out),"Invalid topology query");
        const auto topology=map->GenerateTopology();
        require(topology.size()<=std::numeric_limits<int>::max(),"Too many topology edges");
        const int n=static_cast<int>(topology.size());
        if(n>cap) return n;

        // client/Map.cpp:GetTopology interns endpoints with LibCarla's own
        // hash and operator== (including the half-centimetre s bucket).
        // Keep the original two-argument call so the compiler resolves
        // aliases within a single edge in the same order as the client.
        using Row=std::array<double,width>;
        std::unordered_map<Point,Row> waypoints;
        const auto get_or_make_waypoint=[&](const Point& p) -> const Row& {
            auto entry=waypoints.try_emplace(p);
            if(entry.second) pack(*map,p,entry.first->second.data());
            return entry.first->second;
        };
        const auto emit=[&](const Row& a,const Row& b) {
            std::copy(a.begin(),a.end(),out);
            std::copy(b.begin(),b.end(),out+width);
            out+=2*width;
        };
        for(const auto& pair:topology)
            emit(get_or_make_waypoint(pair.first),get_or_make_waypoint(pair.second));
        return n;
    });
}

// Return the complete result count even if cap is too small. No branches are
// reordered. The caller may retry with that count as the next capacity.
ROAD_API int road_follow(const Map* map,const double* row,int mode,double distance,
                         double* out,int cap) noexcept {
    return query([&] {
        require(map && row && cap>=0 && (!cap || out),"Invalid follow query");
        const Point wp=unpack(*map,row);
        if(mode==2 || mode==3) {
            const auto next=mode==2?map->GetLeft(wp):map->GetRight(wp);
            if(next && cap) pack(*map,*next,out);
            return next?1:0;
        }
        require((mode==1 || mode==-1) && std::isfinite(distance) && distance>0.,
                "Expected mode +/-1 and positive distance");
        const auto next=mode==1?map->GetNext(wp,distance):map->GetPrevious(wp,distance);
        require(next.size()<=std::numeric_limits<int>::max(),"Too many waypoint branches");
        const int n=static_cast<int>(next.size());
        for(int i=0;i<std::min(n,cap);++i,out+=width) pack(*map,next[i],out);
        return n;
    });
}
