"""Build the private component overlap filter from the authorized UE checkout."""
import hashlib
import json
from pathlib import Path
import re
import sys
from ue_physics import COMMIT,git,sha256

BASE="Engine/Source/Runtime/Engine/"
QUERY=BASE+"Private/PhysicsEngine/CollisionQueryFilterCallback.cpp"
FILTER=BASE+"Public/Physics/PhysicsFiltering.h"
TYPES=BASE+"Classes/Engine/EngineTypes.h"
PARAMS=BASE+"Public/CollisionQueryParams.h"


def build(out):
    if git("rev-parse","HEAD")!=COMMIT:raise ValueError("Unexpected UE revision")
    files={f:git("rev-parse",COMMIT+":"+f) for f in (QUERY,FILTER,TYPES,PARAMS)}
    if files[QUERY]!="20cab2a870661f9d62ffc4c47ff91f52e3724bca":
        raise ValueError("Unexpected UE query filter")
    sources={f:git("cat-file","blob",oid).splitlines() for f,oid in files.items()}
    def extract(path,first,last):
        return f'#line {first} "{path}"\n'+"\n".join(sources[path][first-1:last])+"\n"
    channels=re.findall(r'^\s*(ECC_\w+)\s+UMETA',extract(TYPES,705,751),re.M)
    if channels.index("ECC_Vehicle")!=6 or channels.index("ECC_OverlapAll_Deprecated")!=32:
        raise ValueError("Unexpected channel packing")
    # Translate host storage and dispatch only. The query kind and hit enum
    # never cross the ABI. Match the original ordering used by FMath::Min.
    calc=extract(QUERY,19,88).replace("FCollisionQueryFilterCallback::","")
    pre=extract(QUERY,175,185).replace("FCollisionQueryFilterCallback::","")
    pre=pre.replace("(PreFilterReturnValue = ECollisionQueryHitType::None)","ECollisionQueryHitType::None")
    if not all(v in calc for v in ("GetCollisionChannelAndExtraFilter","FMath::Min")) or "CalcQueryHitType" not in pre:
        raise ValueError("Unexpected component overlap filter")
    content="""#pragma once
namespace carla426::spawn {
using FMaskFilter = PxU8;
enum class ECollisionQuery { TraceQuery, ObjectQuery };
enum class ECollisionQueryHitType { None, Touch, Block };
struct FCollisionFilterData { uint32 Word0, Word1, Word2, Word3; };
namespace FMath { template<class T> inline T Min(T a,T b){return std::min(a,b);} }
""" + f"""constexpr uint32 ECC_Vehicle={channels.index("ECC_Vehicle")};
constexpr uint32 ECC_OverlapAll_Deprecated={channels.index("ECC_OverlapAll_Deprecated")};
""" + extract(PARAMS,12,12) + extract(FILTER,126,137) + calc + """
#undef ECC_TO_BITFIELD
inline ECollisionQueryHitType query(const PxFilterData& q,const PxFilterData& s,uint32 channel=ECC_Vehicle) {
    const FCollisionFilterData FilterData{uint32(ECollisionQuery::TraceQuery),q.word1,q.word2,
        CreateChannelAndFilter(channel,FMaskFilter(q.word3>>(32-NumExtraFilterBits)))|EPDF_SimpleCollision};
    const FCollisionFilterData ShapeFilter{s.word0,s.word1,s.word2,s.word3};
""" + pre + """
    return Result;
}
inline bool blocks(const PxFilterData& q,const PxFilterData& s){
    return query(q,s)==ECollisionQueryHitType::Block;
}
}
"""
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(content,encoding="utf8")
    meta=dict(commit=COMMIT,blobs=files,header=sha256(out),
              ranges={"channel":[126,137],"calc":[19,88],"complexity":[175,185]},
              calc_sha256=hashlib.sha256(calc.encode()).hexdigest())
    out.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf8")


if __name__=="__main__":build(Path(sys.argv[1]))
