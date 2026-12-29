// Deserialize individual CARLA cooked geometry streams with the unmodified PhysX SDK.
#include <PxPhysicsAPI.h>
#include <extensions/PxDefaultStreams.h>
#include <vector>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <io.h>
using namespace physx;

struct Errors : PxErrorCallback {
    void reportError(PxErrorCode::Enum, const char* text, const char*, int) override {
        fprintf(stderr,"%s\n",text);
    }
};
static void send(const void* data, size_t n) {
    if (fwrite(data,1,n,stdout)!=n) exit(9);
}
int main(){
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
    PxDefaultAllocator alloc;
    Errors errors;
    auto* f=PxCreateFoundation(PX_FOUNDATION_VERSION,alloc,errors);
    if(!f)return 1;
    PxTolerancesScale scale;scale.length=100;scale.speed=1000;
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*f,scale);
    if(!sdk)return 2;
    PxU32 n;
    while(fread(&n,4,1,stdin)==1){
        if(n<32 || n>512u*1024u*1024u)return 3;
        std::vector<PxU8> bytes(n);
        if(fread(bytes.data(),1,n,stdin)!=n)return 4;
        PxDefaultMemoryInputData stream(bytes.data(),n);
        PxTriangleMesh* mesh=nullptr;
        PxConvexMesh* hull=nullptr;
        std::vector<PxU32> triangles,source,mtl;
        const PxVec3* vertices=nullptr;PxU32 count=0;
        if(!memcmp(bytes.data(),"NXS\1MESH",8)){
            mesh=sdk->createTriangleMesh(stream);
            if(!mesh)return 5;
            vertices=mesh->getVertices();count=mesh->getNbVertices();
            const void* ids=mesh->getTriangles();
            const bool small=mesh->getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
            const auto* remap=mesh->getTrianglesRemap();
            for(PxU32 i=0;i<mesh->getNbTriangles();i++){
                for(int j=0;j<3;j++)triangles.push_back(small?static_cast<const PxU16*>(ids)[3*i+j]:static_cast<const PxU32*>(ids)[3*i+j]);
                source.push_back(remap?remap[i]:0xffffffffu);
                mtl.push_back(mesh->getTriangleMaterialIndex(i));
            }
        }else if(!memcmp(bytes.data(),"NXS\1CVXM",8)){
            hull=sdk->createConvexMesh(stream);
            if(!hull)return 6;
            vertices=hull->getVertices();count=hull->getNbVertices();
            for(PxU32 p=0;p<hull->getNbPolygons();p++){
                PxHullPolygon face;
                if(!hull->getPolygonData(p,face))return 7;
                const PxU8* indices=hull->getIndexBuffer()+face.mIndexBase;
                for(PxU32 j=2;j<face.mNbVerts;j++){
                    triangles.insert(triangles.end(),{indices[0],indices[j-1],indices[j]});
                    source.push_back(p);mtl.push_back(65535);
                }
            }
        }else return 8;
        const PxU32 header[]={stream.tell(),count,PxU32(source.size())};
        send(header,sizeof(header));
        static_assert(sizeof(PxVec3)==12,"Unexpected layout");
        send(vertices,12*count);send(triangles.data(),4*triangles.size());
        send(source.data(),4*source.size());send(mtl.data(),4*mtl.size());
        if(hull){
            PxReal mass; PxMat33 tensor; PxVec3 com;
            hull->getMassInformation(mass,tensor,com);
            send(&mass,4);send(&com,12);
            for(int i=0;i<3;i++)send(&tensor[i],12);
        }
        if(mesh)mesh->release();
        if(hull)hull->release();
    }
    sdk->release();f->release();
    return 0;
}
