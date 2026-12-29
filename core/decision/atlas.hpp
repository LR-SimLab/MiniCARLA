// Bake route-local 3D coverage once. Reuses the CARLA lane ordering and
// PhysX mesh vertices, including separate heights at coincident XY positions.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
namespace py=pybind11;

namespace dc {
using Matrix=py::array_t<float,py::array::c_style|py::array::forcecast>;

struct Span { float lo,hi; int bits, lane; };
static_assert(sizeof(Span)==16);
struct Vertex { double x,y,z; };

class Atlas {
    struct Node { Span s; int next; };
    std::vector<int> heads;
    std::vector<Node> data;
    double x0,y0,dx;
    int nx,ny;

    void push(int x,int y,Span v) {
        auto &head=heads[y*nx+x];
        for(int i=head;i!=-1;i=data[i].next){
            auto &s=data[i].s;
            // Collapse repeated faces of a surface. Never join distinct
            // heights across gaps such as a canopy above an open roadway.
            if(s.bits==v.bits && s.lane==v.lane && s.lo<=v.hi+.005f && s.hi>=v.lo-.005f){
                s.lo=std::min(s.lo,v.lo);
                s.hi=std::max(s.hi,v.hi);
                return;
            }
        }
        if(data.size()>=8000000)throw std::length_error("Excessive static map coverage");
        data.push_back({v,head});
        head=int(data.size())-1;
    }
    int ix(double x) const {return int(std::clamp(std::floor((x-x0)/dx),-1.,double(nx)));}
    int iy(double y) const {return int(std::clamp(std::floor((y-y0)/dx),-1.,double(ny)));}

    // Sutherland-Hodgman clipping preserves the Z range actually present in
    // the queried cell, even on a slanted face or a vertical wall.
    static int clip(const Vertex *src,int n,Vertex *dst,int axis,double edge,int sign) {
        if(!n)return 0;
        int m=0;
        auto dist=[=](Vertex v){return sign*((axis?v.y:v.x)-edge);};
        Vertex a=src[n-1];
        double da=dist(a);
        for(int k=0;k<n;k++){
            Vertex b=src[k];
            double db=dist(b);
            if((da<0)!=(db<0)){
                double t=da/(da-db);
                dst[m++]={a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),a.z+t*(b.z-a.z)};
            }
            if(db>=0)dst[m++]=b;
            a=b;da=db;
        }
        return m;
    }
    static void validate(const Matrix& a, int width) {
        if(a.ndim()!=2 || a.shape(1)!=width)throw std::invalid_argument("Invalid geometry layout");
        for(py::ssize_t i=0;i<a.size();++i)
            if(!std::isfinite(a.data()[i]) || std::abs(a.data()[i])>1.e8f)
                throw std::invalid_argument("Invalid map coordinate or attribute");
    }
public:
    Atlas(int w,int h,double x,double y,double step):x0(x),y0(y),dx(step),nx(w),ny(h) {
        if(w<1 || h<1 || (int64_t)w*h>8000000 || !(dx>=.05&&dx<=1) ||
           !std::isfinite(x)|| !std::isfinite(y))throw std::invalid_argument("Invalid route map size");
        heads.resize(size_t(w)*h,-1);
    }
    // [x,y,z,cos,sin,back,front,half_width,tan(pitch),flags,lane,
    //  left_type,left_color,left_width,right_type,right_color,right_width].
    void patches(const Matrix& rows) {
        validate(rows,17);
        py::gil_scoped_release release;
        for(int k=0;k<rows.shape(0);++k) {
            const float *r=rows.data()+k*17;
            const double c=r[3],s=r[4],h=r[7],l=std::max(r[5],r[6]);
            if(h<=0 || l<=0) continue;
            double rx=std::abs(c)*l+std::abs(s)*h,ry=std::abs(s)*l+std::abs(c)*h;
            int xs=std::max(ix(r[0]-rx),0),xe=std::min(ix(r[0]+rx),nx-1);
            int ys=std::max(iy(r[1]-ry),0),ye=std::min(iy(r[1]+ry),ny-1);
            const int lane=int(r[10]);
            for(int y=ys;y<=ye;y++)for(int x=xs;x<=xe;x++){
                double px=x0+(x+.5)*dx-r[0],py=y0+(y+.5)*dx-r[1];
                double u=px*c+py*s,v=py*c-px*s;
                if(u < -r[5] || u>r[6] || std::abs(v)>h)continue;
                float height=float(r[2]+u*r[8]);
                int f=int(r[9]);
                if(lane>=0){
                    const float* mark=r+(v<0?11:14);
                    if(h-std::abs(v)<=std::max(double(mark[2])*.5,dx*1.15)){
                        // carla::road::element::LaneMarking::Type. Mixed
                        // double lines carry both solid and broken features.
                        int kind=int(mark[0]);
                        if(kind>=1 && kind<=7)f|=1<<10;
                        if(kind>=2 && kind<=5)f|=1<<11;
                        if(kind==1 || (kind>=4 && kind<=6))f|=1<<12;
                        if(kind>=1 && kind<=7 && mark[1]==4)f|=1<<13;
                        if(kind==9)f|=1<<14;
                    }
                }
                push(x,y,{height,height,f,lane});
            }
        }
    }
    // Unindexed triangles in world metres, followed by a bit mask.
    void triangles(const Matrix& rows){
        validate(rows,10);
        py::gil_scoped_release release;
        for(int k=0;k<rows.shape(0);k++){
            const float* r=rows.data()+k*10;
            Vertex a[12]={{r[0],r[1],r[2]},{r[3],r[4],r[5]},{r[6],r[7],r[8]}};
            int xs=std::max(ix(std::min({r[0],r[3],r[6]})),0);
            int xe=std::min(ix(std::max({r[0],r[3],r[6]})),nx-1);
            int ys=std::max(iy(std::min({r[1],r[4],r[7]})),0);
            int ye=std::min(iy(std::max({r[1],r[4],r[7]})),ny-1);
            if(xe<xs||ye<ys)continue;
            Vertex b[12],c[12],d[12];
            for(int y=ys;y<=ye;++y){
                int n=clip(a,3,b,1,y0+y*dx,1);
                n=clip(b,n,c,1,y0+(y+1)*dx,-1);
                if(!n)continue;
                double sx=c[0].x,ex=sx;
                for(int j=1;j<n;j++){sx=std::min(sx,c[j].x);ex=std::max(ex,c[j].x);}
                for(int x=std::max(xs,ix(sx));x<=std::min(xe,ix(ex));++x){
                    int m=clip(c,n,b,0,x0+x*dx,1);
                    m=clip(b,m,d,0,x0+(x+1)*dx,-1);
                    if(m==0)continue;
                    double lo=d[0].z,hi=lo;
                    for(int j=1;j<m;j++){lo=std::min(lo,d[j].z);hi=std::max(hi,d[j].z);}
                    push(x,y,{float(lo),float(hi),int(r[9]),-1});
                }
            }
        }
    }
    py::tuple finalize(){
        py::array_t<int> offsets(heads.size()+1);
        py::array_t<int> spans({int(data.size()),4});
        int n=0;
        int *dst=spans.mutable_data(),*start=offsets.mutable_data();
        for(size_t k=0;k<heads.size();k++){
            start[k]=n;
            for(int i=heads[k];i!=-1;i=data[i].next){
                std::memcpy(dst+4*n++,&data[i].s,sizeof(Span));
            }
        }
        start[heads.size()]=n;
        return py::make_tuple(offsets,spans);
    }
};
} // namespace dc
