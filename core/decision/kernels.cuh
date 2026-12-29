// Shared CPU/CUDA code. Reads sampled CARLA maps and actor snapshots only.
// No random state, controllers, physics or collision decisions are advanced.
#ifdef __CUDACC_RTC__
#define DCFN __device__ __forceinline__
#else
#define DCFN inline
#endif
namespace dc {
struct Layer { float lo,hi; int bits,lane; };
struct Past { long long id; float x,y,z,yaw; };
struct MapIndex { int x,y,w,h,base,lane,path,count; };
struct Job {
    const MapIndex *map;
    const int *offset;
    const Layer *layer;
    const float *lanes,*trace;
    const float *frame,*raw;
    const long long *ids;
    const int *flags;
    float *ego,*history,*route;
    unsigned char *route_valid;
    float *actors;
    unsigned char *mask;
    float *previous;
    unsigned char *valid;
    Past *ring;
    unsigned *tiles;
    unsigned char *bev;
    int *sample;
    unsigned char *inside;
    int *lane_row,*map_bits;
    long long *seen_ids;
    int *seen_flags,*vehicle_lights;
    float *ego_history;
    const int *signal_codes;
    int *vehicle_signals;
    int n,a,h,channels,p,t,threads,selected;
    float mpp,cell,gate,box_x,box_y,box_l,box_w,box_h;
    unsigned char plane[88];
    unsigned long long bits[2];
    DCFN bool wants(int id) const { return (bits[id/64]>>(id%64))&1u; }
    // All callers pass constant intervals within a single 64-bit word.
    template<int First,int Last>
    DCFN bool any() const {
        static_assert(First<=Last && First/64==Last/64 && Last<88);
        return (bits[First/64] & (~0ULL << (First%64)) & (~0ULL >> (63-Last%64)))!=0;
    }
    DCFN bool footprints() const {
        return any<4,11>() || any<13,14>() || any<17,19>() || any<36,37>() ||
               any<48,59>() || any<84,87>();
    }
    DCFN bool actor_trail(int kind) const {
        return kind>=1 && kind<=3 &&
               (wants(16) || wants(60+kind) || wants(64+kind) || wants(68+kind));
    }
};
DCFN float sq(float a){return a*a;}
DCFN float angle(float yaw){return atan2f(sinf(yaw),cosf(yaw));}
DCFN float bound(float v,float lo,float hi){return fminf(fmaxf(v,lo),hi);}
DCFN unsigned char byte(float v){return (unsigned char)bound(v,1.f,255.f);}
DCFN unsigned char sign8(float v){return byte(128.f+127.f*v);}
DCFN unsigned char on(bool v){return v?255:0;}
DCFN const float* point(const Job& w,int e,int j){
    auto &m=w.map[e];
    return w.trace+16*(m.path+(j<0?0:(j>=m.count?m.count-1:j)));
}
DCFN float along(const float *r,float x,float y) {
    return (x-r[0])*cosf(r[3])+(y-r[1])*sinf(r[3]);
}
DCFN float offset_right(const float *r,float x,float y){
    return (y-r[1])*cosf(r[3])-(x-r[0])*sinf(r[3]);
}
// Track the reference deck along the connected planner path. A crossing
// route at a different elevation must not move the query to its deck.
DCFN const float* reference(const Job& w,int e,const float* f,float x,float y){
    auto &m=w.map[e];
    int j=int(f[10]);
    const float *r=point(w,e,j);
    for(int k=0;k<2;++k){
        j=int(bound(j+along(r,x,y)+.5f,0.f,float(m.count-1)));
        r=point(w,e,j);
    }
    return r;
}
// Index 0 per scene is the ego. Other entries use the same observation
// slots and deck visibility as ActorStore. Code 0 is missing, distinct
// from an observed Green or Unknown phase, or Red without a linked light.
DCFN void vehicle_signal(const Job& w,int i,bool seen) {
    const unsigned code=seen?(unsigned)w.signal_codes[i]:0u;
    auto *out=w.vehicle_signals+4LL*i;
    out[0]=code!=0;
    out[1]=int((code>>3)&1u);
    out[2]=code?int(code&7u)-1:4;
    out[3]=-int(code>>4);
}
DCFN void update_ego(const Job& w,int e) {
    auto *f=w.frame+20*e;
    if(f[13]==0)return;
    vehicle_signal(w,e*(w.a+1),true);
    auto *h=w.history+7*e*w.t;
    float c=cosf(f[3]),s=sinf(f[3]);
    float speed=sqrtf(sq(f[4])+sq(f[5]));
    auto *out=w.ego+16*e;
    float accel=f[14]?0.f:(speed-out[12])*20.f;
    for(int k=0;k<w.t;k++){
        auto *src=(f[14]||k+1==w.t)?f:h+7*(k+1);
        for(int j=0;j<7;j++)h[7*k+j]=src[j];
        auto *dst=w.ego_history+(e*w.t+k)*7;
        float dx=src[0]-f[0],dy=src[1]-f[1];
        dst[0]=c*dx+s*dy;dst[1]=c*dy-s*dx;dst[2]=src[2]-f[2];
        dst[3]=angle(src[3]-f[3]);
        dst[4]=src[4]*c+src[5]*s;dst[5]=src[5]*c-src[4]*s;dst[6]=src[6];
    }
    int cur=int(f[10]);
    auto *road=point(w,e,cur);
    float length=point(w,e,w.map[e].count-1)[12];
    float progress=bound(road[12]+along(road,f[0],f[1]),0.f,length);
    out[0]=c*f[4]+s*f[5];out[1]=c*f[5]-s*f[4];out[2]=f[6];
    out[3]=offset_right(road,f[0],f[1]);out[4]=angle(f[3]-road[3]);out[5]=f[11];
    for(int i=0;i<3;i++)out[6+i]=f[7+i];
    out[9]=progress;out[10]=length-progress;out[11]=accel;out[12]=speed;
    out[13]=road[7];out[14]=road[4];out[15]=road[6];
    for(int i=0;i<w.p;i++){
        int j=cur+i+1;
        auto *q=point(w,e,j);
        auto *d=w.route+16*(e*w.p+i);
        float dx=q[0]-f[0],dy=q[1]-f[1];
        d[0]=c*dx+s*dy;d[1]=c*dy-s*dx;d[2]=angle(q[3]-f[3]);d[3]=q[4];d[4]=q[2]-f[2];
        for(int k=5;k<16;k++)d[k]=q[k];
        d[12]-=progress;
        w.route_valid[e*w.p+i]=(j<w.map[e].count);
    }
}
DCFN void store_pose(const Job& w,int i){
    int e=i/w.a,j=i%w.a;
    const float* f=w.frame+20*e;
    if(!f[13])return;
    Past* page=w.ring+e*w.t*w.a+j;
    if(f[14])for(int k=0;k<w.t;k++)page[k*w.a].id=0;
    auto *v=w.raw+10*i;
    // The historical visibility decision belongs to the source frame and
    // its road deck, even if this actor later joins the ego's road.
    const bool seen=j<int(f[15]) && w.ids[i] &&
        fabsf(v[2]-reference(w,e,f,v[0],v[1])[2])<=w.gate;
    const long long uid=seen?w.ids[i]:0;
    const unsigned flags=seen?(unsigned)w.flags[i]:0u;
    w.seen_ids[i]=uid;
    vehicle_signal(w,i+e+1,seen);
    w.seen_flags[i]=int(flags&(1u|2u|32u|(1u<<21)|(1u<<22)));
    w.vehicle_lights[i]=(flags&(1u<<20))?-1:int(((flags>>9)&2047u)|((flags&1u)<<3));
    page[(int(f[12])%w.t)*w.a]={uid,v[0],v[1],v[2],v[3]};
}
DCFN void mark(const Job& w,int e,int j,float x,float y,float r) {
    int tiles=w.h/8,words=(w.a+31)/32;
    float row=w.h*.5f-x/w.mpp,col=w.h*.5f+y/w.mpp;
    r=r/w.mpp+1.f;
    if(row+r<0 || row-r>w.h || col+r<0 || col-r>w.h)return;
    int xs=int(fmaxf(0,(col-r)/8)),ys=int(fmaxf(0,(row-r)/8));
    int xe=int(fminf(tiles-1.f,(col+r)/8)),ye=int(fminf(tiles-1.f,(row+r)/8));
    for(int yy=ys;yy<=ye;yy++)for(int xx=xs;xx<=xe;xx++){
        unsigned *dst=w.tiles+((e*tiles+yy)*tiles+xx)*words+j/32;
        unsigned bit=1U<<(j%32);
#ifdef __CUDACC_RTC__
        atomicOr(dst,bit);
#else
        *dst|=bit;
#endif
    }
}
DCFN void project_actors(const Job& w,int i){
    int e=i/w.a,j=i%w.a;
    const float *f=w.frame+20*e;
    if(!f[13])return;
    auto *u=w.actors+i*10;
    auto *src=w.raw+i*10;
    auto *prior=w.previous+i*w.t*4;
    auto *valid=w.valid+i*w.t;
    for(int k=0;k<w.t;k++){
        valid[k]=0;
        for(int l=0;l<4;l++)prior[k*4+l]=0;
    }
    w.mask[i]=0;
    for(int k=0;k<10;k++)u[k]=0;
    long long uid=w.seen_ids[i];
    if(!uid)return;
    float c=cosf(f[3]),s=sinf(f[3]);
    float dx=src[0]-f[0],dy=src[1]-f[1],dz=src[2]-f[2];
    w.mask[i]=1;
    u[0]=c*dx+s*dy;u[1]=c*dy-s*dx;u[2]=dz;u[3]=angle(src[3]-f[3]);
    u[4]=src[4]*c+src[5]*s;u[5]=src[5]*c-src[4]*s;
    for(int k=6;k<10;k++)u[k]=src[k];
    if(w.h && (!w.selected || w.footprints())){
        float radius=sqrtf(sq(src[6])+sq(src[7]));
        if(src[8]==6.f)radius+=2.f*w.cell+.3f;
        mark(w,e,j,u[0],u[1],radius);
    }
    // Signal lines have no actor trajectory. A compacted slot may now contain
    // a different uid, so match the complete 64-bit identity on every page.
    if(uid<0 || src[8]>=4)return;
    for(int k=0;k<w.t;k++){
        int slot=(int(f[12])+1+k)%w.t;
        const Past *page=w.ring+(e*w.t+slot)*w.a;
        int b=j;
        if(page[b].id!=uid){
            for(b=0;b<w.a && page[b].id!=uid;b++){}
            if(b==w.a)continue;
        }
        auto r=page[b];
        float *q=prior+k*4;
        q[0]=(r.x-f[0])*c+(r.y-f[1])*s;q[1]=(r.y-f[1])*c-(r.x-f[0])*s;
        q[2]=r.z-f[2];q[3]=angle(r.yaw-f[3]);
        valid[k]=1;
        if(w.h && k+1<w.t && (w.selected?w.actor_trail(int(src[8])):w.channels>=48))
            mark(w,e,j,q[0],q[1],.6f);
    }
}
} // namespace dc

namespace dc {
struct Features {
    int flags;
    int lane;
    int segment;
    bool inside;
};
DCFN Features lookup(const Job& w,int e,const float *f,float x,float y){
    auto m=w.map[e];
    int ix=int(floorf(x/w.cell))-m.x,iy=int(floorf(y/w.cell))-m.y;
    Features result={0,-1,-1,false};
    if(ix<0||ix>=m.w||iy<0||iy>=m.h)return result;
    result.inside=true;
    int idx=m.base+iy*m.w+ix;
    int from=w.offset[idx],end=w.offset[idx+1];
    if(from==end)return result;
    auto *r=reference(w,e,f,x,y);
    float z=r[2],best=1.e30f;
    for(int i=from;i<end;++i){
        auto l=w.layer[i];
        if(l.lane<=-2){
            int j=-2-l.lane;
            if(j>=int(f[10]) && fabsf(l.lo-z)<=w.gate && (j>int(f[10])||along(f,x,y)>=0))
                if(result.segment<0 || j<result.segment)result.segment=j;
            continue;
        }
        if(l.bits&((1<<18)|(1<<24))){
            // Only surfaces within the vehicle's occupied height band.
            if(l.hi>=z-.12f && l.lo<=z+w.box_h)result.flags|=l.bits;
            continue;
        }
        if(fabsf(l.lo-z)>w.gate)continue;
        if(l.lane<0){result.flags|=l.bits;continue;}
        auto *lane=w.lanes+24*(m.lane+l.lane);
        float cost=sq(x-lane[0])+sq(y-lane[1])+4*sq(l.lo-z)+.2f*(1-cosf(lane[3]-r[3]));
        // Paint can be present on the shared boundary of either lane.
        const int boundary=(31<<10);
        result.flags|=l.bits&boundary;
        if(cost<best){
            best=cost;result.lane=m.lane+l.lane;
            result.flags=(result.flags&~(1|7<<7))|l.bits;
        }
    }
    return result;
}
template<int C,bool Selected=false>
DCFN void rasterize(const Job& w,int i){
    const int area=w.h*w.h,e=i/area,pos=i%area;
    auto *f=w.frame+20*e;
    if(!f[13])return;
    int row=pos/w.h,col=pos%w.h;
    float x=(w.h*.5f-row-.5f)*w.mpp,y=(col+.5f-w.h*.5f)*w.mpp;
    float c=cosf(f[3]),s=sinf(f[3]);
    float wx=f[0]+x*c-y*s,wy=f[1]+x*s+y*c;
    unsigned char pixel[C]={};
    auto map=lookup(w,e,f,wx,wy);
    int b=map.flags;
    w.inside[i]=map.inside;
    w.lane_row[i]=map.lane;
    w.map_bits[i]=b;
    w.sample[i]=-1;
    pixel[0]=on(b&1);pixel[1]=on(map.segment>=0);pixel[2]=on(b&(1<<10));
    pixel[7]=on(b&(1<<18));
    if(map.lane>=0){
        auto *lane=w.lanes+24*map.lane;
        w.sample[i]=int(lane[22]);
        if(lane[11])pixel[12]=byte(4*lane[5]);
        if constexpr(C>=48){
            if(!Selected || w.any<43,47>()){
                pixel[43]=byte(128.f+(lane[2]-f[2])*10.f);
                pixel[44]=sign8(cosf(lane[3]-f[3]));
                pixel[45]=sign8(sinf(lane[3]-f[3]));
                pixel[46]=byte(128.f+lane[6]*180.f);
                pixel[47]=on(lane[11]!=0);
            }
        }
    }
    if constexpr(C>=48){
        if(!Selected || w.any<20,35>() || w.any<82,83>()){
            pixel[20]=on(b&(1<<1));
            pixel[21]=on(b&(1<<6));
            for(int k=2;k<=5;k++)pixel[20+k]=on(b&(1<<k));
            for(int k=7;k<=9;k++)pixel[19+k]=on(b&(1<<k));
            for(int k=11;k<=17;k++)pixel[18+k]=on(b&(1<<k));
        }
        if(!Selected || w.any<38,42>())
            for(int k=19;k<=23;k++)pixel[19+k]=on(b&(1<<k));
        pixel[37]=on(b&(1<<26)); // geometry without a measured or simulated state
    }
    int tiles=w.h/8,words=(w.a+31)/32;
    const unsigned* tile=w.tiles+((e*tiles+row/8)*tiles+col/8)*words;
    const bool footprints=!Selected || w.footprints();
    const int used=(!footprints && !w.wants(16) && !w.any<61,63>() && !w.any<65,67>() && !w.any<69,71>())
                    ?0:(int(f[15])+31)/32;
    for(int k=0;k<used;k++){
        unsigned bits=tile[k];
        while(bits){
#ifdef __CUDACC_RTC__
            int bit=__ffs((int)bits)-1;
#else
            int bit=0;while((bits&(1u<<bit))==0)++bit;
#endif
            bits&=bits-1;
            int idx=e*w.a+k*32+bit;
            auto *v=w.actors+idx*10;
            float dx=x-v[0],dy=y-v[1],ca=cosf(v[3]),sa=sinf(v[3]);
            int kind=int(v[8]);
            if constexpr(C>=48){
                if(kind>=1 && kind<=3 && (!Selected || w.actor_trail(kind))){
                    for(int j=0;j<w.t-1;j++){
                        int n=idx*w.t+j;
                        auto *p=w.previous+4*n;
                        if(w.valid[n] && sq(x-p[0])+sq(y-p[1])<=.36f){
                            pixel[16]=(unsigned char)fmaxf(pixel[16],float(255*(j+1)/w.t));
                            if constexpr(C==88){
                                const int age=w.t-1-j;
                                if(age==4 || age==10 || age==20)
                                    pixel[60+4*(age==4?0:(age==10?1:2))+kind]=255;
                            }
                        }
                    }
                }
            }
            if(!footprints)continue;
            // Static stop lines are stored at atlas-cell centres. A coarse
            // BEV pixel may lie just outside the narrower live stop line but
            // still be in its atlas cell. Use the same reference footprint
            // when assigning a phase, without widening other actor boxes.
            float length=fmaxf(v[6],w.mpp*.52f),width=fmaxf(v[7],w.mpp*.52f);
            if(kind==6 && (b&(1<<26))){
                const float radius=w.cell*.7071068f;
                length=fmaxf(length,fmaxf(.3f,radius)+radius);
                width+=radius;
            }
            if(fabsf(ca*dx+sa*dy)>length || fabsf(ca*dy-sa*dx)>width)continue;
            if(kind==6){
                int phase=int(v[9]);
                if(phase>=0 && phase<3)pixel[9+phase]=255;
                if constexpr(C>=48){
                    if(phase==3)pixel[36]=255;
                    if(phase>3 || phase<0)pixel[37]=255;
                }
            }else if(kind>=1 && kind<=5){
                pixel[3+kind]=255;
                pixel[13]=byte(128.f+3*v[5]);pixel[14]=byte(128.f+3*v[4]);
                if constexpr(C>=48){
                    int flags=w.flags[idx];
                    if(flags&1)pixel[17]=255;
                    if(flags&2)pixel[18]=255;
                    if(flags&32)pixel[19]=255;
                    if constexpr(C==88){
                        if(flags&(1<<21))pixel[52]=255;
                        if(flags&(1<<22))pixel[53]=255;
                        if(kind<=3){
                            pixel[54]=sign8(ca);
                            pixel[55]=sign8(sa);
                        }
                        if((kind==1 || kind==3) && (!Selected || w.any<48,51>() || w.any<56,59>())){
                            const int lights=w.vehicle_lights[idx];
                            if(lights<0)pixel[51]=255;
                            else{
                                if(lights&32)pixel[48]=255;
                                if(lights&16)pixel[49]=255;
                                if(lights&64)pixel[50]=255;
                            }
                            const int *sig=w.vehicle_signals+4LL*(idx+e+1);
                            if(sig[0] && sig[1]){
                                pixel[56]=255;
                                if(sig[2]>=0 && sig[2]<3)pixel[57+sig[2]]=255;
                            }
                        }
                    }
                }
            }
        }
    }
    if constexpr(C>=48){
        if(pixel[9] || pixel[10] || pixel[11] || pixel[36])pixel[37]=0;
    }
    if constexpr(C==88){
        // Only paint the forward GRP segment on the selected road deck.
        // A route/stop-line overlap is a spatial cue, not a priority verdict.
        if(map.segment>=0 && (!Selected || w.any<72,87>())){
            const float* p=point(w,e,map.segment);
            const int command=int(p[7]);
            if(command>=1 && command<=6)pixel[71+command]=255;
            if(!Selected || w.any<78,81>()){
                pixel[78]=sign8(cosf(p[3]-f[3]));
                pixel[79]=sign8(sinf(p[3]-f[3]));
                pixel[80]=byte(1.f+4.f*fmaxf(0.f,p[12]+along(p,wx,wy)-w.ego[16*e+9]));
                if(p[14])pixel[81]=byte(4.f*p[5]);
            }
            pixel[82]=pixel[33];pixel[83]=pixel[34];
            pixel[84]=pixel[9];pixel[85]=pixel[10];pixel[86]=pixel[11];pixel[87]=pixel[37];
        }
    }
    if(fabsf(x-w.box_x)<=w.box_l && fabsf(y-w.box_y)<=w.box_w){
        pixel[3]=255;
        pixel[13]=byte(128+3*(f[5]*c-f[4]*s));pixel[14]=byte(128+3*(f[4]*c+f[5]*s));
    }
    const bool trail=!Selected || w.wants(15) || w.wants(60) || w.wants(64) || w.wants(68);
    for(int k=0;trail && k<w.t-1;++k){
        auto *h=w.history+(e*w.t+k)*7;
        if(sq(wx-h[0])+sq(wy-h[1])<1.f){
            pixel[15]=(unsigned char)(255*(k+1)/w.t);
            if constexpr(C==88){
                const int age=w.t-1-k;
                if(int(f[12])>=age && (age==4 || age==10 || age==20))
                    pixel[60+4*(age==4?0:(age==10?1:2))]=255;
            }
        }
    }
    if constexpr(Selected){
        // The scratch pixel retains hidden dependencies such as 9 -> 84.
        // Only requested NCHW planes exist in CPU or GPU observation memory.
        auto *dst=w.bev+e*w.channels*area+pos;
        for(int k=0;k<w.channels;k++)dst[k*area]=pixel[w.plane[k]];
    }else{
        auto *dst=w.bev+e*C*area+pos;
        for(int k=0;k<C;k++)dst[k*area]=pixel[k];
    }
}
DCFN void raster_selected(const Job& w,int i){ rasterize<88,true>(w,i); }
} // namespace dc
#ifdef __CUDACC_RTC__
#define DCKERNEL(name,op,count) extern "C" __global__ void name(dc::Job w){ \
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i<(count))dc::op(w,i);}
DCKERNEL(EgoHistory,update_ego,w.n)
DCKERNEL(ActorStore,store_pose,w.n*w.a)
DCKERNEL(ActorFeatures,project_actors,w.n*w.a)
DCKERNEL(DecisionBEV16,rasterize<16>,w.n*w.h*w.h)
DCKERNEL(DecisionBEV48,rasterize<48>,w.n*w.h*w.h)
DCKERNEL(DecisionBEV88,rasterize<88>,w.n*w.h*w.h)
DCKERNEL(DecisionBEVSelected,raster_selected,w.n*w.h*w.h)
#endif
#undef DCFN
