#include "atlas.hpp"
#include "kernels.cuh"

static_assert(sizeof(dc::Job)==30*sizeof(void*)+64+88+16);
static_assert(sizeof(dc::Past)==24 && sizeof(dc::Layer)==16 && sizeof(dc::MapIndex)==32);

namespace {
void run(const std::string& selection,py::tuple buffers,py::tuple sizes,py::tuple scales) {
    if(buffers.size()!=30 || sizes.size()!=8 || scales.size()!=8)
        throw std::invalid_argument("Expected decision buffers, dimensions and scale");
    // Only the Python encoder creates the packed map and frame layout.
    // Bind the actual arrays on CPU rather than exposing host pointer values.
    dc::Job w{};
    auto dim=[&](int i){return sizes[i].cast<int>();};
    auto val=[&](int i){return scales[i].cast<float>();};
    int n=w.n=dim(0),a=w.a=dim(1),h=w.h=dim(2),C=w.channels=dim(3);
    int p=w.p=dim(4),t=w.t=dim(5);
    w.threads=dim(6);
    w.selected=dim(7);
    if(n<1||a<1||h<0||h%8||p<1||t<1||w.threads<1||w.threads>64 ||
       w.selected!=int(!selection.empty()) ||
       (w.selected ? (C<1||C>88||int(selection.size())!=C) : (C!=88&&C!=48&&C!=16)) ||
       n>65536 || a>4096 || p>4096 || t>128 || h>1024 ||
       int64_t(n)*a*t*4>INT32_MAX || int64_t(n)*h*h*C>INT32_MAX ||
       int64_t(n)*p*16>INT32_MAX)throw std::invalid_argument("Invalid decision shape");
    if(w.selected)for(int j=0;j<C;++j){
        unsigned char id=selection[j];
        if(id>=88 || w.wants(id))throw std::invalid_argument("Invalid or duplicate decision channel");
        w.plane[j]=id;
        w.bits[id/64]|=1ULL<<(id%64);
    }
    w.mpp=val(0);w.cell=val(1);w.gate=val(2);w.box_x=val(3);w.box_y=val(4);
    w.box_l=val(5);w.box_w=val(6);w.box_h=val(7);
    int i=0;
    auto buffer=[&](auto& ptr,int64_t bytes) {
        auto b=py::cast<py::array>(buffers[i++]);
        using Ptr=std::remove_reference_t<decltype(ptr)>;
        if(!(b.flags()&py::array::c_style) || b.nbytes()<bytes ||
           (!std::is_const_v<std::remove_pointer_t<Ptr>> && !b.writeable()))
            throw std::invalid_argument("Decision buffer layout mismatch");
        ptr=reinterpret_cast<Ptr>(const_cast<void*>(b.data()));
    };
    int64_t N=n,A=a,H=h;
    buffer(w.map,N*32);buffer(w.offset,4);buffer(w.layer,0);buffer(w.lanes,0);buffer(w.trace,64);
    buffer(w.frame,N*80);buffer(w.raw,N*A*40);buffer(w.ids,N*A*8);buffer(w.flags,N*A*4);
    buffer(w.ego,N*64);buffer(w.history,N*t*28);buffer(w.route,N*p*64);buffer(w.route_valid,N*p);
    buffer(w.actors,N*A*40);buffer(w.mask,N*A);buffer(w.previous,N*A*t*16);buffer(w.valid,N*A*t);
    buffer(w.ring,N*A*t*24);
    const int words=(a+31)/32;
    const int tilecount=(h/8)*(h/8)*words;
    buffer(w.tiles,N*tilecount*4);buffer(w.bev,N*C*H*H);buffer(w.sample,N*H*H*4);
    buffer(w.inside,N*H*H);
    buffer(w.lane_row,N*H*H*4);
    buffer(w.map_bits,N*H*H*4);
    buffer(w.seen_ids,N*A*8);buffer(w.seen_flags,N*A*4);buffer(w.vehicle_lights,N*A*4);
    buffer(w.ego_history,N*t*28);
    buffer(w.signal_codes,N*(A+1)*4);
    buffer(w.vehicle_signals,N*(A+1)*16);
    py::gil_scoped_release release;
    #pragma omp parallel for schedule(static) num_threads(w.threads) if(w.threads>1)
    for(int e=0;e<n;e++){
        if(w.frame[e*20+13]==0)continue;
        if(h)std::fill(w.tiles+e*tilecount,w.tiles+(e+1)*tilecount,0U);
        dc::update_ego(w,e);
        for(int j=0;j<a;j++)dc::store_pose(w,e*a+j);
        for(int j=0;j<a;j++)dc::project_actors(w,e*a+j);
        for(int j=e*h*h;j<(e+1)*h*h;j++){
            if(w.selected)dc::raster_selected(w,j);
            else if(C==88)dc::rasterize<88>(w,j);
            else if(C==48)dc::rasterize<48>(w,j);else dc::rasterize<16>(w,j);
        }
    }
}
}

PYBIND11_MODULE(_decision,m){
    m.attr("abi")=4;
    m.attr("max_channels")=88;
    m.attr("select_channels")=true;
    m.def("_run",[](py::tuple b,py::tuple d,py::tuple s){run("",b,d,s);});
    m.def("_run",&run);
    py::class_<dc::Atlas>(m,"Atlas")
        .def(py::init<int,int,double,double,double>())
        .def("patches",&dc::Atlas::patches)
        .def("triangles",&dc::Atlas::triangles)
        .def("finalize",&dc::Atlas::finalize);
}
