// Compare a compiled greedy selector, exact expected overlap and five stopping tests.
#include "beech_solve.h"

namespace beech {
struct Reader{
    std::vector<Page> pages;
    Rates cost;
    int add(I steps,I doc,I internal,I ptr,I one){
        pages.emplace_back(steps,doc,internal,ptr,one);
        return int(pages.size())-1;
    }
    const Page& get(int k)const {
        check(k>=0 && size_t(k)<pages.size());
        return pages[k];
    }
    py::array_t<int> display(int k)const{return get(k).display();}
    size_t bytes()const{
        size_t used=0;
        for(const auto& row:pages)used+=row.bytes();
        return used;
    }
    size_t retained()const{
        size_t used=sizeof(Reader)+pages.capacity()*sizeof(Page);
        for(const auto& row:pages)used+=row.retained();
        return used;
    }
    static void valid(V input,F temperature,int depth){
        check(input.ndim()==3 && input.shape(0)>0 && input.shape(0)<1000001 &&
              input.shape(1)>0 && input.shape(1)<=N && input.shape(2)==2);
        check(temperature.ndim()==1 && temperature.size()>0 &&
              input.shape(0)%temperature.size()==0 && depth>=1 && depth<=25);
    }
    py::array_t<Cost> answer(I map,V input,F temperature,int mode,int depth)const{
        valid(input,temperature,depth);
        check(mode>=0 && mode<=6 && map.ndim()==1 && map.size()==input.shape(0));
        int m=int(input.shape(0)),n=int(input.shape(1));
        py::array_t<Cost> out({m,Metrics});
        Cost* data=out.mutable_data();
        std::fill(data,data+size_t(m)*Metrics,0);
        auto s=std::make_unique<Support>();
        Field h;
        for(int i=0;i<m;++i){
            Cost* row=data+i*Metrics;
            const float* y=input.data()+size_t(i)*n*2;
            if(mode){
                auto& page=get(map.data()[i]);
                for(int j=page.n;j<n;++j)
                    check(y[2*j]==-std::numeric_limits<float>::infinity() && y[2*j]==y[2*j+1]);
            }
            s->enumerate(y,n,!mode);
            row[3]=s->total;
            int k=s->best;
            if(mode){
                const auto& text=get(map.data()[i]);
                s->accumulate(temperature.data()[i%temperature.size()],depth);
                k=h.solve(text,*s,cost,mode,row);
            }
            row[0]=s->row[k].left;row[1]=s->row[k].right+1;
        }
        return out;
    }
    py::array_t<Count> masses(V input,F temperature,int depth)const{
        valid(input,temperature,depth);
        int m=int(input.shape(0)),n=int(input.shape(1));
        check(m<=256);
        py::array_t<Count> out({m,n,K});
        Count* data=out.mutable_data();
        std::fill(data,data+size_t(m)*n*K,0);
        auto s=std::make_unique<Support>();
        for(int i=0;i<m;++i){
            s->enumerate(input.data()+size_t(i)*n*2,n);
            s->accumulate(temperature.data()[i%temperature.size()],depth);
            s->tickets();
            for(int j=0;j<s->nb;++j){
                const auto& t=s->row[s->positive[j]];
                data[(size_t(i)*n+t.left)*K+t.right-t.left]=t.weight;
            }
        }
        return out;
    }
};
}
PYBIND11_MODULE(_beech,m){
    using beech::Reader;
    pybind11::class_<Reader>(m,"Reader")
      .def(pybind11::init<>())
      .def("add",&Reader::add)
      .def("display",&Reader::display)
      .def("bytes",&Reader::bytes)
      .def("retained",&Reader::retained)
      .def("answer",&Reader::answer)
      .def("masses",&Reader::masses);
}
