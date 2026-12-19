// Online term-by-term selection. This file does not link to the trace scorer.
// At serving time the only access to context coefficients is buy().
#include "neighbor.h"

namespace {
using namespace nn;

struct Option { float c; int i; };

inline bool better(const Option& a,const Option& b) {
    return ahead(a.c,a.i,b.c,b.i);
}

struct Current {
    int begin=0,n=0;
    float high[R];
    uint32_t opened[MaxWidth];
    int pairs=0,distinct=0;
    double value=0;
    void start(const Inputs& q,int g) {
        begin=q.data.end[g];
        n=q.data.end[g+1]-begin;
        std::fill_n(opened,n,uint32_t(0));
        for(int j=0;j<R;++j) high[j]=q.start(g,j);
    }
    void buy(const Inputs& q,const Option& x,int j,uint32_t bit) {
        auto& mask=opened[x.i];
        check(!(mask & bit));
        distinct+=int(!mask);
        mask|=bit;
        ++pairs;
        high[j]=std::max(high[j],q.detail(begin+x.i,j,x.c));
    }
    static bool eligible(float a,float c,int t) {
        // Promotion to double before subtraction is part of the rule.
        return (double(a)-double(c))*65536<=t;
    }
    template<int mode,bool is_second>
    void calculate(const Inputs& q,int g,int t,int first,int form) {
        if(!is_second) start(q,g);
        Option local[MaxWidth];
        double sum=0;
        for(int j=0;j<R;++j) {
            uint32_t bit=uint32_t(1)<<j;
            int count=0;
            float bound=q.start(g,j);
            Option top{-std::numeric_limits<float>::infinity(),-1};
            for(int i=0;i<n;++i) {
                float c=q.cheap(begin+i,j);
                if constexpr(mode==Band) bound=std::max(bound,c);
                if(is_second && (opened[i]&bit)) continue;
                if constexpr(mode==Live) {
                    if(!eligible(high[j],c,t)) continue;
                    if(c>top.c) top={c,i};
                }
                local[count++]={c,i};
            }
            if constexpr(mode==Rank) {
                int k=std::min(n,t)-(is_second ? std::min(n,first) : 0);
                if(k<count && k>0) std::nth_element(local,local+k,local+count,better);
                for(int l=0;l<k;++l) buy(q,local[l],j,bit);
            } else if constexpr(mode==Band) {
                for(int l=0;l<count;++l)
                    if(eligible(bound,local[l].c,t)) buy(q,local[l],j,bit);
            } else if(count) {
                if(form==1) {
                    // The strongest unopened center is always a mandatory
                    // purchase if any candidate passed the initial bound.
                    buy(q,top,j,bit);
                    int left=0;
                    for(int l=0;l<count;++l) {
                        Option a=local[l];
                        if(a.i!=top.i && eligible(high[j],a.c,t)) local[left++]=a;
                    }
                    count=left;
                }
                if(form==2) {
                    std::make_heap(local,local+count,[](auto x,auto y){return better(y,x);});
                    while(count && eligible(high[j],local[0].c,t)) {
                        buy(q,local[0],j,bit);
                        std::pop_heap(local,local+count,[](auto x,auto y){return better(y,x);});
                        --count;
                    }
                } else {
                    std::sort(local,local+count,better);
                    for(int l=0;l<count && eligible(high[j],local[l].c,t);++l)
                        buy(q,local[l],j,bit);
                }
            }
            sum+=high[j];
        }
        value=sum/R+q.bias[g];
        check(std::isfinite(value));
    }
    template<bool second> void update(const Inputs& q,int g,const Plan& plan,int form) {
        int t=second ? plan.t : plan.first;
        switch(plan.mode) {
            case Live: calculate<Live,second>(q,g,t,plan.first,form);break;
            case Band: calculate<Band,second>(q,g,t,plan.first,form);break;
            case Rank: calculate<Rank,second>(q,g,t,plan.first,form);break;
        }
    }
};

struct Online : Record {
    using Record::Record;

    F lookup(F projection,int bits) const {
        check(bits==8 && projection.ndim()==2 && projection.shape(0)==8*width &&
              projection.shape(1)==R);
        F table({width,256,R});
        for(int j=0;j<width;++j) {
            auto* p=table.mutable_data()+j*256*R;
            std::fill_n(p,R,0.f);
            for(int i=0;i<8;++i) {
                auto* v=projection.data()+(8*j+i)*R;
                int span=(1<<i)*R;
                for(int x=0;x<span;x+=R) {
                    for(int k=0;k<R;++k) {
                        float delta=0.5f*v[k];
                        p[x+span+k]=p[x+k]+delta;
                        p[x+k]-=delta;
                    }
                }
            }
        }
        return table;
    }

    py::tuple serve(I ids,I raw,int cut,int form,F c,F a,F markers,D bias,F table) const {
        Inputs q(*this,c,a,markers,bias,table);
        check(raw.ndim()==1 && raw.size()==4 && cut>=0 && cut<3 &&
              ids.ndim()==1 && ids.size()==M[cut] && form>=0 && form<=2);
        Plan plan(raw.data());
        int k=K[cut],m=M[cut],b=plan.u ? count(k,plan.u) : m;
        auto address=ids.data();
        int pool[MaxMenu];
        for(int i=0;i<m;++i) {
            check(address[i]>=0 && address[i]<groups);
            pool[i]=address[i];
        }
        std::sort(pool,pool+m);
        for(int i=1;i<m;++i) check(pool[i-1]<pool[i]);
        std::iota(pool,pool+m,0);
        std::vector<Current> v(m);
        I bill(8);
        int* work=bill.mutable_data();
        std::fill_n(work,8,0);
        auto cmp=[&](int i,int j){
            return ahead(v[i].value,address[i],v[j].value,address[j]);
        };
        for(int i=0;i<m;++i) {
            v[i].update<false>(q,address[i],plan,form);
            work[0]+=v[i].n;
            work[3]+=v[i].pairs;
            work[4]+=v[i].distinct;
        }
        if(plan.u) {
            std::nth_element(pool,pool+b,pool+m,cmp);
            if(plan.t>plan.first) {
                for(int j=0;j<b;++j) {
                    int i=pool[j];
                    v[i].update<true>(q,address[i],plan,form);
                }
            }
        }
        std::partial_sort(pool,pool+k,pool+b,cmp);
        I result(k);
        D value(k);
        for(int j=0;j<k;++j) {
            result.mutable_data()[j]=address[pool[j]];
            value.mutable_data()[j]=v[pool[j]].value;
        }
        for(auto& row:v) {
            work[1]+=row.pairs;
            work[2]+=row.distinct;
            work[5]+=int(row.distinct>0);
        }
        work[6]=b;
        work[7]=plan.u && plan.first<plan.t ? 2 : 1;
        return py::make_tuple(result,value,bill);
    }
};
}

PYBIND11_MODULE(_neighbor_live,m) {
    py::class_<Online>(m,"Record")
        .def(py::init<nn::I,nn::I,int,nn::B,nn::F,nn::F>())
        .def("size",&Online::size)
        .def("lookup",&Online::lookup)
        .def("serve",&Online::serve);
}
