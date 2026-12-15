// Prices of every optimum for a row of alternating opening and closing events.
// With finite binary32 scores, store the exact strict predicate at binary64 fees.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using A = py::array_t<T, py::array::c_style>;
using I = int32_t;
constexpr int MAX_N = 250000000;
constexpr double INF = std::numeric_limits<double>::infinity();

int rows(const A<I>& ptr, py::ssize_t n) {
    if (ptr.ndim()!=1 || ptr.size()<1 || ptr.size()>MAX_N ||
        n<0 || n>MAX_N || *ptr.data()!=0 || ptr.data()[ptr.size()-1]!=n)
        throw std::invalid_argument("Check row pointer size");
    for (py::ssize_t k=1; k<ptr.size(); ++k)
        if (ptr.data()[k]<ptr.data()[k-1])
            throw std::invalid_argument("Row pointers must increase");
    return static_cast<int>(ptr.size()-1);
}

int field_rows(const py::array& x, const A<I>& ptr) {
    if (x.ndim()!=2 || x.shape(1)!=2)
        throw std::invalid_argument("Expected two events per token");
    return rows(ptr,x.shape(0));
}

// FastTwoSum in binary64, including subnormal binary32 operands.
inline double ceiling(double a, double b) {
    if (std::abs(a)<std::abs(b)) std::swap(a,b);
    double s=a+b;
    return (b-(s-a)>0.) ? std::nextafter(s, INF) : s;
}

inline void pair_up(const float* weight, double* rate, I* other, I i, I j) {
    rate[i]=rate[j]=ceiling(weight[i],weight[j]);
    other[j]=i;
    other[i]=j;
}

py::tuple make(const A<float>& data, const A<I>& ptr) {
    const int m=field_rows(data,ptr);
    const int n=static_cast<int>(data.shape(0));
    const auto *index=ptr.data();
    const float* w=data.data();
    A<double> levels({n,2}), union_word(n);
    A<I> partners({n,2});
    double* rates=levels.mutable_data(), *visible=union_word.mutable_data();
    I* mate=partners.mutable_data();
    int longest=0, peak=0, rising=0;
    for (int r=0;r<m;++r) longest=std::max(longest,index[r+1]-index[r]);
    std::vector<I> active(2*longest), first(2*longest);
    {
        py::gil_scoped_release release;
        for (int r=0;r<m;++r) {
            I lo=2*index[r],hi=2*index[r+1],top=0;
            for (I j=lo;j<hi;++j) {
                if (!std::isfinite(w[j])) throw std::invalid_argument("Non-finite score");
                while (top>=2 && w[active[top-2]]<w[j]) {
                    top-=2;
                    pair_up(w,rates,mate,active[top],active[top+1]);
                    ++rising;
                }
                active[top++]=j;
                peak=std::max(peak,top);
            }
            while (top) {
                top-=2;
                pair_up(w,rates,mate,active[top],active[top+1]);
            }
            // Reuse storage as the previous-node pointer for each arc.
            top=-1;
            for (I j=lo;j<hi;++j) {
                I k=mate[j];
                if (j<k) {
                    active[j-lo]=top;
                    if (top>=0 && rates[top]==rates[j]) top=active[top-lo];
                    else {
                        first[j-lo]=top>=0 ? first[top-lo] : j;
                        top=j;
                    }
                } else top=active[k-lo];
                if (!(j&1)) visible[j/2]=top<0 ? -INF : rates[first[top-lo]];
            }
        }
    }
    return py::make_tuple(levels,partners,union_word,peak,rising);
}

py::tuple emit(const std::vector<I>& data, A<I> ptr) {
    A<I> events(data.size());
    std::copy(data.begin(),data.end(),events.mutable_data());
    return py::make_tuple(ptr,events);
}

void check(double price) {
    if (!std::isfinite(price)) throw std::invalid_argument("Need finite price");
}

// Direct two-state maximum recursion. Every accepted ending stores a back-pointer.
py::tuple trace(const A<float>& data, const A<I>& ptr, double price) {
    check(price);
    const int m=field_rows(data,ptr);
    const I* input=ptr.data();
    const float* v=data.data();
    A<I> counts(m+1);
    I* c=counts.mutable_data();
    c[0]=0;
    std::vector<I> output,prev;
    output.reserve(m);
    {
        py::gil_scoped_release release;
        for (int r=0;r<m;++r) {
            I lo=input[r],hi=input[r+1],at=-1;
            prev.resize(hi-lo);
            double best=0.,open=-INF;
            for(I i=lo;i<hi;++i) {
                double s=v[2*i],e=v[2*i+1];
                if (!std::isfinite(s)||!std::isfinite(e))
                    throw std::invalid_argument("Non-finite score");
                double trial=best+s-price;
                if (trial>open) {open=trial; at=i;}
                prev[i-lo]=-1;
                if (open+e>best) {
                    best=open+e;
                    prev[i-lo]=at;
                }
            }
            if (!std::isfinite(best)) throw std::overflow_error("Objective overflow");
            for (I i=hi-1;i>=lo;) {
                I start=prev[i-lo];
                if (start<0) {--i; continue;}
                output.push_back(2*i+1);
                output.push_back(2*start);
                i=start-1;
            }
            std::reverse(output.begin()+c[r],output.end());
            c[r+1]=static_cast<I>(output.size());
        }
    }
    return emit(output,counts);
}

py::tuple choose(const A<double>& values,const A<I>& ptr,double price) {
    check(price);
    int m=field_rows(values,ptr);
    const I* p=ptr.data();
    const double* z=values.data();
    A<I> counts(m+1);
    I* c=counts.mutable_data();
    c[0]=0;
    std::vector<I> output;
    output.reserve(m);
    {
        py::gil_scoped_release release;
        for(int r=0;r<m;++r) {
            for(I j=2*p[r];j<2*p[r+1];++j) {
                if(!std::isfinite(z[j])) throw std::invalid_argument("Non-finite threshold");
                if(z[j]>price) {
                    if ((j^static_cast<I>(output.size()))&1)
                        throw std::invalid_argument("Unbalanced events");
                    output.push_back(j);
                }
            }
            if (output.size()&1) throw std::invalid_argument("Incomplete answer");
            c[r+1]=static_cast<I>(output.size());
        }
    }
    return emit(output,counts);
}

py::tuple trim(const A<double>& values,const A<I>& ptr,double floor) {
    py::tuple cut=choose(values,ptr,floor);
    auto events=cut[1].cast<A<I>>();
    A<double> data(events.size());
    auto* a=data.mutable_data();
    for(int j=0;j<events.size();++j) a[j]=values.data()[events.data()[j]];
    return py::make_tuple(cut[0],events,data);
}

py::tuple sparse(const A<I>& ptr,const A<I>& events,const A<double>& values,double floor,double price) {
    check(price); check(floor);
    if(price<floor || values.ndim()!=1 || events.ndim()!=1 || events.size()!=values.size())
        throw std::invalid_argument("Wrong price range or number of events");
    int m=rows(ptr,values.size());
    auto* p=ptr.data();
    auto* id=events.data();
    auto* v=values.data();
    A<I> counts(m+1);
    I* c=counts.mutable_data();
    c[0]=0;
    std::vector<I> output;
    output.reserve(m);
    {
        py::gil_scoped_release release;
        I prev=-1;
        for(int r=0;r<m;++r) {
            for(I j=p[r];j<p[r+1];++j) {
                if(id[j]<=prev || !std::isfinite(v[j]) || v[j]<=floor)
                    throw std::invalid_argument("Invalid compressed event");
                prev=id[j];
                if(v[j]>price) {
                    if((prev^static_cast<I>(output.size()))&1)
                        throw std::invalid_argument("Unbalanced events");
                    output.push_back(prev);
                }
            }
            if (output.size()&1) throw std::invalid_argument("Incomplete answer");
            c[r+1]=static_cast<I>(output.size());
        }
    }
    return emit(output,counts);
}

// In-order traversal gives chronological event order. Each pruned subtree
// costs at most one comparison, irrespective of how much text it covers.
class Tree {
    std::vector<I> left,right,roots;
    std::vector<double> levels;
public:
    Tree(const A<double>& rates,const A<I>& ptr) {
        int m=field_rows(rates,ptr);
        const I* p=ptr.data();
        py::gil_scoped_release release;
        left.assign(rates.size(),-1);
        right.assign(rates.size(),-1);
        roots.assign(m,-1);
        levels.assign(rates.data(),rates.data()+rates.size());
        std::vector<I> stack;
        for (int r=0;r<m;++r) {
            stack.clear();
            for(I j=2*p[r];j<2*p[r+1];++j) {
                if (!std::isfinite(levels[j]))
                    throw std::invalid_argument("Non-finite activation");
                I tail=-1;
                while (!stack.empty() && levels[stack.back()]<levels[j]) {
                    tail=stack.back();
                    stack.pop_back();
                }
                left[j]=tail;
                if (stack.empty()) roots[r]=j;
                else right[stack.back()]=j;
                stack.push_back(j);
            }
        }
    }

    size_t bytes() const {
        return (left.size()+right.size()+roots.size())*sizeof(I)+levels.size()*sizeof(double);
    }

    py::tuple find(double price) const {
        check(price);
        A<I> counts(roots.size()+1);
        I* c=counts.mutable_data();
        c[0]=0;
        std::vector<I> stack,output;
        output.reserve(roots.size());
        long long calls=0;
        {
            py::gil_scoped_release release;
            for (size_t r=0;r<roots.size();++r) {
                I j=roots[r];
                while(true) {
                    while(j>=0) {
                        ++calls;
                        if(levels[j]<=price) break;
                        stack.push_back(j);
                        j=left[j];
                    }
                    if(stack.empty()) break;
                    j=stack.back();
                    stack.pop_back();
                    if ((j^static_cast<I>(output.size()))&1)
                        throw std::invalid_argument("Unbalanced events");
                    output.push_back(j);
                    j=right[j];
                }
                if (output.size()&1) throw std::invalid_argument("Incomplete answer");
                c[r+1]=static_cast<I>(output.size());
            }
        }
        py::tuple result=emit(output,counts);
        return py::make_tuple(result[0],result[1],calls);
    }
};

// Keep only events selected by the ordinary recursion at the minimum fee.
// The remaining list still alternates opening and closing.
class Reduced {
    std::vector<I> events,ptr;
    std::vector<float> v;
    double lower;
public:
    Reduced(const A<float>& data,const A<I>& layout,double floor) : lower(floor) {
        auto out=trace(data,layout,lower);
        auto ids=out[0].cast<A<I>>(),active=out[1].cast<A<I>>();
        py::gil_scoped_release release;
        ptr.assign(ids.data(),ids.data()+ids.size());
        events.assign(active.data(),active.data()+active.size());
        v.resize(events.size());
        for(size_t j=0;j<v.size();++j) v[j]=data.data()[events[j]];
    }

    size_t bytes() const {
        return (ptr.size()+events.size())*sizeof(I)+v.size()*sizeof(float);
    }

    py::tuple find(double price) const {
        check(price);
        if(price<lower) throw std::invalid_argument("Price below floor");
        A<I> counts(ptr.size());
        I* c=counts.mutable_data();
        c[0]=0;
        std::vector<I> output,prev;
        output.reserve(ptr.size());
        {
            py::gil_scoped_release release;
            for(size_t r=0;r+1<ptr.size();++r) {
                I lo=ptr[r]/2,hi=ptr[r+1]/2,at=-1;
                prev.resize(hi-lo);
                double best=0.,open=-INF;
                for(I i=lo;i<hi;++i) {
                    double new_open=best+v[2*i]-price;
                    if(new_open>open) {open=new_open;at=i;}
                    prev[i-lo]=-1;
                    if(open+v[2*i+1]>best) {best=open+v[2*i+1];prev[i-lo]=at;}
                }
                if(!std::isfinite(best)) throw std::overflow_error("Objective overflow");
                for(I i=hi-1;i>=lo;) {
                    I a=prev[i-lo];
                    if(a<0) {--i;continue;}
                    output.push_back(events[2*i+1]);
                    output.push_back(events[2*a]);
                    i=a-1;
                }
                std::reverse(output.begin()+c[r],output.end());
                c[r+1]=static_cast<I>(output.size());
            }
        }
        return emit(output,counts);
    }
};

}  // namespace

PYBIND11_MODULE(_rates,m) {
    auto x=py::arg("values").noconvert();
    auto ids=py::arg("ptr").noconvert();
    auto price=py::arg("price");
    m.def("field",&make,x,ids);
    m.def("direct",&trace,x,ids,price);
    m.def("read",&choose,x,ids,price);
    m.def("trim",&trim,x,ids,py::arg("floor"));
    m.def("sparse",&sparse,ids,py::arg("events").noconvert(),x,py::arg("floor"),price);
    py::class_<Tree>(m,"Tree")
        .def(py::init<const A<double>&,const A<I>&>(),x,ids)
        .def("read",&Tree::find)
        .def_property_readonly("nbytes",&Tree::bytes);
    py::class_<Reduced>(m,"Reduced")
        .def(py::init<const A<float>&,const A<I>&,double>(),x,ids,py::arg("floor"))
        .def("read",&Reduced::find)
        .def_property_readonly("nbytes",&Reduced::bytes);
}
