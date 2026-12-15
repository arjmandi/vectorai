// Value of simultaneous source measurements, priced under the all-negative law.
// Each action has a deterministic floor and at most one random variable per paid row.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace py=pybind11;
using D=py::array_t<double,py::array::c_style | py::array::forcecast>;
using I=py::array_t<int,py::array::c_style | py::array::forcecast>;
struct Item{double value,prob;};

static D evaluate(D base,D pay,D neg,I choice,bool force){
    if(base.ndim()!=2 || pay.ndim()!=4 || neg.ndim()!=4 || choice.ndim()!=3 ||
       base.size()==0 || choice.size()==0 || pay.size()==0 ||
       base.shape(0)!=choice.shape(0) || base.shape(1)!=choice.shape(2) ||
       pay.shape(0)!=base.shape(0) || pay.shape(1)!=base.shape(1))
        throw std::invalid_argument("Check value dimensions");
    for(int q=0;q<4;++q)if(pay.shape(q)!=neg.shape(q))throw std::invalid_argument("Wrong forecast");
    const int n=base.shape(0), k=base.shape(1), arms=choice.shape(1), w=pay.shape(2), c=pay.shape(3);
    if(k>64 || arms>2048 || w>64 || c>2048)throw std::invalid_argument("Excessive widths");
    D result({n,arms});
    std::vector<Item> table(k*w*c);
    std::vector<int> pos(k),stop(k);
    std::vector<double> mass(k);
    const auto source=base.unchecked<2>();
    const auto actions=choice.unchecked<3>();
    auto output=result.mutable_unchecked<2>();
    for(int row=0; row<n; ++row){
        for(int i=0;i<k;++i)
            if(!std::isfinite(source(row,i)) || source(row,i)<0)
                throw std::invalid_argument("Invalid fallback");
        size_t start=size_t(row)*k*w*c;
        for(int e=0;e<k*w;++e){
            double total=0;
            for(int j=e*c;j<(e+1)*c;++j){
                double a=pay.data()[start+j], b=neg.data()[start+j];
                if(a<0 || !std::isfinite(a) || b<0 || !std::isfinite(b))
                    throw std::invalid_argument("Invalid atoms");
                total+=b;
                table[j]={a,b};
            }
            if(std::abs(total-1.)>1e-7)throw std::invalid_argument("Wrong atom weights");
            std::sort(table.begin()+e*c,table.begin()+(e+1)*c,
                       [](Item a,Item b){return a.value<b.value;});
        }
        for(int task=0;task<arms;++task){
            int active=0;
            double prior=0;
            for(int i=0;i<k;++i){
                int r=actions(row,task,i);
                if(r<0||r>w)throw std::invalid_argument("Invalid observation number");
                if(!r){
                    prior=std::max(prior,source(row,i));
                    continue;
                }
                int where=(w*i+r-1)*c;
                pos[active]=where;
                stop[active]=where+c;
                mass[active++]=0;
            }
            if(force && active)prior=0;
            double answer=prior;
            if(active==1){
                for(int t=pos[0];t<stop[0];++t)
                    answer+=std::max(0.,table[t].value-prior)*table[t].prob;
            }else if(active>1){
                // Sorted events partition the expectation according to the last
                // outcome reached. Stable ties are allocated to the later row.
                for(int step=0;step<active*c;++step){
                    int best=-1;
                    double z=std::numeric_limits<double>::infinity();
                    for(int i=0;i<active;++i)
                        if(pos[i]<stop[i] && table[pos[i]].value<z){best=i;z=table[pos[i]].value;}
                    if(best<0)throw std::runtime_error("Support exhausted");
                    double b=table[pos[best]++].prob;
                    if(z>prior){
                        double atom=(z-prior)*b;
                        for(int i=0;i<active;++i)if(i!=best)atom*=mass[i];
                        answer+=atom;
                    }
                    mass[best]+=b;
                }
            }
            output(row,task)=answer;
        }
    }
    return result;
}

PYBIND11_MODULE(_offer,m){m.def("evaluate",&evaluate);}
