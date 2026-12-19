// An adversarial outsider can advance past a budget boundary only if the
// compulsory predecessors at its most optimistic score are too light.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
template<class T>using Matrix=py::array_t<T,py::array::c_style | py::array::forcecast>;

static inline bool earlier(double a,int i,double b,int j) {
    return a>b || (a==b && i<j);
}

static py::tuple frontier(Matrix<double> lower, Matrix<double> upper, Matrix<double> middle,
                          Matrix<int> cost, Matrix<int> cap, Matrix<int> restart, Matrix<int> unit) {
    if(lower.ndim()!=2||lower.shape(0)==0||lower.shape(1)==0||lower.shape(1)>100000||
       upper.ndim()!=2 || middle.ndim()!=2 || cost.ndim()!=2 ||
       cap.ndim()!=1||!cap.size()||cap.size()>1000||restart.ndim()!=1||unit.ndim()!=1||
       restart.size()!=cap.size()||unit.size()!=cap.size())
       throw std::invalid_argument("Check budget and interval shapes");
    for(int k=0;k<2;++k) if(upper.shape(k)!=lower.shape(k)||cost.shape(k)!=lower.shape(k)||
        middle.shape(k)!=lower.shape(k)) throw std::invalid_argument("Incompatible score shapes");
    int n=lower.shape(0),m=lower.shape(1),d=cap.size();
    for(int l=0;l<d;++l) {
        if(cap.data()[l]<=0 || (!restart.data()[l] && (!l || cap.data()[l]<=cap.data()[l-1]||
           unit.data()[l]!=unit.data()[l-1])))throw std::invalid_argument("Check nested budgets");
    }
    Matrix<bool> shown({n,d,m}), involved({n,m});
    Matrix<int> failed({n,d});
    std::fill_n(involved.mutable_data(),n*m,false);
    std::vector<int> order(m),added;
    std::vector<unsigned char> used(m);
    for(int q=0;q<n;++q){
        auto lo=lower.data()+q*m;
        auto hi=upper.data()+q*m;
        auto mid=middle.data()+q*m;
        auto c=cost.data()+q*m;
        auto take=involved.mutable_data()+q*m;
        for(int i=0;i<m;++i){
            if(!std::isfinite(lo[i])||!std::isfinite(hi[i])||!std::isfinite(mid[i])||
               mid[i]>hi[i]||mid[i]<lo[i]||c[i]<1)
                throw std::invalid_argument("Check score bounds or positive word costs");
        }
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int i,int j){return earlier(mid[i],i,mid[j],j);});
        int spent=0;
        for(int b=0;b<d;++b) {
            if(restart.data()[b]){
                std::fill(used.begin(),used.end(),0);
                spent=0;
            }
            bool count=unit.data()[b];
            auto fee=[&](int i){return count?1:c[i];};
            int total=cap.data()[b],budget=total-spent;
            added.clear();
            for(int i:order){
                if(used[i]||fee(i)>total-spent)continue;
                used[i]=1;
                added.push_back(i);
                spent+=fee(i);
                if(spent==total)break;
            }
            std::copy(used.begin(),used.end(),shown.mutable_data()+(q*d+b)*m);
            int conflict=0;
            for(int j=0;j<m;++j) {
                if(used[j]||fee(j)>budget)continue;
                int left=budget-fee(j);
                for(int i:added){
                    if(earlier(lo[i],i,hi[j],j))left-=fee(i);
                    if(left<0)break;
                }
                if(left<0)continue;
                ++conflict;
                bool can=false;
                if(hi[j]>lo[j]) take[j]=can=true;
                for(int i:added){
                    if(hi[i]>lo[i] && earlier(mid[i],i,mid[j],j) &&
                       !earlier(lo[i],i,hi[j],j))take[i]=can=true;
                }
                if(!can)throw std::runtime_error("No uncertain comparison at disagreement");
            }
            failed.mutable_data()[q*d+b]=conflict;
        }
    }
    return py::make_tuple(shown,involved,failed);
}
PYBIND11_MODULE(_origin_box,m){
    m.def("frontier",&frontier);
}
