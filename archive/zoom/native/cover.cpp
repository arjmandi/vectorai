// Distinct mass of covered target spans. Each possible target can be covered
// by an interval of at most five consecutive centers. All masses nonnegative.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>
#include <array>
#include <cmath>
#include <limits>
#include <algorithm>
#include <numeric>
namespace py=pybind11;
namespace {
constexpr int W=5;
constexpr int CLASS=W*(W+1)/2;
constexpr double NEG=-std::numeric_limits<double>::infinity();
using Dist=std::array<double,W>;
struct Site {
    Dist hist{};
    double gain[W][W]{};
    bool marked=false;
    // Mass of intervals through this site avoiding any chosen site at distance L and R.
    void integrate(){
        for(int d=0;d<W;d++)for(int e=0;e<W;e++){
            if(e)gain[d][e]+=gain[d][e-1];
            if(d)gain[d][e]+=gain[d-1][e];
            if(d&&e)gain[d][e]-=gain[d-1][e-1];
        }
        for(int d=0;d<W;d++)hist[d]=gain[d][W-1];
    }
    double weight()const{return hist[W-1];}
};
using I=py::array_t<int,py::array::c_style|py::array::forcecast>;
using D=py::array_t<double,py::array::c_style|py::array::forcecast>;
struct Solver {
    std::vector<Site> cells;
    std::vector<int> active,ranked,positions,back,prior,chosen,order,base;
    std::vector<double> prev,cur;
    std::vector<char> on,pinned;
    double total=0.;
    explicit Solver(int n):cells(n),on(n,0),pinned(n,0){}

    void open(int j){
        if(!cells[j].marked){
            cells[j].marked=true;
            active.push_back(j);
        }
    }
    void add(int a,int b,double v){
        if(v<0.||!std::isfinite(v))throw std::invalid_argument("Invalid hypothesis mass");
        total+=v;
        for(int j=a;j<=b;j++){
            open(j);
            cells[j].gain[j-a][b-j]+=v;
        }
    }
    void init(int requested){
        if(active.size()<size_t(requested))throw std::invalid_argument("Not enough centers");
        for(int j:active)cells[j].integrate();
        std::sort(active.begin(),active.end());
        ranked=active;
        std::sort(ranked.begin(),ranked.end(),[&](int a,int b){
            double x=cells[a].weight(),y=cells[b].weight();
            return x>y||(x==y&&a<b);
        });
    }
    void clear(){
        for(int j:active){
            cells[j]=Site{};on[j]=pinned[j]=0;
        }
        active.clear();total=0.;
    }

    double marginal(int j)const{
        int d=0,e=0;
        while(d<W-1&&j-d-1>=0&&!on[j-d-1])++d;
        while(e<W-1&&j+e+1<int(on.size())&&!on[j+e+1])++e;
        // Beyond document edges all the additional mass cells are zero.
        return cells[j].gain[d][e];
    }
    double value(const std::vector<int>&q){
        double v=0.;
        for(int j:q){
            if(on[j])throw std::logic_error("Repeated center");
            v+=marginal(j);on[j]=1;
        }
        for(int j:q)on[j]=0;
        return v;
    }

    void top(int k,int method){
        chosen.clear();
        if(method==0){
            chosen.assign(ranked.begin(),ranked.begin()+k);
            return;
        }
        if(method==1){
            for(int j:ranked) {
                bool near=false;
                for(int h:chosen)if(std::abs(h-j)<W){near=true;break;}
                if(!near)chosen.push_back(j);
                if(int(chosen.size())==k)return;
            }
            // Fill from remaining high positions only if the spacing request is infeasible.
            for(int j:ranked){
                if(std::find(chosen.begin(),chosen.end(),j)==chosen.end())chosen.push_back(j);
                if(int(chosen.size())==k)return;
            }
        }
        if(method!=2)throw std::invalid_argument("Unknown simple policy");
        // Upper bounds from singleton masses. Resolve equality in address order.
        for(int i=0;i<k;i++){
            int best=-1;
            double v=NEG;
            for(int j:ranked){
                if(cells[j].weight()+1.e-14<v)break;
                if(on[j])continue;
                double x=marginal(j);
                if(x>v || (x==v&&j<best)){v=x;best=j;}
            }
            if(best<0)throw std::logic_error("Empty greedy choice");
            chosen.push_back(best);on[best]=1;
        }
        for(int j:chosen)on[j]=0;
    }

    // Best value ending at center j. The previous location suffices because the
    // cover set of any hypothesis is an uninterrupted interval.
    void dp(int k,int limit,int method,int count_fixed){
        positions=ranked;
        if(limit<int(positions.size()))positions.resize(limit);
        else positions=active;
        if(limit<int(active.size()))std::sort(positions.begin(),positions.end());
        const int n=int(positions.size());
        prev.resize(n);
        cur.resize(n);
        prior.resize(n);
        back.assign(k*n,-1);
        for(int j=0,p=0;j<n;j++){
            while(p<j&&positions[p]+W<=positions[j])++p;
            prior[j]=p;
        }
        const double bonus=(total+1.);
        for(int m=0;m<k;m++){
            double best=NEG;
            int at=-1;
            for(int j=0,p=0;j<n;j++){
                int x=positions[j];
                if(j<m){cur[j]=NEG;continue;}
                while(p<prior[j]){
                    if(prev[p]>best){at=p;best=prev[p];}
                    ++p;
                }
                double here=(m==0?0.:best)+cells[x].weight();
                int from=m==0?-1:at;
                if(m)for(int b=prior[j];b<j;b++){
                    double value=prev[b]+cells[x].hist[x-positions[b]-1];
                    if(value>here){here=value;from=b;}
                }
                if(count_fixed&&pinned[x])here+=bonus;
                cur[j]=here;
                back[m*n+j]=from;
            }
            prev.swap(cur);
        }
        int q=int(std::max_element(prev.begin(),prev.end())-prev.begin());
        chosen.clear();
        for(int t=k-1;t>=0;t--){
            if(q<0)throw std::logic_error("No optimal predecessor");
            chosen.push_back(positions[q]);
            q=back[t*n+q];
        }
        std::reverse(chosen.begin(),chosen.end());
        if(method==5){
            int retained=0;
            for(int i:chosen){retained+=pinned[i];pinned[i]=1;}
            if(retained!=count_fixed)throw std::logic_error("Lost a forced center");
        }
    }
};

py::tuple solve(const I& ids,const I& low,const I& high,const D& mass,const std::vector<int>&budgets,int method){
    if(ids.ndim()!=2||low.ndim()!=2||high.ndim()!=2||mass.ndim()!=3||method<0||method>5||
       ids.shape(0)!=mass.shape(0)||ids.shape(1)!=mass.shape(1)||mass.shape(2)!=CLASS||
       low.shape(0)!=ids.shape(0)||low.shape(1)!=ids.shape(1)||high.shape(0)!=ids.shape(0)||high.shape(1)!=ids.shape(1) ||
       ids.size()==0||budgets.empty()||budgets[0]<1||budgets.back()>512||!std::is_sorted(budgets.begin(),budgets.end()))
        throw std::invalid_argument("Invalid shapes");
    int n=int(ids.shape(0)),m=int(ids.shape(1)),p=int(budgets.size()),k=budgets.back();
    auto x=ids.unchecked<2>(),lo=low.unchecked<2>(),hi=high.unchecked<2>();
    auto v=mass.unchecked<3>();
    py::array_t<int> answer({n,p,k}),work({n,p});
    py::array_t<double> prob({n,p});
    auto a=answer.mutable_unchecked<3>();auto z=prob.mutable_unchecked<2>();auto h=work.mutable_unchecked<2>();
    std::fill_n(answer.mutable_data(),answer.size(),-1);
    // Compress onto a sparse lattice retaining exact separations up to W.
    Solver s((m+1)*(W*3));
    std::vector<int> transform(m),order(m),inverse(s.cells.size(),-1);
    std::iota(order.begin(),order.end(),0);
    for(int i=0;i<n;i++){
        std::sort(order.begin(),order.end(),[&](int a,int b){return x(i,a)<x(i,b);});
        int prev=-1,j0=0;
        for(int j:order){
            int t=x(i,j);
            if(t<lo(i,j)||t>hi(i,j)||t<2||t>1000000000||lo(i,j)<2||hi(i,j)>1000000000)
                throw std::invalid_argument("Anchor must be a full window");
            int here=prev<0?W:j0+std::min(t-prev,W*3);
            int start=t-2;
            transform[j]=here;
            for(int g=-4;g<=4;g++)if(t+g>=lo(i,j)&&t+g<=hi(i,j))inverse[here+g]=t+g;
            prev=t;j0=here;
            int w=0;
            for(int len=1;len<=W;len++)for(int o=0;o<=W-len;o++){
                int l=std::max(lo(i,j),start+o+len-3),r=std::min(hi(i,j),start+o+2);
                s.add(here+l-t,here+r-t,v(i,j,w++));
            }
        }
        s.init(k);
        if(method<=2){s.top(k,method);s.base=s.chosen;}
        for(int j=0;j<p;j++){
            int size=budgets[j];
            if(method<=2)s.chosen.assign(s.base.begin(),s.base.begin()+size);
            else s.dp(size,method==4?(2*W-1)*(size-1)+1:int(s.active.size()),method,(method==5&&j)?budgets[j-1]:0);
            for(int t=0;t<size;t++)a(i,j,t)=inverse[s.chosen[t]];
            z(i,j)=s.value(s.chosen);
            h(i,j)=int(method>=3?s.positions.size():s.active.size());
        }
        s.clear();
    }
    return py::make_tuple(answer,prob,work);
}
}
PYBIND11_MODULE(_cover,m){m.def("solve",&solve);}
