// Compare uniform price and expected-excess axes for the same finite law.
// Counting the number of grid samples inside each step avoids a loop over
// every grid vertex. This implementation pays for the whole event list first.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace py=pybind11;
using D=py::array_t<double,py::array::c_style | py::array::forcecast>;
using I=py::array_t<int,py::array::c_style | py::array::forcecast>;
struct Point{double x,q;int site;};
struct Step{double width,sum,any;};

static py::tuple study(D free,D paid,D null,I plan,I steps){
    if(free.ndim()!=2||paid.ndim()!=4||null.ndim()!=4||plan.ndim()!=3||steps.ndim()!=1||
        !paid.size()||!steps.size()||!plan.size()||!free.size()||
        free.shape(0)!=paid.shape(0)||free.shape(1)!=paid.shape(1)||
        plan.shape(0)!=paid.shape(0)||plan.shape(2)!=paid.shape(1))
        throw std::invalid_argument("Check inputs");
    for(int j=0;j<4;++j)if(paid.shape(j)!=null.shape(j))throw std::invalid_argument("Wrong weights");
    const int n=free.shape(0), k=free.shape(1), w=paid.shape(2), bins=paid.shape(3);
    const int arms=plan.shape(1), levels=steps.shape(0);
    if(k>64||w>128||bins>4096||levels>128||arms>4096)
        throw std::invalid_argument("Too many options");
    D truth({n,arms,5}),grid({n,arms,levels,2,2});
    const auto initial=free.unchecked<2>();
    const auto values=paid.unchecked<4>(),prob=null.unchecked<4>();
    const auto task=plan.unchecked<3>();
    auto points=truth.mutable_unchecked<3>();
    auto line=grid.mutable_unchecked<5>();
    const int* counts=steps.data();
    for(int j=0;j<levels;++j)if(counts[j]<1||counts[j]>100000000)
        throw std::invalid_argument("Invalid interval count");
    std::vector<Point> v;
    std::vector<Step> cells;
    std::vector<double> mass(k),sum(levels);
    std::vector<int> seen(levels);
    v.reserve(k*bins);
    cells.reserve(k*bins);
    for(int row=0; row<n; ++row){
        for(int i=0;i<k;++i){
            if(!std::isfinite(initial(row,i))||initial(row,i)<0)
                throw std::invalid_argument("Bad initial value");
            for(int j=0;j<w;++j){
                double total=0.;
                for(int l=0;l<bins;++l){
                    double x=values(row,i,j,l),p=prob(row,i,j,l);
                    if(!std::isfinite(x)||x<0||!std::isfinite(p)||p<0)
                        throw std::invalid_argument("Bad outcome");
                    total+=p;
                }
                if(std::abs(total-1.)>1e-10)throw std::invalid_argument("Not a probability");
            }
        }
        for(int h=0;h<arms;++h){
            double floor=0;
            int active=0;
            for(int i=0;i<k;++i){
                int pick=task(row,h,i);
                if(pick<0||pick>w)throw std::invalid_argument("Bad width");
                if(!pick)floor=std::max(floor,initial(row,i));else ++active;
            }
            v.clear();
            cells.clear();
            for(int i=0;i<k;++i){
                int j=task(row,h,i)-1;
                if(j<0)continue;
                for(int l=0;l<bins;++l){
                    double x=values(row,i,j,l),p=prob(row,i,j,l);
                    if(x>floor&&p>0)v.push_back({x,p,i});
                }
            }
            std::sort(v.begin(),v.end(),[](Point a,Point b){return a.x>b.x;});
            std::fill(mass.begin(),mass.end(),0.);
            double total=0,exact=floor;
            for(size_t t=0;t<v.size();++t){
                const auto& a=v[t];
                mass[a.site]+=a.q;
                double to=t+1<v.size()?v[t+1].x:floor;
                if(to>=a.x)continue;
                double S=0,U=0;
                for(double p:mass){S+=p;U+=p*(1.-U);}
                cells.push_back({a.x-to,S,U});
                total+=(a.x-to)*S;
                exact+=(a.x-to)*U;
            }
            const double range=v.empty()?0.:v.front().x-floor;
            points(row,h,0)=exact;
            points(row,h,1)=range;
            points(row,h,2)=total;
            points(row,h,3)=active;
            points(row,h,4)=cells.size();
            for(int kind=0;kind<2;++kind){
                std::fill(seen.begin(),seen.end(),0);
                std::fill(sum.begin(),sum.end(),0.);
                const double size=kind?total:range;
                double x=0,first=0,last=0;
                for(auto it=cells.rbegin();it!=cells.rend();++it){
                    const double f=kind?it->any/it->sum:it->any;
                    if(it==cells.rbegin())first=f;
                    if(kind)last=f;
                    x+=it->width*(kind?it->sum:1.);
                    const double frac=std::min(1.,x/size);
                    for(int l=0;l<levels;++l){
                        int end=it+1==cells.rend()?counts[l]-1:
                            std::max(0,int(std::ceil(frac*counts[l]))-1);
                        sum[l]+=(end-seen[l])*f;
                        seen[l]=end;
                    }
                }
                for(int l=0;l<levels;++l){
                    double step=size/counts[l];
                    line(row,h,l,kind,0)=floor+step*(sum[l]+std::min(first,last));
                    line(row,h,l,kind,1)=floor+step*(sum[l]+std::max(first,last));
                }
            }
        }
    }
    return py::make_tuple(truth,grid);
}
PYBIND11_MODULE(_offer_grid,m){m.def("study",&study);}
