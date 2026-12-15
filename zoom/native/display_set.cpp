// Search over displays. Each retained item has a known canonical position in a display.
// Partial branches can be abandoned with a computable bound on their possible advantage.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
using D = py::array_t<double,py::array::c_style | py::array::forcecast>;
using I = py::array_t<int,py::array::c_style | py::array::forcecast>;
constexpr int M=4, K=12, L=16;
using Poly=std::array<double,M+1>;
using List=std::array<int,K>;
using State=std::array<Poly,L>;

void add(Poly& z,double x){
    for(int h=M;h>0;--h)z[h]+=x*z[h-1];
}

struct Item {
    int index=0, size=0;
    double m=0.;
    std::array<double,L> w{};
    List required{};
};

struct Search {
    std::vector<Item> v;
    int n=0, r=0, topics=0, mode=0;
    int maxnodes=0, visits=0, skipped=0, leaves=0, bounds=0, swaps=0, trials=0;
    double eps,incumbent=0., ceiling=0., root=0., initial=0.;
    std::array<double,K> price{};
    std::array<std::array<double,M>,L> coef{};
    List answer{},current{};
    std::array<State,K+1> state{};
    std::vector<Poly> suffix;
    std::vector<unsigned char> used;

    bool dominates(const Item& a,const Item& b)const{
        for(int z=0;z<topics;z++)if(a.w[z]<b.w[z])return false;
        return true;
    }

    void filter(int p,const double *share,const double *w){
        std::vector<int> order(p);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return share[a]>share[b];});
        for(int i:order){
            Item x;
            x.index=i;x.m=share[i];
            for(int z=0;z<topics;z++)x.w[z]=w[z*p+i];
            if(mode>0){
                for(int j=0;j<int(v.size());j++){
                    if(dominates(v[j],x)){
                        x.required[x.size++]=j;
                        if(x.size==r)break;
                    }
                }
            }
            if(x.size<r)v.push_back(x);
        }
        n=int(v.size());
        used.assign(n,0);
        if(n<r)throw std::runtime_error("Internal frontier error");
    }

    // Highest polynomial attainable for each topic on each suffix, for each number of slots.
    Poly& polynomial(int i,int z,int k){return suffix[(i*topics+z)*(r+1)+k];}

    void prepare(){
        suffix.resize(n*topics*(r+1));
        std::array<std::array<double,K>,L> top{};
        for(int i=n-1;i>=0;i--){
            for(int z=0;z<topics;z++){
                double score=v[i].w[z];
                Poly a{1};
                for(int k=1;k<=std::min(n-i,r);k++){
                    double& u=top[z][k-1];
                    if(score>u)std::swap(u,score);
                    add(a,u);
                    polynomial(i,z,k)=a;
                }
            }
        }
        for(int z=0;z<topics;z++)state[0][z][0]=1;
    }

    double prefix_value(const State& b)const{
        double result=0;
        for(int z=0;z<topics;z++){
            for(int h=1;h<=M;h++)result+=coef[z][h-1]*b[z][h];
        }
        return result;
    }

    double upper(int d,int i,double linear){
        ++bounds;
        for(int j=0;j<r-d;j++)linear+=price[d+j]*v[i+j].m;
        double u=linear;
        for(int z=0;z<topics;z++){
            const auto& a=state[d][z];
            const auto& b=polynomial(i,z,r-d);
            for(int h=1;h<=M;h++){
                double p=0;
                for(int k=0;k<=h;k++)p+=a[k]*b[h-k];
                u+=coef[z][h-1]*p;
            }
        }
        return u;
    }

    double linear_score(const List& list)const{
        double score=0.;
        for(int j=0;j<r;j++)score+=v[list[j]].m*price[j];
        return score;
    }

    double score(const List& list)const{
        double value=linear_score(list);
        for(int z=0;z<topics;z++){
            Poly accum{1};
            for(int j=0;j<r;j++)add(accum,v[list[j]].w[z]);
            for(int h=1;h<=M;h++)value+=coef[z][h-1]*accum[h];
        }
        return value;
    }

    void local(){
        // Evaluate all one-for-one replacements without recomputing a full polynomial.
        for(int step=0;step<256;step++){
            double best=incumbent;
            List winner=answer;
            for(int j=0;j<r;j++)used[answer[j]]=1;
            for(int out=0;out<r;out++){
                double base=0.;
                std::array<double,L> slope{};
                for(int z=0;z<topics;z++){
                    Poly b{1};
                    for(int j=0;j<r;j++)if(j!=out)add(b,v[answer[j]].w[z]);
                    for(int h=1;h<=M;h++){
                        base+=coef[z][h-1]*b[h];
                        slope[z]+=coef[z][h-1]*b[h-1];
                    }
                }
                List c=answer;
                int at=out;
                while(at>0){c[at]=c[at-1];--at;}
                for(int i=0;i<n;i++)if(!used[i]){
                    ++trials;
                    while(at+1<r && c[at+1]<i){c[at]=c[at+1];++at;}
                    c[at]=i;
                    double val=base+linear_score(c);
                    for(int z=0;z<topics;z++)val+=slope[z]*v[i].w[z];
                    if(val>best+1e-14){winner=c;best=val;}
                }
            }
            for(int j=0;j<r;j++)used[answer[j]]=0;
            if(best<=incumbent+1e-14)return;
            double actual=score(winner);
            if(!(actual>incumbent))return;
            incumbent=actual;answer=winner;++swaps;
        }
    }

    void explore(int d,int start,double linear){
        bool entered=false;
        for(int i=start;i<=n-(r-d);i++){
            // All later siblings are covered by the same remaining suffix.
            double u=upper(d,i,linear);
            if(d==0 && i==0)root=u;
            if(u<=incumbent+eps || visits>=maxnodes){
                ceiling=std::max(ceiling,u);
                return;
            }
            if(!entered){++visits;entered=true;}
            if(mode>=2){
                bool ok=true;
                for(int k=0;k<v[i].size;k++)if(!used[v[i].required[k]]){ok=false;break;}
                if(!ok){++skipped;continue;}
            }
            for(int z=0;z<topics;z++){
                state[d+1][z]=state[d][z];
                add(state[d+1][z],v[i].w[z]);
            }
            current[d]=i;
            double value=linear+v[i].m*price[d];
            if(d+1==r){
                ++leaves;
                value+=prefix_value(state[d+1]);
                if(value>incumbent){incumbent=value;answer=current;}
            }else{
                used[i]=1;
                explore(d+1,i+1,value);
                used[i]=0;
            }
        }
    }
};

py::tuple optimize(const D& share,const D& w,const D& c,const D& price,
                   int mode,int budget,double eps,bool swaps,bool only){
    if(share.ndim()!=2 || w.ndim()!=3 || c.ndim()!=3 || price.ndim()!=1 ||
       w.shape(0)!=share.shape(0) || w.shape(2)!=share.shape(1) ||
       c.shape(0)!=share.shape(0) || c.shape(1)!=w.shape(1) || c.shape(2)!=M ||
       price.shape(0)>K || price.shape(0)<1 || price.shape(0)>share.shape(1) ||
       w.shape(1)>L || w.shape(1)<1 || mode<0 || mode>2 || budget<0 || !(eps>=0))
        throw std::invalid_argument("Check optimizer dimensions");
    const int n=share.shape(0),p=share.shape(1),r=price.shape(0),topics=w.shape(1);
    I out({n,r});
    D audit({n,11});
    auto a=audit.mutable_unchecked<2>();
    auto b=out.mutable_unchecked<2>();
    auto z=price.unchecked<1>();
    auto h=c.unchecked<3>();
    for(int j=0;j<r;j++)if(!(z(j)>=0) || (j && z(j)>z(j-1)))
        throw std::invalid_argument("Need decreasing prices");
    for(int q=0;q<n;q++){
        Search s;
        s.r=r;s.topics=topics;s.mode=mode;s.maxnodes=budget;s.eps=eps;
        for(int k=0;k<topics;k++)
            for(int y=0;y<M;y++)s.coef[k][y]=h(q,k,y);
        for(int j=0;j<r;j++)s.price[j]=z(j);
        s.filter(p,share.data(q),w.data(q));
        std::iota(s.answer.begin(),s.answer.end(),0);
        s.initial=s.incumbent=s.score(s.answer);
        if(swaps)s.local();
        if(!only){
            s.prepare();
            s.explore(0,0,0);
        }
        for(int j=0;j<r;j++)b(q,j)=s.v[s.answer[j]].index;
        a(q,0)=s.incumbent;
        a(q,1)=only?-1:std::max(s.incumbent,s.ceiling);
        a(q,2)=s.initial;
        a(q,3)=only?-1:std::max(s.incumbent,s.root);
        a(q,4)=s.n;
        a(q,5)=s.visits;
        a(q,6)=s.leaves;
        a(q,7)=s.bounds;
        a(q,8)=s.skipped;
        a(q,9)=s.swaps;
        a(q,10)=s.trials;
    }
    return py::make_tuple(out,audit);
}
}
PYBIND11_MODULE(_display_set,m){
    m.def("optimize",&optimize);
}
