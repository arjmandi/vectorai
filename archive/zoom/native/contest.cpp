// Cost-sensitive inspection for the final location chosen by a stronger reader.
// Input columns follow the immutable tie order. No unopened score is passed here.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <stdexcept>
namespace py = pybind11;
using Vec=py::array_t<double,py::array::c_style | py::array::forcecast>;

struct Atom{
    double strength, mass, mark;
    int slot, item;
};

static bool before(const Atom& a, const Atom& b) {
    if (a.strength!=b.strength) return a.strength<b.strength;
    return a.item==b.item?a.slot<b.slot:a.item>b.item;
}

static py::tuple decide(Vec score,Vec mass,Vec marked,Vec cost,Vec seen,int steps){
    if(score.ndim()!=3 || mass.ndim()!=3 || marked.ndim()!=3 ||
       seen.ndim()!=2 || cost.ndim()!=2 || steps<0 || steps>2)
        throw std::invalid_argument("Check contest dimensions");
    for(int j=0;j<3;++j) if(mass.shape(j)!=score.shape(j) || marked.shape(j)!=score.shape(j) ||
         (j<2 && (seen.shape(j)!=score.shape(j) || cost.shape(j)!=score.shape(j))))
        throw std::invalid_argument("Incompatible contest arrays");
    int n=int(score.shape(0)),m=int(score.shape(1)),h=int(score.shape(2));
    if(n<1 || m<1 || m>8 || h<1 || h>64)
        throw std::invalid_argument("Use one through eight passages and at most 64 atoms");
    Vec result({n,2}), purchase({n,m}), cease({n,m});
    py::array_t<int> action({n,2});
    const auto t=score.unchecked<3>(),p=mass.unchecked<3>(),a=marked.unchecked<3>();
    const auto v=seen.unchecked<2>(),c=cost.unchecked<2>();
    auto out=result.mutable_unchecked<2>();
    auto idx=action.mutable_unchecked<2>();
    auto more=purchase.mutable_unchecked<2>();
    auto stop=cease.mutable_unchecked<2>();
    std::vector<int> which;
    std::vector<Atom> atoms;
    std::vector<double> cdf,g,val;
    for(int b=0;b<n;++b){
        int winner=-1;
        double high=-INFINITY;
        which.clear();
        atoms.clear();
        for(int i=0;i<m;++i){
            if(!std::isfinite(c(b,i)) || c(b,i)<0)
                throw std::invalid_argument("Invalid price");
            more(b,i)=stop(b,i)=-INFINITY;
            double sum=0.;
            for(int j=0;j<h;++j){
                if(!std::isfinite(t(b,i,j)) || !std::isfinite(p(b,i,j)) ||
                   !std::isfinite(a(b,i,j)) || p(b,i,j)<0 || a(b,i,j)<0 || a(b,i,j)>p(b,i,j)+1e-12)
                    throw std::invalid_argument("Invalid score mass");
                sum+=p(b,i,j);
            }
            if(std::abs(sum-1.)>1.e-10) throw std::invalid_argument("Score probabilities must sum to one");
            if(std::isnan(v(b,i))){
                for(int j=0;j<h;++j) if(p(b,i,j)>0.)
                    atoms.push_back({t(b,i,j),p(b,i,j)/sum,a(b,i,j)/sum,int(which.size()),i});
                which.push_back(i);
            }else{
                if(!std::isfinite(v(b,i))) throw std::invalid_argument("Invalid observed score");
                if(v(b,i)>high) { high=v(b,i); winner=i; }
            }
        }
        idx(b,1)=-1;
        if(which.empty()){
            stop(b,winner)=1.;
            out(b,0)=out(b,1)=1.;
            idx(b,0)=winner;
            continue;
        }
        std::stable_sort(atoms.begin(),atoms.end(),before);
        int d=int(which.size()),full=(1<<d)-1,r=int(atoms.size()),len=r+1;
        int cut=0;
        if(winner>=0)
            cut=int(std::lower_bound(atoms.begin(),atoms.end(),Atom{high,0.,0.,0,winner},before)-atoms.begin());
        cdf.assign(d*len,0.);
        for(int k=1;k<=r;++k){
            const auto &s=atoms[k-1];
            cdf[s.slot*len+k]+=s.mass;
        }
        for(int j=0;j<d;++j)
            for(int k=1;k<=r;++k)
                cdf[j*len+k]+=cdf[j*len+k-1];

        // Row 0 has no remaining rivals. Its champion is certainly the winner.
        val.assign((full+1)*len,1.);
        g.assign((full+1)*len,1.);
        for(int mask=1;mask<=full;++mask) {
            double *F=g.data()+mask*len,*V=val.data()+mask*len;
            int lo=__builtin_ctz(unsigned(mask));
            int prev=mask^(1<<lo);
            for(int k=0;k<=r;++k)
                V[k]=F[k]=g[prev*len+k]*cdf[lo*len+k];
            if(mask==full && winner>=0) stop(b,winner)=F[cut];
            // A restricted one-step policy uses the stopping value in every child.
            bool inspect=steps==2 || (steps==1 && mask==full);
            for(int j=0;j<d;++j) if((mask>>j)&1) {
                int i=which[j],next=mask^(1<<j);
                double hold=0.,tail=0.;
                for(int k=r;k>=0;--k){
                    V[k]=std::max(V[k],hold);
                    double go=-INFINITY;
                    if(inspect){
                        go=cdf[j*len+k]*val[next*len+k]+tail-c(b,i);
                        V[k]=std::max(V[k],go);
                    }
                    if(mask==full && k==cut){
                        stop(b,i)=hold;
                        more(b,i)=go;
                    }
                    if(k>0 && atoms[k-1].slot==j){
                        hold+=atoms[k-1].mark*g[next*len+k];
                        if(inspect) tail+=atoms[k-1].mass*val[next*len+k];
                    }
                }
            }
        }
        int best=0;
        for(int i=1;i<m;++i) if(stop(b,i)>stop(b,best)) best=i;
        idx(b,0)=best;
        out(b,0)=out(b,1)=stop(b,best);
        for(int i=0;i<m;++i) if(more(b,i)>out(b,1)+1.e-13){
            out(b,1)=more(b,i);
            idx(b,1)=i;
        }
        if(std::abs(out(b,1)-val[full*len+cut])>2e-11)
            throw std::runtime_error("Incorrect Bellman value");
    }
    return py::make_tuple(action,result,cease,purchase);
}
PYBIND11_MODULE(_contest,m){m.def("decide",&decide);}
