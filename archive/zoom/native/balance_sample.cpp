// Check the unmodified accelerated map only at powers of two.
// Include the frozen kernel so the feature, objective and history calculations match.
#include "balance.cpp"

namespace {
py::tuple checkpoint(const D& w,const D& a,const D& goal,int limit,double tol){
    if(w.ndim()!=3 || a.ndim()!=3 || goal.ndim()!=2 || w.shape(0)!=a.shape(0) ||
       goal.shape(0)!=w.shape(0) || a.shape(1)!=w.shape(1) || w.shape(2)!=goal.shape(1) ||
       w.shape(2)<M || w.shape(2)>65536 || a.shape(2)!=M ||
       limit<0 || limit>100000 || !(tol>=0))throw std::invalid_argument("Check checkpoint inputs");
    const int batch=w.shape(0),n=w.shape(2),L=w.shape(1);
    D delta({batch,n}),mass({batch,n}),report({batch,10});
    auto measures=report.mutable_unchecked<2>();
    for(int q=0;q<batch;q++){
        Problem prob(n,L,w.data(q),goal.data(q),a.data(q));
        Memory acc(n);
        Array x(n,0.),v(n);
        Result z(n),b(n);
        prob.evaluate(x,z);
        const double start=z.f;
        int visits=1,failed=0,steps=0;
        double maxstep=0;
        for(int k=0;k<limit;k++){
            if(k && !(k&(k-1)) && tol>0 &&
               (z.error<=tol || (z.error<=tol*2 && prob.refined(z)<=tol)))break;
            bool extra=acc.propose(x,z.g,prob.target,v);
            if(extra){
                prob.evaluate(v,b);++visits;
                if(b.f>z.f-.5*z.kl+1e-12 || !std::isfinite(b.f)){
                    ++failed;extra=false;
                }
            }
            if(!extra){
                for(int i=0;i<n;i++)v[i]=x[i]+z.g[i];
                prob.evaluate(v,b);++visits;
            }
            maxstep=std::max(maxstep,b.f-z.f);
            std::swap(x,v);std::swap(z,b);++steps;
        }
        std::copy(x.begin(),x.end(),delta.mutable_data(q));
        std::copy(z.m.begin(),z.m.end(),mass.mutable_data(q));
        measures(q,0)=steps; measures(q,1)=visits; measures(q,2)=failed;
        measures(q,3)=z.dist; measures(q,4)=z.peak;measures(q,5)=z.error;
        measures(q,6)=prob.refined(z); measures(q,7)=start-z.f;measures(q,8)=z.kl;
        measures(q,9)=maxstep;
    }
    return py::make_tuple(delta,mass,report);
}
}
PYBIND11_MODULE(_balance_sample,m){m.def("checkpoint",&checkpoint);}
