// Joint coverage of hidden requirements. No label string is enumerated.
// Each column is a word allowance. A stack slides to the right when a span enters.
// Each point has the log probability of success and the last omitted position.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template<class T> using Buf=py::array_t<T,py::array::c_style | py::array::forcecast>;
using D=Buf<double>; using I=Buf<int>; using Bits=Buf<bool>;
struct Point { double s; int start; };
using Hull=std::vector<Point>;

// If the system last emitted a zero at k, its current conditional zero mass is
// the unrestricted zero probability plus m_k times the product of later slopes.
// Count resets separately. Prefix exponents prevent cumulative underflow.
struct Evidence {
    int t=0,last=0;
    std::vector<double> mean,product;
    std::vector<int> power;
    double zero=1;
    int64_t visits=0;
    Evidence(int n):mean(n+1,0.),product(n+1,1.),power(n+1,0) {}

    void step(double p,double q) {
        ++t;
        double d=q-p;
        mean[t]=p+d*mean[t-1];
        zero=1.-mean[t];
        if(d>0){
            int exp;
            product[t]=std::frexp(product[t-1]*d,&exp);
            power[t]=power[t-1]+exp;
        }else last=t;
    }
    double mask(int k) {
        ++visits;
        if(k==t) return 1.;
        if(k<last || k==0) return zero;
        double extra=std::ldexp(mean[k]*(product[t]/product[k]),power[t]-power[k]);
        return std::min(1.,zero+extra);
    }
    double value(Point v) {
        return v.s+std::log(mask(v.start));
    }

    // S decreases from left to right. A tilted support line only eliminates the right tail.
    Point omitted(Hull &h,bool prune) {
        if(prune){
            if(last==t) h.resize(1);
            Point best{value(h.back()),h.back().start};
            while(h.size()>1){
                Point v=h[h.size()-2];
                double w=value(v);
                if(w<best.s) break;
                h.pop_back();
                best={w,v.start};
            }
            return best;
        }
        Point best{value(h.front()),h.front().start};
        for(size_t i=1;i<h.size();++i){
            double v=value(h[i]);
            if(v>best.s) best={v,h[i].start};
        }
        return best;
    }

    void insert(Hull &h,double x,bool prune) {
        if(prune){
            // A new blank attains the largest Z. Discard points also weakly worse in S.
            while(!h.empty() && h.back().s<=x) h.pop_back();
            while(h.size()>1){
                Point a=h[h.size()-2],b=h.back();
                double p=std::exp(b.s-a.s),q=std::exp(x-b.s);
                double za=mask(a.start),zb=mask(b.start);
                if((p*zb-za)*(1.-q)>(q-zb)*(1.-p)) break;
                h.pop_back();
            }
        }
        h.push_back({x,t});
    }
};

py::tuple run(D after_zero,D after_one,I charge,I bounds,I caps,bool prune){
    const auto p=after_zero.unchecked<1>(),q=after_one.unchecked<1>();
    const auto c=charge.unchecked<1>(),mark=bounds.unchecked<1>(),bud=caps.unchecked<1>();
    const int n=p.shape(0), k=bud.shape(0);
    if(n<=0 || n>1500000 || q.shape(0)!=n || c.shape(0)!=n || mark.shape(0)!=n
       || k<1 || int64_t(k)*n>100000000) throw std::invalid_argument("invalid claim dimensions");
    int B=0;
    for(int j=0;j<k;++j){
        if(bud(j)<0) throw std::invalid_argument("negative budget");
        B=std::max(B,bud(j));
    }
    if(B>1000000 || int64_t(n)*(B+1)>100000000)
        throw std::invalid_argument("use fewer budget columns or shorter documents");
    int64_t mandatory=0;
    for(int i=0;i<n;++i){
        if(!(0.<=p(i) && p(i)<=q(i) && q(i)<1.) || c(i)<1 || mark(i)<-1 || mark(i)>1)
            throw std::invalid_argument("expected nondecreasing binary law, positive charge, admissible lock");
        if(mark(i)>0) mandatory+=c(i);
    }
    for(int j=0;j<k;++j) if(mandatory>bud(j)) throw std::invalid_argument("infeasible locks");

    D out(k); Bits retained({k,n});
    auto val=out.mutable_unchecked<1>();
    auto take=retained.mutable_unchecked<2>();
    int64_t pushed=B+1,peak=1;
    Evidence model(n);
    {
        py::gil_scoped_release release;
        std::vector<int> pred(size_t(n)*(B+1),-1);
        std::vector<Hull> h(B+1,Hull{{0.,0}});
        std::vector<Point> omitted(B+1);
        for(int i=0;i<n;++i){
            model.step(p(i),q(i));
            // Even when inclusion is mandatory, remove vertices that became dominated.
            for(int b=0;b<=B;++b){
                if(h[b].empty()) omitted[b]={0.,-1};
                else omitted[b]=model.omitted(h[b],prune);
            }
            for(int b=B;b>=0;--b){
                h[b].clear();
                if(mark(i)>=0 && b>=c(i)) h[b].swap(h[b-c(i)]);
                if(mark(i)<=0 && omitted[b].start>=0){
                    pred[size_t(i)*(B+1)+b]=omitted[b].start;
                    model.insert(h[b],omitted[b].s,prune);
                    ++pushed;
                }
                peak=std::max(peak,int64_t(h[b].size()));
            }
        }
        for(int j=0;j<k;++j){
            int b=bud(j);
            Point x=prune ? h[b].front() : *std::max_element(h[b].begin(),h[b].end(),
                                                           [](Point u,Point v){return u.s<v.s;});
            val(j)=x.s;
            int last=x.start;
            for(int i=n-1;i>=0;--i){
                if(last<0 || last>i+1 || b<0) throw std::logic_error("invalid trace");
                take(j,i)=last!=i+1;
                if(take(j,i)) b-=c(i);
                else last=pred[size_t(i)*(B+1)+b];
            }
            if(last!=0 || b<0) throw std::logic_error("unbalanced trace");
        }
    }
    return py::make_tuple(out,retained,model.visits,pushed,peak);
}

PYBIND11_MODULE(_claim_mask,m){m.def("run",&run);}
