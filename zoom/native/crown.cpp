// Compute the best singleton on demand for each supplied count forecast.
// All additional above-price answers are screened separately.
#include "census_positions.cpp"
#include "crown_tree.hpp"
namespace crown {
using census::Four;
using census::Model;
using Three=std::array<double,3>;
using Wide=__uint128_t;
template<class A> int dominates(const A* x,const A* y,int i,int k) {
    if(y[0]>=x[0] && y[1]>=x[1] && y[2]>=x[2])return k;
    if(x[0]>y[0] && x[1]>=y[1] && x[2]>=y[2])return i;
    return -1;
}

struct Integer {
    using Score=Wide;
    const U* d;
    const U* b;
    const U* slope_mass;
    Wide value(int i,int j) const {
        auto a=d+3*i,r=b+3*j;
        return Wide(a[0])*r[0]+Wide(a[1])*r[1]+Wide(a[2])*r[2];
    }
    Wide score(int i,int j) const {return value(i,j);}
    Wide slope(int i,int j) const {
        return Wide(d[3*i+1])*slope_mass[2*j]+Wide(d[3*i+2])*slope_mass[2*j+1];
    }
    int dominance(int i,int k)const{return dominates(d+3*i,d+3*k,i,k);}
    bool can_dip(int i,int k)const{return d[3*i+2]>d[3*k+2] && d[3*i+1]<d[3*k+1];}
};
py::dict metrics(const Stats& a) {
    py::dict out;
    out["i"]=a.i;out["stop"]=a.j+1;
    out["pairs"]=a.pairs;out["comparisons"]=a.comparisons;
    out["slope_tests"]=a.slope_tests;out["merges"]=a.merges;
    out["overlaps"]=a.overlaps;out["doubles"]=a.doubles;
    out["fragments"]=a.fragments;out["longest"]=a.longest;
    out["violations"]=a.violations;out["dominated"]=a.dominated;
    return out;
}
py::dict exact(View<U> d,View<U> r,View<U> inc) {
    require(d.ndim()==2 && d.shape(0)>0 && d.shape(0)<=1000000 && d.shape(1)==3);
    const int n=int(d.shape(0));
    require(r.ndim()==2 && r.shape(0)==n && r.shape(1)==3);
    require(inc.ndim()==2 && inc.shape(0)==n-1 && inc.shape(1)==2);
    for(auto& a:{d,r,inc}) for(py::ssize_t t=0;t<a.size();++t)
        require(a.data()[t]<(U(1)<<60));
    for(int t=0;t<n;++t)require(r.data()[3*t]>0);
    Integer oracle{d.data(),r.data(),inc.data()};
    return metrics(Tree<Integer>(oracle,n).solve());
}

struct Ends {
    const Model& law;
    std::vector<Three> right;
    std::vector<double> ratio;
    explicit Ends(const Model& p):law(p),right(p.n),ratio(p.n,NIL) {
        double top=NIL,bot=NIL;
        for(int j=p.n-1;j>=0;--j) {
            if(j+1<p.n)ratio[j]=top-bot;
            auto& v=right[j];
            const auto& a=p.R[j];
            v={a[0],a[1],plus(a[2],a[3])};
            top=plus(top,plus(v[1],v[2]));
            bot=plus(bot,v[0]);
        }
    }
};

struct Logarithms {
    using Score=double;
    const Ends& end;
    std::vector<Three> d;
    Logarithms(const Ends& e,const Four& w):end(e),d(e.law.n) {
        for(int i=0;i<e.law.n;++i) {
            const auto& f=e.law.L[i];
            double more=plus(f[2],f[3]);
            d[i]={plus(f[0]+w[1],plus(f[1]+w[2],more+w[3])),
                  plus(f[0]+w[2],plus(f[1],more)+w[3]),
                  plus(f[0],plus(f[1],more))+w[3]};
        }
    }
    double value(int i,int j) const {
        const auto& a=d[i];
        const auto& r=end.right[j];
        return plus(a[0]+r[0],plus(a[1]+r[1],a[2]+r[2]));
    }
    double score(int i,int j)const{return value(i,j);}
    double slope(int i,int j)const{return plus(d[i][1],d[i][2]+end.ratio[j]);}
    int dominance(int i,int k)const{return dominates(d[i].data(),d[k].data(),i,k);}
    bool can_dip(int i,int k)const{return d[i][2]>d[k][2] && d[i][1]<d[k][1];}
};

Four conditional(const Model& p,int i,int j) {
    Four ans=census::none;
    census::join(ans,p.L[i],p.R[j]);
    ans[0]=0;
    for(int c=1;c<4;++c)
        ans[c]=p.z[c]==NIL?0.:probability(ans[c]-p.z[c]);
    return ans;
}
void arr(py::dict& out,const char* key,const Four& d) {
    View<double> a(4);
    std::copy(d.begin(),d.end(),a.mutable_data());
    out[key]=a;
}

Stats linear(const Model& p,bool one) {
    // Rank one when we ask for exactly one interval or use the ordinary law.
    Stats out;
    double best=NIL,opened=NIL;
    int start=0;
    for(int j=0;j<p.n;++j) {
        const double open=one?p.L[j][0]:census::logsum(p.L[j]);
        const double close=one?p.R[j][0]:census::logsum(p.R[j]);
        if(open>=opened){opened=open;start=j;}
        const double val=opened+close;
        ++out.pairs;
        if(val>best || (val==best && j-start<out.j-out.i)) {
            best=val;
            out.i=start;out.j=j;
        }
    }
    return out;
}

void additional(positions::Address& state) {
    using positions::Suffix;
    const Model& law=state.law;
    const int n=law.n;
    std::array<Suffix,4> tree{Suffix(n),Suffix(n),Suffix(n),Suffix(n)};
    for(int i=n-1;i>=0;--i) {
        for(int b=0;b<4;++b) {
            Suffix& h=tree[b]; h.add(law.R,i,b);
            double mult=NIL;
            for(int a=0;a<4;++a) {
                const int c=census::category(a,b);
                if(law.z[c]!=NIL)mult=plus(mult,law.L[i][a]-law.z[c]);
            }
            if(mult==NIL)continue;
            double need=state.threshold-std::log(4.)-mult-1e-8;
            h.visit.push_back(h.spine.front());
            while(!h.visit.empty()) {
                int j=h.visit.back();h.visit.pop_back();
                ++state.probes;
                if(law.R[j][b]==NIL || law.R[j][b]<need)continue;
                ++state.passed;state.emit(i,j,false);
                if(h.left[j]>=0)h.visit.push_back(h.left[j]);
                if(h.right[j]>=0)h.visit.push_back(h.right[j]);
            }
        }
    }
}

py::dict table(View<double> scores,View<double> priors,double floor,bool keep,size_t limit) {
    require(scores.ndim()==2 && scores.shape(0)>0 && scores.shape(0)<=1000000 &&
            scores.shape(1)==2 && floor>0 && floor<=1 && limit>0 && limit<=size_t(std::numeric_limits<int>::max()));
    require(priors.ndim()==2 && priors.shape(1)==4 && priors.shape(0)<=10000);
    const int n=int(scores.shape(0));
    Law base(scores.data(),n);
    Model law(base);
    positions::Address high(law,floor,limit);
    {
        py::gil_scoped_release release;
        additional(high);
    }
    Ends ends(law);
    py::list answers;
    const double partition=census::logsum(law.z);
    const int rows=int(high.keep.size());
    for(py::ssize_t k=-1;k<priors.shape(0);++k) {
        Four w=census::none,prior{};
        double total=0;
        for(int c=0;c<4;++c) {
            if(k<0){
                w[c]=-partition;
                prior[c]=std::exp(law.z[c]-partition);
            } else {
                double value=priors.data()[4*k+c];
                require(value>=0 && value<=1 && (law.z[c]!=NIL || value==0));
                if(value>0)w[c]=std::log(value)-law.z[c];
                prior[c]=value;
            }
            total+=prior[c];
        }
        require(std::abs(total-1.)<1e-8);
        for(double& v:prior)v/=total;
        Stats report;
        double logmax;
        {
            py::gil_scoped_release release;
            Logarithms oracle(ends,w);
            Tree<Logarithms> tree(oracle,n);
            report=tree.solve();
            logmax=tree.maximum;
        }
        auto item=metrics(report);
        const auto answer=conditional(law,report.i,report.j);
        arr(item,"conditional",answer);
        arr(item,"prior",prior);
        item["score"]=probability(logmax);
        auto evaluate=[&](const Four& a) {return a[1]*prior[1]+a[2]*prior[2]+a[3]*prior[3];};
        item["posterior"]=evaluate(answer);
        double highmax=0.;
        for(const auto& row:high.keep)highmax=std::max(highmax,evaluate(row.conditional));
        item["above"]=highmax;
        item["bypass"]=int(std::max(prior[0],highmax)>=floor);
        if(k<0 || (prior[2]==0 && prior[3]==0 && prior[1]>0)) {
            const auto other=linear(law,k>=0);
            item["direct_i"]=other.i;
            item["direct_stop"]=other.j+1;
            item["direct"]=evaluate(conditional(law,other.i,other.j));
        }
        answers.append(item);
    }
    py::dict out;
    arr(out,"logz",law.z);
    out["winners"]=answers;
    out["rows"]=rows;
    out["passed"]=high.passed;
    out["tests"]=high.probes;
    out["exact"]=high.attempted;
    if(keep) {
        View<Id> spans({rows,2});
        View<double> table({rows,4});
        std::vector<int> ptr(n+1,0);
        for(const auto& row:high.keep)++ptr[row.b-row.a+1];
        for(int j=1;j<=n;++j)ptr[j]+=ptr[j-1];
        for(auto it=high.keep.rbegin();it!=high.keep.rend();++it) {
            int id=ptr[it->b-it->a]++;
            spans.mutable_data()[2*id]=it->a;
            spans.mutable_data()[2*id+1]=it->b+1;
            std::copy(it->conditional.begin(),it->conditional.end(),table.mutable_data()+4*id);
        }
        out["spans"]=spans;
        out["conditional"]=table;
    }
    return out;
}
}
PYBIND11_MODULE(_crown,m){
    m.def("table",&crown::table);
    m.def("exact",&crown::exact);
}
