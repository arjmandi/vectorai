// Window allocation and tangents for a weighted sum of elementary symmetric means.
// All prices count intact source words. A state can contain a partial paragraph,
// never a fractional loan of a sentence.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using std::vector;
using E = std::array<double,5>;
using Real = py::array_t<double,py::array::c_style | py::array::forcecast>;
using Index = py::array_t<int,py::array::c_style | py::array::forcecast>;

static E extend(E a,double x) {
    for(int h=4;h>0;--h) a[h]+=x*a[h-1];
    return a;
}

struct Objective {
    int n;
    vector<double> w,linear;
    E multiplier;
    Objective(Real weights,Real additive,Real coefficients) {
        if(weights.ndim()!=1||additive.ndim()!=1||coefficients.ndim()!=1||
          weights.size()==0||weights.size()>4096||weights.size()!=additive.size()||
          coefficients.size()!=4) throw std::invalid_argument("Check field size");
        n=int(weights.size());
        for(int i=0;i<n;++i) {
            double a=weights.at(i),b=additive.at(i);
            if(!(a>1e-35&&a<=1e5&&b>=0&&b<=1e8))
                throw std::invalid_argument("Invalid field parameters");
            w.push_back(a);linear.push_back(b);
        }
        multiplier[0]=0;
        for(int h=1;h<=4;++h) {
            multiplier[h]=coefficients.at(h-1);
            if(!(multiplier[h]>=0&&multiplier[h]<=1e40))
                throw std::invalid_argument("Invalid degree parameter");
        }
    }

    double value(const vector<double>& x) const {
        E e{1,0,0,0,0};
        double score=0;
        for(int i=0;i<n;++i) {
            score+=linear[i]*x[i];
            e=extend(e,w[i]*x[i]);
        }
        for(int h=1;h<=4&&h<=n;++h) score+=multiplier[h]*std::pow(e[h],1./h);
        return score;
    }

    // Prefix and suffix products avoid subtracting the strongest term from a near tie.
    vector<double> gradient(const vector<double>& x) const {
        vector<E> left(n+1);
        left[0]=E{1,0,0,0,0};
        for(int i=0;i<n;++i) {
            if(!(x[i]>0&&x[i]<=1+1e-12)) throw std::invalid_argument("Use a positive tangent");
            left[i+1]=extend(left[i],x[i]*w[i]);
        }
        E scale{0,0,0,0,0};
        const auto& e=left[n];
        for(int h=1;h<=4&&h<=n;++h) {
            if(multiplier[h]==0) continue;
            if(!(e[h]>0)) throw std::runtime_error("Tangent underflow");
            scale[h]=multiplier[h]*std::pow(e[h],1./h)/(h*e[h]);
        }
        vector<double> val(linear);
        E right{1,0,0,0,0};
        for(int i=n-1;i>=0;--i) {
            for(int h=1;h<=4&&h<=n;++h) {
                double elementary=0;
                for(int r=0;r<h;++r) elementary+=left[i][r]*right[h-1-r];
                val[i]+=scale[h]*w[i]*elementary;
            }
            right=extend(right,w[i]*x[i]);
            if(!std::isfinite(val[i])) throw std::runtime_error("Invalid gradient");
        }
        return val;
    }
};

struct Offer {
    vector<int> choice;
    vector<double> x;
    double score;
    int words;
};

struct Store {
    int n,budget;
    vector<int> p,fee;
    vector<double> mass;
    vector<int> take;
    Store(Index offsets,Index cost,Real activation,int limit,int count) : n(count),budget(limit) {
        if(limit<0||limit>4096||offsets.ndim()!=1||offsets.size()!=n+1||
          activation.ndim()!=1||cost.ndim()!=1||cost.size()!=activation.size()||
          offsets.at(0)!=0||offsets.at(n)!=cost.size()||cost.size()>2000000||
          (n+1)*(budget+1)>8388608)
            throw std::invalid_argument("Check window dimensions");
        for(int i=0;i<=n;++i) {
            if(i&&offsets.at(i-1)>=offsets.at(i)) throw std::invalid_argument("Empty offer set");
            p.push_back(offsets.at(i));
        }
        for(int i=0;i<cost.size();++i) {
            if(!(activation.at(i)>=0&&activation.at(i)<=1+1e-12)||
               cost.at(i)<0||cost.at(i)>10000000) throw std::invalid_argument("Check exposure");
            fee.push_back(cost.at(i));mass.push_back(activation.at(i));
        }
        take.resize(n*(budget+1));
    }

    Offer best(const vector<double>& price) {
        // DP by exact price. Prefer the least total price when several plans have the same gain.
        const double bad=-std::numeric_limits<double>::infinity();
        vector<double> a(budget+1,bad),b(budget+1);
        a[0]=0.;
        for(int i=0;i<n;++i) {
            std::fill(b.begin(),b.end(),bad);
            int* choice=take.data()+i*(budget+1);
            for(int j=p[i];j<p[i+1];++j) {
                int w=fee[j];
                if(w>budget) continue;
                double amount=price[i]*mass[j];
                for(int cap=w;cap<=budget;++cap) {
                    double offer=a[cap-w]+amount;
                    if(offer>b[cap]) {
                        b[cap]=offer;
                        choice[cap]=j;
                    }
                }
            }
            a.swap(b);
        }
        int last=int(std::max_element(a.begin(),a.end())-a.begin());
        if(!std::isfinite(a[last])) throw std::invalid_argument("Budget cannot hold earlier windows");
        Offer out{vector<int>(n),vector<double>(n),a[last],last};
        for(int i=n-1;i>=0;--i) {
            int k=take[i*(budget+1)+last];
            out.choice[i]=k-p[i];out.x[i]=mass[k];last-=fee[k];
        }
        if(last!=0) throw std::runtime_error("Bad recovery");
        return out;
    }
};

static py::tuple tangent(Real w, Real a, Real c, Real x) {
    Objective f(w,a,c);
    if(x.ndim()!=1||x.size()!=f.n) throw std::invalid_argument("Check trial point");
    vector<double> z(x.data(),x.data()+x.size());
    auto g=f.gradient(z);
    Real y(f.n);
    std::copy(g.begin(),g.end(),y.mutable_data());
    return py::make_tuple(f.value(z),y);
}

static py::tuple trace(Real w, Real a, Real c, Index offsets, Index cost, Real mass,
                      int budget,int steps,double tol) {
    Objective f(w,a,c);
    Store k(offsets,cost,mass,budget,f.n);
    if(steps<=0||steps>256||!(tol>=0&&tol<=1)) throw std::invalid_argument("Check step count");
    vector<double> state(f.n,1.);
    const double full=f.value(state);
    double bound=full,best=-1.;
    vector<int> selected,history,trial;
    vector<double> meters;
    int used=budget+1;
    for(int j=0;j<steps;++j) {
        auto z=k.best(f.gradient(state));
        double quality=f.value(z.x);
        bound=std::min(bound,z.score);
        if(quality>best||(quality==best&&used>z.words)) {
            selected=z.choice;
            used=z.words;best=quality;
        }
        if(best>bound+1e-9*std::max(1.,full)) throw std::runtime_error("Upper bound failed");
        history.insert(history.end(),selected.begin(),selected.end());
        trial.insert(trial.end(),z.choice.begin(),z.choice.end());
        meters.insert(meters.end(),{quality,best,bound,full,double(used),z.score});
        if(tol>0&&bound-best<=tol*full) break;
        // Exact solution of dX/dt = proposal - X over log((j+3)/(j+1)).
        // Remain in the strictly positive orthant even after an empty view.
        const double fraction=2./(j+3.);
        for(int i=0;i<f.n;++i)
            state[i]=(1.-fraction)*state[i]+fraction*z.x[i];
    }
    int t=int(meters.size())/6;
    Index bestplan({t,f.n}),candidate({t,f.n});
    Real level({t,6});
    std::copy(history.begin(),history.end(),bestplan.mutable_data());
    std::copy(trial.begin(),trial.end(),candidate.mutable_data());
    std::copy(meters.begin(),meters.end(),level.mutable_data());
    return py::make_tuple(bestplan,candidate,level);
}

PYBIND11_MODULE(_finish_field,m) {
    m.def("trace",&trace);
    m.def("tangent",&tangent);
}
