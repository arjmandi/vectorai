// A score-height tree with symmetric Laurent polynomials.
// Every marginal is obtained by differentiating one scalar integral.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;
using P = std::vector<double>;
using C = std::complex<double>;
using D = py::array_t<double, py::array::c_style>;
using B = py::array_t<bool, py::array::c_style>;

static void check(bool yes) {
    if (!yes) throw std::invalid_argument("Check strip circuit inputs");
}
static int degree(const P& v) { return static_cast<int>(v.size())-1; }
static double scale(const P& v) {
    double x=0.;
    for (double a:v) x=std::max(x,std::abs(a));
    return x;
}
static void multiply(P& v,double s) {
    if (s!=1.) for (double& x:v) x*=s;
}

// The coefficients at positive and negative indices are the same. Therefore
// the DFT of either real coefficient sequence is real. Pack the two transforms
// after scaling each sequence separately. The second transform needs no sign
// change, because the pointwise product is itself real and even.
struct Engine {
    std::vector<C> roots, values;
    std::uint64_t fft_count=0, plain_count=0;
    int peak=0;
    bool direct=false;
    void ensure(int n) {
        const double pi=std::acos(-1.);
        const int old=std::max<int>(1,roots.size());
        if (n>old) {
            roots.resize(n);
            for (int h=old;h<n;h*=2) {
                for (int k=0;k<h;++k) {
                    const double a=(pi/h)*k;
                    roots[h+k]=C(std::cos(a),std::sin(a));
                }
            }
        }
        values.assign(n,C(0.,0.));
        peak=std::max(peak,n);
    }
    void fft(int n) {
        C* a=values.data();
        for (int i=1,j=0;i<n;++i) {
            int bit=n>>1;
            for (;j&bit;bit>>=1) j^=bit;
            j^=bit;
            if (i<j) std::swap(a[i],a[j]);
        }
        for (int h=1;h<n;h*=2) {
            const C* rt=roots.data()+h;
            for (int i=0;i<n;i+=2*h) {
                for (int j=0;j<h;++j) {
                    const C z=a[i+j+h];
                    const C t(rt[j].real()*z.real()-rt[j].imag()*z.imag(),
                              rt[j].real()*z.imag()+rt[j].imag()*z.real());
                    const C x=a[i+j];
                    a[i+j]=x+t;
                    a[i+j+h]=x-t;
                }
            }
        }
    }
    P product(const P& a,const P& b,int out=-1) {
        const int x=degree(a), y=degree(b);
        if (out<0) out=x+y;
        check(x>=0 && y>=0 && out<=x+y && out>=0);
        P d(out+1,0.);
        // At nonzero output degree each of the two opposite coefficients
        // is stored just once. At the center both cross terms contribute.
        if (direct || std::min(x,y)<=18 || std::uint64_t(x)*y<=10000) {
            ++plain_count;
            for (int i=0;i<=std::min(out,x);++i) d[i]+=a[i]*b[0];
            for (int j=1;j<=std::min(out,y);++j) d[j]+=a[0]*b[j];
            for (int i=1;i<=x;++i) {
                const double u=a[i];
                for (int j=1;j<=std::min(out-i,y);++j)
                    d[i+j]+=u*b[j];
                for (int j=std::max(1,i-out);j<=std::min(i-1,y);++j)
                    d[i-j]+=u*b[j];
                if (i<=y) d[0]+=2.*u*b[i];
                for (int j=i+1;j<=std::min(y,i+out);++j)
                    d[j-i]+=u*b[j];
            }
            return d;
        }
        const double ax=scale(a), bx=scale(b);
        if (ax==0. || bx==0.) return d;
        int n=1;
        while (n<=x+y+out) n*=2;
        // A transposed product can request a short middle range. Keep
        // both inputs unaliased even when this range is very short.
        while (n<=2*std::max(x,y)) n*=2;
        ensure(n);
        ++fft_count;
        for (int i=0;i<=std::max(x,y);++i) {
            const C z(i<=x?a[i]/ax:0., i<=y?b[i]/bx:0.);
            values[i]=z;
            if (i) values[n-i]=z;
        }
        fft(n);
        values[0]=C(values[0].real()*values[0].imag(),0.);
        for (int i=1;i<=n/2;++i) {
            const C z=(values[i]+values[n-i])*0.5;
            values[i]=values[n-i]=C(z.real()*z.imag(),0.);
        }
        fft(n);
        const double weight=ax*bx/n;
        d[0]=values[0].real()*weight;
        for (int i=1;i<=out;++i)
            d[i]=0.5*(values[i].real()+values[n-i].real())*weight;
        return d;
    }
};

struct Term {
    double center, slope; // slope is a single Laurent coefficient
    int j;
};

// A short-lived tape for a balanced product at one link of the tree.
// Recover the tape locally during the reverse sweep.
struct Group {
    Engine& engine;
    std::vector<Term> factors;
    std::vector<P> record;
    double multiplier=1.;
    explicit Group(Engine& e):engine(e) {}
    void include(int j,double left,double right) {
        if (left==right) multiplier*=left;
        else factors.push_back({0.5*(left+right),0.25*(right-left),j});
    }
    P factor(int k) const { return P{factors[k].center,factors[k].slope}; }
    int size() const { return static_cast<int>(factors.size()); }
    P build(int a,int b,bool save) {
        if (a+1==b) return factor(a);
        const int k=(a+b)/2;
        P left=build(a,k,save), right=build(k,b,save);
        if (!save) return engine.product(left,right);
        if (a+1<k) record[(a+k)/2]=std::move(left);
        if (k+1<b) record[(k+b)/2]=std::move(right);
        const P& x=a+1==k?left:record[(a+k)/2];
        const P& y=k+1==b?right:record[(k+b)/2];
        return engine.product(x,y);
    }
    void back(int a,int b,const P& adj,P& prices) {
        if (a+1==b) {
            const auto term=factors[a];
            prices[term.j]+=4.*term.slope*adj[0];
            return;
        }
        const int k=(a+b)/2;
        P one,two;
        if (a+1==k) one=factor(a);
        if (k+1==b) two=factor(k);
        const P& x=a+1==k?one:record[(a+k)/2];
        const P& y=k+1==b?two:record[(k+b)/2];
        back(a,k,engine.product(adj,y,k-a),prices);
        back(k,b,engine.product(adj,x,b-k),prices);
    }
    P apply(const P& x) {
        P result=size()?engine.product(build(0,size(),false),x):x;
        multiply(result,multiplier);
        return result;
    }
    P reverse(const P& parent,const P& x,P& prices) {
        // The parent may have more coefficients than this branch.
        const int upto=degree(x)+size();
        if (upto>degree(parent)) throw std::runtime_error("Missing adjoint");
        P adj(parent.begin(),parent.begin()+upto+1);
        multiply(adj,multiplier);
        if (!size()) return adj;
        record.resize(size());
        P w=build(0,size(),true);
        back(0,size(),engine.product(adj,x,size()),prices);
        return engine.product(adj,w,degree(x));
    }
};

struct Edge {
    double height, a, b;
    int site, previous, next;
};

struct Solver {
    std::vector<Edge> ev;
    std::vector<P> tape;
    Engine engine;
    P prices;
    int last;
    std::uint64_t terms=0, coefficients=0;
    explicit Solver(int n):prices(n,0.) {}
    void prepare(D keep,D skip,D values,D mass,B fixed) {
        const int n=keep.size(), k=values.shape(1);
        auto q=keep.data(), prior=skip.data(), v=values.data(), p=mass.data();
        auto known=fixed.data();
        ev.reserve(static_cast<size_t>(n)*(k+1)+2);
        ev.push_back({0.,0.,0.,-1,0,0});
        for (int i=0;i<n;++i) {
            check(q[i]>=0. && q[i]<=1. && prior[i]>=0. && prior[i]<=1e15);
            double sum=0.;
            for (int j=0;j<k;++j) {
                auto r=static_cast<size_t>(i)*k+j;
                check(v[r]>=0. && v[r]<=1e15 && p[r]>=0. && p[r]<=1.);
                sum+=p[r];
            }
            check(std::abs(sum-1.)<1e-10);
            if (q[i]==0.) continue;
            ev.push_back({prior[i],q[i],known[i]?q[i]:0.,i,0,0});
            if (known[i]) continue;
            for (int j=0;j<k;++j) {
                auto r=static_cast<size_t>(i)*k+j;
                if (p[r]!=0.) ev.push_back({v[r],0.,q[i]*(p[r]/sum),i,0,0});
            }
        }
        std::sort(ev.begin()+1,ev.end(),[](const Edge& a,const Edge& b){
            if (a.height!=b.height) return a.height<b.height;
            return a.site<b.site;
        });
        last=static_cast<int>(ev.size());
        ev.push_back({ev.back().height,1.,1.,-1,0,0});
        std::vector<int> seen(n);
        P zero(n),one(n);
        for (int i=0;i<n;++i) zero[i]=one[i]=1.-q[i];
        for (int r=1;r<last;++r) {
            Edge& e=ev[r];
            const int j=e.site;
            e.previous=seen[j]; e.next=last;
            if (seen[j]) ev[seen[j]].next=r;
            seen[j]=r;
            const double a=e.a,b=e.b;
            e.a=zero[j]; e.b=one[j]; // before this change
            zero[j]+=a; one[j]+=b;
        }
        tape.resize(last);
    }
    void collect(Group& g,int l,int k,int r,bool left) {
        if (left) {
            for (int b=k;b<r;++b) {
                const Edge& e=ev[b];
                if (e.previous<=l) g.include(e.site,e.a,e.b);
            }
        } else {
            for (int b=l+1;b<=k;++b) {
                const Edge& e=ev[b];
                if (e.next>=r) {
                    const Edge& next=ev[e.next]; // after this change
                    g.include(e.site,next.a,next.b);
                }
            }
        }
    }
    P leaf(int l) const {return P{ev[l+1].height-ev[l].height};}
    P attach(int l,int k,int r,bool left) {
        const int a=left?l:k,b=left?k:r;
        Group g(engine);
        collect(g,l,k,r,left);
        terms+=g.size();
        if (a+1==b) return g.apply(leaf(a));
        return g.apply(tape[(a+b)/2]);
    }
    void build(int l,int r) {
        if (l+1==r) return;
        const int k=(l+r)/2;
        build(l,k); build(k,r);
        P a=attach(l,k,r,true), b=attach(l,k,r,false);
        if (a.size()<b.size()) a.swap(b);
        for (size_t j=0;j<b.size();++j) a[j]+=b[j];
        coefficients+=a.size();
        tape[k]=std::move(a);
    }
    P down(int l,int k,int r,bool left,const P& parent) {
        const int a=left?l:k,b=left?k:r;
        Group g(engine);
        collect(g,l,k,r,left);
        if (a+1==b) return g.reverse(parent,leaf(a),prices);
        P x;
        x.swap(tape[(a+b)/2]);
        return g.reverse(parent,x,prices);
    }
    void backwards(int l,int r,const P& parent) {
        if (l+1==r) return;
        const int k=(l+r)/2;
        backwards(l,k,down(l,k,r,true,parent));
        backwards(k,r,down(l,k,r,false,parent));
    }
};

static py::tuple solve(D keep,D skip,D values,D mass,B fixed,bool direct) {
    check(keep.ndim()==1 && keep.size()>0 && keep.size()<=4194304);
    check(skip.ndim()==1 && fixed.ndim()==1 && skip.size()==keep.size() && fixed.size()==keep.size());
    check(values.ndim()==2 && mass.ndim()==2 && values.shape(0)==keep.size());
    check(mass.shape(0)==keep.size() && values.shape(1)==mass.shape(1) &&
          values.shape(1)>0 && values.shape(1)<=16384 && values.size()<=16777216);
    Solver s(keep.size());
    s.engine.direct=direct;
    s.prepare(keep,skip,values,mass,fixed);
    s.build(0,s.last);
    P root;
    if (s.last==1) root=s.leaf(0);
    else root.swap(s.tape[s.last/2]);
    const int d=degree(root);
    P adj(d+1,0.);
    for (int j=0;j<=d;j+=2) adj[j]=1./(static_cast<double>(j)*j-1.);
    s.backwards(0,s.last,adj);
    // Return the positive utility over the path, in the same Laurent basis.
    D coeff(d+1), result(keep.size());
    coeff.mutable_data()[0]=s.ev.back().height-root[0];
    for (int j=1;j<=d;++j) coeff.mutable_data()[j]=-root[j];
    std::copy(s.prices.begin(),s.prices.end(),result.mutable_data());
    py::dict audit;
    audit["sites"]=keep.size();
    audit["events"]=s.last-1;
    audit["degree"]=d;
    audit["varying"]=s.terms;
    audit["tape"]=s.coefficients;
    audit["plain"]=s.engine.plain_count;
    audit["fast"]=s.engine.fft_count;
    audit["peak"]=s.engine.peak;
    return py::make_tuple(coeff,result,audit);
}

static D convolve(D x,D y,int out,bool direct) {
    check(x.ndim()==1 && y.ndim()==1 &&
          x.size()>0 && y.size()>0 && x.size()+y.size()<=16777216 &&
          out>=-1 && out<=x.size()+y.size()-2);
    Engine a;
    a.direct=direct;
    P ans=a.product(P(x.data(),x.data()+x.size()),P(y.data(),y.data()+y.size()),out);
    D result(ans.size());
    std::copy(ans.begin(),ans.end(),result.mutable_data());
    return result;
}

PYBIND11_MODULE(_strips,m) {
    m.def("solve",&solve,"All integrated prices and the value along the common path");
    m.def("convolve",&convolve,"Symmetric Laurent product or diagonal restriction");
}
