// An integer, length-conditioned view of posterior position overlap.
// Each interval is [start, start+length). All arrays are row-major.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using I = int64_t;
using U = uint64_t;
using Big = __uint128_t;
template <class T> using In = py::array_t<T, py::array::c_style>;
using P = In<I>;
using W = In<int32_t>;
constexpr I Tickets = I(1) << 25, MaxCap = 512, S = I(1) << 17;
constexpr I Direct = I(1) << 31;

void check(bool a) {
    if (!a) throw std::invalid_argument("Invalid Dice weights, offsets or certificate domain");
}

I rows(const P &ptr, I n, I k) {
    check(ptr.ndim()==1 && ptr.size()>1 && ptr.data()[0]==0 && ptr.data()[ptr.size()-1]==n);
    check(k>=1 && k<=MaxCap && n<=16777216);
    for (I j=1; j<ptr.size(); ++j)
        check(ptr.data()[j-1] < ptr.data()[j] && ptr.data()[j]<=n);
    return ptr.size()-1;
}

py::tuple tickets(In<double> logits, P ptr, int cap, double time) {
    check(logits.ndim()==2 && logits.shape(1)==3 && time>=0. && time<=2.);
    const I n=logits.shape(0), k=cap, nq=rows(ptr,n,k);
    check(n*k<=64000000);
    for(I i=0;i<logits.size();++i) check(std::abs(logits.data()[i])<=128.);
    py::array_t<int32_t> mass({py::ssize_t(n),py::ssize_t(k)});
    py::array_t<double> error(nq);
    std::fill_n(mass.mutable_data(),n*k,0);
    for(I r=0;r<nq;++r) {
        I beg=ptr.data()[r],end=ptr.data()[r+1];
        const double* x=logits.data();
        double z=0.;
        std::vector<double> weights;
        weights.reserve((end-beg)*k);
        for(I i=beg;i<end;++i)
            for(I j=i;j<std::min(end,i+k);++j) {
                double w=std::exp(time*(x[3*i]+x[3*j+1]));
                z+=w;
                weights.push_back(w);
            }
        double sum=0., e=0.;
        I count=0,ix=0;
        for(I i=beg;i<end;++i)
            for(I j=i;j<std::min(end,i+k);++j) {
                double w=weights[ix++];
                sum+=w;
                I q=std::llround(Tickets*(sum/z));
                check(q>=count && q<=Tickets);
                mass.mutable_data()[i*k+j-i]=int32_t(q-count);
                e+=std::abs(w/z-double(q-count)/Tickets);
                count=q;
            }
        check(count==Tickets);
        error.mutable_data()[r]=.5*e;
    }
    return py::make_tuple(mass,error);
}

I facts(const W &w, const P &p) {
    check(w.ndim()==2);
    const I k=w.shape(1), nq=rows(p,w.shape(0),k);
    for(I r=0;r<nq;++r) {
        I total=0,end=p.data()[r+1];
        for(I i=p.data()[r];i<end;++i)
            for(I a=0;a<k;++a) {
                I q=w.data()[k*i+a];
                check(q>=0 && (!q || i+a<end));
                total+=q;
                check(total<=Tickets);
            }
        check(total>0);
    }
    return nq;
}

// A prefix per article and coordinate. An empty map asks for separate length counts.
py::array_t<I> project(W mass, P ptr, P left) {
    const I nq=facts(mass,ptr), n=mass.shape(0), k=mass.shape(1);
    check(left.ndim()==2 && left.shape(0)==k && left.shape(1)<=k);
    for(I i=0;i<left.size();++i) check(left.data()[i]>=-S && left.data()[i]<=S);
    bool raw=left.shape(1)==0;
    I rank=raw?k:left.shape(1);
    check((n+nq)*rank<=80000000);
    py::array_t<I> out({py::ssize_t(n+nq),py::ssize_t(rank)});
    std::fill_n(out.mutable_data(),out.size(),I(0));
    for(I r=0;r<nq;++r) {
        I beg=ptr.data()[r],end=ptr.data()[r+1];
        I *z=out.mutable_data()+(beg+r)*rank;
        // The extra first row is reserved for a zero prefix. The end sentinel is omitted.
        for(I i=beg;i<end;++i) {
            I *a=z+(i-beg+1)*rank;
            for(I j=0;j<std::min(end-i,k);++j) {
                I q=mass.data()[i*k+j];
                if (!q) continue;
                if (raw) {
                    a[j]+=q;
                    if (i+j+1<end) a[(j+1)*rank+j]-=q;
                } else {
                    const I *f=left.data()+j*rank;
                    for(I d=0;d<rank;++d) a[d]+=q*f[d];
                    if (i+j+1<end) {
                        I *b=a+(j+1)*rank;
                        for(I d=0;d<rank;++d) b[d]-=q*f[d];
                    }
                }
            }
        }
        // First prefix produces coverage. The second allows a constant-time range sum.
        for(int repeat=0;repeat<2;++repeat)
            for(I i=rank;i<(end-beg+1)*rank;++i) z[i]+=z[i-rank];
    }
    return out;
}

// Infer and check tight relative bounds using the exact integer coefficients.
py::array_t<I> bounds(P left,P right) {
    check(left.ndim()==2 && right.ndim()==2 && left.shape(0)==right.shape(0));
    I k=left.shape(0),h=left.shape(1);
    check(k>=1 && k<=MaxCap && h<=k && right.shape(1)==(h?h:k));
    for(I i=0;i<left.size();++i) check(left.data()[i]>=-S && left.data()[i]<=S);
    for(I i=0;i<right.size();++i) {
        I y=right.data()[i];
        check(h?(y>=-S && y<=S):(y>=0 && y<=Direct));
    }
    py::array_t<I> out({py::ssize_t(k),py::ssize_t(2)});
    for(I a=0;a<k;++a) {
        I low=std::numeric_limits<I>::max(),high=0;
        for(I b=0;b<k;++b) {
            I c=0;
            if (!h) c=right.data()[a*k+b];
            else for(I d=0;d<h;++d) c+=left.data()[b*h+d]*right.data()[a*h+d];
            I v=c*(a+b+2);
            low=std::min(low,v);
            high=std::max(high,v);
        }
        check(low>0 && high<=4*(h?S*S:Direct));
        out.mutable_data()[2*a]=low;
        out.mutable_data()[2*a+1]=high;
    }
    return out;
}

struct Pair {
    I best=-1, next=-1, at=-1;
    void add(I score,I begin) {
        if (score>best) {next=best; best=score; at=begin;}
        else if(score>next) next=score;
    }
};

// Any approximate choice is useful as a proposal. A separate exact inequality
// proves the winner only if it dominates every alternative including ties.
py::array_t<I> decode(P z,P ptr,P left,P right) {
    auto range=bounds(left,right);
    check(ptr.ndim()==1 && ptr.size()>1 && z.ndim()==2);
    I k=left.shape(0), h=right.shape(1), nq=ptr.size()-1;
    check(z.shape(1)==h && rows(ptr,z.shape(0)-nq,k)==nq);
    py::array_t<I> answer({py::ssize_t(nq),py::ssize_t(8)});
    for(I r=0;r<nq;++r) {
        const I n=ptr.data()[r+1]-ptr.data()[r], limit=std::min(k,n);
        const I *x=z.data()+(ptr.data()[r]+r)*h;
        std::vector<Pair> values(limit);
        I winner=0;
        for(I a=0;a<limit;++a) {
            const I *row=right.data()+a*h;
            Pair &v=values[a];
            for(I i=0;i<n-a;++i) {
                const I *lo=x+i*h,*hi=lo+(a+1)*h;
                // Unsigned ring arithmetic. For a valid writer the final result lies in [0,2^60].
                U y=0;
                for(I d=0;d<h;++d) y+=(U(hi[d])-U(lo[d]))*U(row[d]);
                check(y <= U(1)<<60);
                v.add(I(y),i);
            }
            if(v.best>values[winner].best) winner=a;
        }
        I rival=-1, alpha=1, rival_len=0;
        for(I a=0;a<limit;++a) {
            I y=(a==winner)?values[a].next:values[a].best;
            I bound=range.data()[2*a];
            if (y<0) continue;
            if(rival<0 || Big(y)*alpha>Big(rival)*bound) {rival=y; alpha=bound; rival_len=a+1;}
        }
        const I beta=range.data()[2*winner+1], top=values[winner].best;
        I *out=answer.mutable_data()+8*r;
        out[0]=values[winner].at; out[1]=out[0]+winner+1;
        out[2]=(rival<0 || Big(top)*alpha>Big(rival)*beta);
        out[3]=top; out[4]=beta; out[5]=rival; out[6]=alpha; out[7]=rival_len;
    }
    return answer;
}

// Full, exact reference for answers of up to 30 positions. Handles ties deterministically.
py::array_t<I> reference(P z,P ptr) {
    check(z.ndim()==2 && ptr.ndim()==1 && ptr.size()>1);
    I k=z.shape(1),nq=ptr.size()-1;
    check(k<=30 && rows(ptr,z.shape(0)-nq,k)==nq);
    Big den=1;
    for(I d=2;d<=2*k;++d) den=den/std::gcd(I(den%d),d)*d;
    check(den<(Big(1)<<88));
    std::vector<Big> coeff(k*k);
    for(I a=0;a<k;++a) for(I b=0;b<k;++b) coeff[a*k+b]=(2*den)/(a+b+2);
    py::array_t<I> answer({py::ssize_t(nq),py::ssize_t(5)});
    for(I r=0;r<nq;++r) {
        I n=ptr.data()[r+1]-ptr.data()[r];
        const I *x=z.data()+(ptr.data()[r]+r)*k;
        Big high=0;
        I start=-1,width=0,ties=0;
        for(I a=0;a<std::min(n,k);++a) {
            const Big *row=coeff.data()+a*k;
            for(I i=0;i<n-a;++i) {
                const I *lo=x+i*k,*hi=lo+(a+1)*k;
                Big value=0;
                for(I b=0;b<k;++b) value+=(U(hi[b])-U(lo[b]))*row[b];
                check(value<=den*Tickets);
                if (value>high) {high=value; start=i; width=a+1; ties=1;}
                else if (value==high) ++ties;
            }
        }
        check(start>=0);
        I *out=answer.mutable_data()+r*5;
        out[0]=start; out[1]=start+width; out[2]=ties;
        out[3]=I(high>>56); out[4]=I(high&((Big(1)<<56)-1));
    }
    return answer;
}
}
PYBIND11_MODULE(_dice,m) {
    m.def("tickets",&tickets);
    m.def("project",&project);
    m.def("reference",&reference);
    m.def("read",&decode);
    m.def("bounds",&bounds);
}
