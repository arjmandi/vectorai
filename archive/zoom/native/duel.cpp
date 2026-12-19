// Coarse overlap bounds select a set of possible maximizers. Only local
// neighborhoods of the survivors can contribute to the exact second look.
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using I = int64_t;
using U = uint64_t;
using Big = __uint128_t;
template <class T> using In = py::array_t<T,py::array::c_style>;
using P = In<I>;
using W = In<int32_t>;
constexpr I MAX = I(1)<<25;

void check(bool value) {
    if (!value) throw std::invalid_argument("Invalid interval evidence or dimensions");
}

I rows(const P &p, I n, I k) {
    check(k>=1 && k<=512 && n>0 && n<=16777216 && p.ndim()==1 && p.size()>=2);
    const I *b=p.data();
    check(b[0]==0 && b[p.size()-1]==n);
    for(I i=1;i<p.size();++i) check(b[i]>b[i-1] && b[i]<=n);
    return p.size()-1;
}

py::array_t<I> shortcut(W w,P p) {
    check(w.ndim()==2);
    I k=w.shape(1), nq=rows(p,w.shape(0),k);
    py::array_t<I> out({py::ssize_t(nq),py::ssize_t(3)});
    for(I u=0;u<nq;++u) {
        I a=p.data()[u],b=p.data()[u+1],best=0,pos=0,m=0,total=0;
        for(I i=a;i<b;++i) {
            for(I j=0;j<k;++j) {
                I q=w.data()[i*k+j];
                check(q>=0 && (!q || i+j<b));
                total+=q;
                check(total<=MAX);
                if(q>best) {best=q;pos=i-a;m=j+1;}
            }
        }
        check(total>0);
        I *s=out.mutable_data()+3*u;
        s[0]=pos;s[1]=pos+m;s[2]=best*5>4*total;
    }
    return out;
}

struct Top {
    I best=-1, next=-1, at=-1;
    void put(I x,I id) {
        if(x>best) {next=best;best=x;at=id;}
        else if(x>next) next=x;
    }
};

inline I dot(const I *x,const I *v,I i,I m,I h) {
    const I *a=x+i*h,*b=a+m*h;
    U sum=0;
    for(I r=0;r<h;++r) sum+=(U(b[r])-U(a[r]))*U(v[r]);
    check(sum<=(U(1)<<60));
    return I(sum);
}

py::tuple screen(P z,P p,P right,P bound) {
    check(z.ndim()==2 && p.ndim()==1 && right.ndim()==2 && bound.ndim()==2);
    I k=right.shape(0),h=right.shape(1),nq=rows(p,z.shape(0)-p.size()+1,k);
    check(k>=h && h>=1 && z.shape(1)==h && bound.shape(0)==k && bound.shape(1)==2);
    for(I j=0;j<k;++j) check(bound.data()[2*j]>0 && bound.data()[2*j+1]>=bound.data()[2*j] && bound.data()[2*j+1]<=(I(1)<<36));
    py::array_t<I> stats({py::ssize_t(nq),py::ssize_t(3)});
    std::vector<std::array<int32_t,3>> items;
    items.reserve(nq);
    for(I u=0;u<nq;++u) {
        I n=p.data()[u+1]-p.data()[u],limit=std::min(n,k);
        const I *x=z.data()+(p.data()[u]+u)*h;
        std::vector<Top> t(limit);
        I lo=0,base=1;
        for(I m=1;m<=limit;++m) {
            Top &r=t[m-1];
            const I *v=right.data()+(m-1)*h;
            for(I i=0;i<=n-m;++i) r.put(dot(x,v,i,m,h),i);
            I high=bound.data()[2*m-1];
            if(Big(r.best)*base>Big(lo)*high) {lo=r.best;base=high;}
        }
        check(lo>0);
        I first=I(items.size()),kept=0,revisited=0;
        for(I m=1;m<=limit;++m) {
            const Top &r=t[m-1];
            I low=bound.data()[2*m-2];
            const auto need=[&](I y) {return y>=0 && Big(y)*base>=Big(lo)*low;};
            if(!need(r.best)) continue;
            ++kept;
            if(!need(r.next)) {
                items.push_back({int32_t(u),int32_t(r.at),int32_t(m)});
            } else {
                const I *v=right.data()+(m-1)*h;
                revisited+=n-m+1;
                for(I i=0;i<=n-m;++i)
                    if(need(dot(x,v,i,m,h))) items.push_back({int32_t(u),int32_t(i),int32_t(m)});
            }
        }
        I *s=stats.mutable_data()+3*u;
        s[0]=kept; s[1]=revisited; s[2]=I(items.size())-first;
        check(s[2]>=1);
    }
    py::array_t<int32_t> list({py::ssize_t(items.size()),py::ssize_t(3)});
    for(size_t j=0;j<items.size();++j)
        std::copy(items[j].begin(),items[j].end(),list.mutable_data()+3*j);
    return py::make_tuple(stats,list);
}

// Rows have already been checked at projection. Invalid offsets are always rejected.
py::tuple counts(W w,P p,W candidates) {
    check(w.ndim()==2 && candidates.ndim()==2 && candidates.shape(1)==3);
    const I k=w.shape(1), nq=rows(p,w.shape(0),k), n=candidates.shape(0);
    check(n<=65536);
    py::array_t<I> result({py::ssize_t(n),py::ssize_t(k)});
    I accessed=0;
    // Many adjacent contenders can share the same local table. Bound scratch by
    // 2^21 integer entries regardless of the total length of the document.
    if(n>=32 && k>30 && candidates.data()[0]==candidates.data()[3*(n-1)]) {
        I u=candidates.data()[0];
        check(u>=0 && u<nq);
        I len=p.data()[u+1]-p.data()[u],begin=len,end=0;
        for(I x=0;x<n;++x) {
            const int32_t *r=candidates.data()+x*3;
            I a=r[1],b=a+r[2];
            check(r[0]==u && a>=0 && b>a && b<=len && b-a<=k);
            begin=std::min(begin,std::max(I(0),a-k+1));
            end=std::max(end,b);
        }
        if((end-begin+1)*k <= I(1)<<21 && 4*(end-begin)<k*n) {
            const int32_t *q=w.data()+k*p.data()[u];
            std::vector<I> table((end-begin+1)*k,0);
            for(I i=begin;i<end;++i) {
                I *cell=table.data()+(i-begin+1)*k;
                I count=std::min(k,len-i);
                accessed+=count;
                for(I j=1;j<=count;++j) {
                    I val=q[i*k+j-1];
                    cell[j-1]+=val;
                    if(i+j<end) cell[j*k+j-1]-=val;
                }
            }
            for(int t=0;t<2;++t)
                for(I i=k;i<I(table.size());++i) table[i]+=table[i-k];
            for(I x=0;x<n;++x) {
                const int32_t *r=candidates.data()+x*3;
                I a=r[1]-begin,b=a+r[2];
                for(I j=0;j<k;++j)
                    result.mutable_data()[x*k+j]=table[b*k+j]-table[a*k+j];
            }
            return py::make_tuple(result,accessed);
        }
    }
    for(I x=0;x<n;++x) {
        const int32_t *r=candidates.data()+x*3;
        const I u=r[0],a=r[1],b=a+r[2];
        check(u>=0 && u<nq && a>=0 && b>a && b-a<=k);
        const I size=p.data()[u+1]-p.data()[u];
        check(b<=size);
        const int32_t *q=w.data()+k*p.data()[u];
        I *out=result.mutable_data()+x*k;
        std::fill_n(out,k,I(0));
        for(I i=std::max(I(0),a-k+1);i<b;++i) {
            I stop=std::min(k,size-i);
            I first=std::max(I(1),a-i+1);
            accessed+=stop-first+1;
            for(I j=first;j<=stop;++j)
                out[j-1]+=I(q[i*k+j-1])*(std::min(i+j,b)-std::max(i,a));
        }
    }
    return py::make_tuple(result,accessed);
}

// Explicit common denominator. At most 84+25 bits for the full valid posterior.
py::array_t<I> compact(P matrix,W items) {
    check(matrix.ndim()==2 && items.ndim()==2 && items.shape(1)==3 &&
          matrix.shape(0)==items.shape(0));
    const I k=matrix.shape(1), n=matrix.shape(0);
    check(k>=1 && k<=30);
    Big den=1;
    for(I i=2;i<=2*k;++i) den=den/std::gcd(I(den%i),i)*i;
    std::array<Big,61> coefficient{};
    for(I i=2;i<=2*k;++i) coefficient[i]=2*den/i;
    py::array_t<I> out({py::ssize_t(n),py::ssize_t(2)});
    for(I i=0;i<n;++i) {
        const I m=items.data()[3*i+2];
        check(m>=1&&m<=k);
        Big z=0;
        for(I j=1;j<=k;++j) {
            I q=matrix.data()[i*k+j-1];
            check(q>=0 && q<=MAX*k);
            z+=U(q)*coefficient[j+m];
        }
        check(z<=den*MAX);
        out.mutable_data()[2*i]=I(z>>56);
        out.mutable_data()[2*i+1]=I(z&((Big(1)<<56)-1));
    }
    return out;
}
}
PYBIND11_MODULE(_duel,m) {
    m.def("compact",&compact);
    m.def("screen",&screen);
    m.def("shortcut",&shortcut);
    m.def("counts",&counts);
}
