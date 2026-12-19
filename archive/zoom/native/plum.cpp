// Expected F1 for an exact finite distribution over original quotation intervals.
// Input words are occurrence IDs, which also handle repeated normalized words.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace py=pybind11;
namespace {
using U=uint64_t;
using Big=__uint128_t;
template<class T> using Input=py::array_t<T,py::array::c_style>;
using I=Input<int32_t>;
constexpr int K=30;
constexpr int L=31;
constexpr int Columns=13;
void need(bool x) {
    if(!x) throw std::invalid_argument("Check quotation table, probabilities and limits");
}

struct Hash{
    size_t operator()(const std::vector<int>& words) const noexcept {
        U x=1469598103934665603ULL;
        for(int w:words) x=(x^U(w+1))*1099511628211ULL;
        return size_t(x);
    }
};
Big lcm(int k){
    Big c=1;
    for(int i=1;i<=2*k;++i) c=c/std::gcd(U(c%i),U(i))*U(i);
    return c;
}

struct Table{
    int n, atoms, count, limit;
    Big den;
    std::vector<int> group,off,items;
    std::array<Big,2*K+1> inverse{};
    Table(I pointer,I word){
        need(pointer.ndim()==1 && pointer.size()>1 && pointer.size()<=12289);
        need(word.ndim()==1 && word.size()<=12288*K);
        n=int(pointer.size())-1;
        const int* ptr=pointer.data();
        const int* src=word.data();
        need(ptr[0]==0 && ptr[n]==word.size());
        for(int j=0;j<n;++j)
            need(ptr[j]>=0 && ptr[j]<=ptr[j+1] && ptr[j+1]<=word.size() && ptr[j+1]-ptr[j]<=K);
        group.reserve(n);
        off.push_back(0);
        std::unordered_map<std::vector<int>,int,Hash> seen;
        atoms=0;
        limit=1;
        for(int j=0;j<n;++j){
            std::vector<int> key;
            for(int t=ptr[j];t<ptr[j+1];++t){
                need(src[t]>=0 && src[t]<65536);
                key.push_back(src[t]);
                atoms=std::max(atoms,src[t]+1);
            }
            std::sort(key.begin(),key.end());
            need(std::adjacent_find(key.begin(),key.end())==key.end());
            auto z=seen.emplace(key,int(seen.size()));
            if(z.second){
                items.insert(items.end(),key.begin(),key.end());
                off.push_back(int(items.size()));
                limit=std::max(limit,int(key.size()));
            }
            group.push_back(z.first->second);
        }
        count=int(seen.size());
        den=lcm(limit);
        for(int k=1;k<=2*limit;++k) inverse[k]=den/k;
    }

    int length(int g) const{return off[g+1]-off[g];}
    bool ahead(int j,int r,const float* logit) const{
        return r<0 || logit[j]>logit[r] || (logit[j]==logit[r] && j<r);
    }
    template<class T> bool better(int j,int r,T score,T incumbent,const float* v) const{
        return score>incumbent || (score==incumbent && ahead(j,r,v));
    }

    bool certified(int level,int a,U p,U q,const std::array<U,L>& sizes) const{
        if(level==1) return p>4*q;
        if(level==2) return limit==1?p>q:p*(limit+1)>q*(4*limit-2);
        if(level==3) return a==limit?p*(a+1)>q*2*a:p*(a+2)>q*(4*a+2);
        // Multiply by D and the positive extension length before summing.
        // Rates are rational with denominators at most 60 after this scaling.
        Big loss=0;
        for(int r=1;r<=limit;++r) loss+=Big(sizes[r])*inverse[a+r];
        if(Big(p)*den<=2*a*loss) return false;
        for(int h=1;h<=limit-a;++h){
            Big cost=0;
            for(int r=1;r<=limit;++r)
                cost+=Big(sizes[r])*std::min(h,r)*inverse[a+h+r];
            if(Big(p)*den*h<=2*(2*a+h)*cost) return false;
        }
        return true;
    }

    // 0 exhaustive, 1..4 early exits, 5 audit all, 6 just merge equal bags.
    py::array_t<U> read(Input<float> v,Input<int64_t> w,int mode) const{
        need(mode>=0 && mode<=6 && v.ndim()==2 && v.shape(0)>0 && v.shape(1)==n);
        need(w.ndim()==2 && w.shape(0)==v.shape(0) && w.shape(1)==n);
        const auto batch=v.shape(0);
        py::array_t<U> out({batch,py::ssize_t(Columns)});
        std::vector<int> best(count);
        std::vector<U> mass(count);
        std::vector<U> hist;
        std::vector<Big> field;
        for(py::ssize_t t=0;t<batch;++t){
            U* result=out.mutable_data()+t*Columns;
            std::fill(result,result+Columns,U(0));
            const float* logit=v.data()+t*n;
            const int64_t* weight=w.data()+t*n;
            std::fill(mass.begin(),mass.end(),U(0));
            std::fill(best.begin(),best.end(),-1);
            int raw=-1;
            U total=0;
            for(int j=0;j<n;++j){
                need(weight[j]>=0 && weight[j]<=(1LL<<25));
                if(!std::isfinite(logit[j])){
                    need(std::isinf(logit[j]) && logit[j]<0 && !weight[j]);
                    continue;
                }
                int g=group[j];
                if(ahead(j,raw,logit)) raw=j;
                mass[g]+=U(weight[j]);
                total+=U(weight[j]);
                if(ahead(j,best[g],logit))best[g]=j;
            }
            need(raw>=0 && total>0 && total<=(1ULL<<25));
            std::array<U,L> sizes{};
            int peak=-1;
            U p=0;
            for(int g=0;g<count;++g){
                int b=length(g);
                sizes[b]+=mass[g];
                if(b && mass[g] && better(best[g],peak,mass[g],p,logit)){
                    peak=best[g];p=mass[g];
                }
            }
            result[0]=raw;
            result[1]=peak<0?raw:peak;
            result[2]=result[1];
            result[3]=p;
            result[4]=sizes[0];
            if(peak<0 || mode==6) continue;
            const int a=length(group[peak]);
            result[5]=a;
            sizes[a]-=p;
            for(int level=1;level<=4;++level){
                if(mode==level || mode==5)
                    result[5+level]=certified(level,a,p,total-sizes[0]-p,sizes);
            }
            if(mode>=1 && mode<=4 && result[5+mode]) continue;
            // Keep a length-by-occurrence array for positive reference mass.
            hist.assign(atoms*L,U(0));
            for(int g=0;g<count;++g) if(mass[g]){
                for(int l=off[g];l<off[g+1];++l)
                    hist[items[l]*L+length(g)]+=mass[g];
            }
            field.assign(atoms*L,Big(0));
            for(int i=0;i<atoms;++i){
                Big* dst=&field[i*L];
                for(int b=1;b<=limit;++b) if(hist[i*L+b]){
                    U z=2*hist[i*L+b];
                    for(int len=1;len<=limit;++len)
                        dst[len]+=inverse[b+len]*z;
                }
            }
            int pick=-1;
            Big top=0;
            int tied=0;
            for(int g=0;g<count;++g) if(best[g]>=0 && length(g)){
                Big val=0;
                for(int l=off[g];l<off[g+1];++l)
                    val+=field[items[l]*L+length(g)];
                if(val==top)++tied;
                if(better(best[g],pick,val,top,logit)){
                    if(val>top)tied=1;
                    top=val;pick=best[g];
                }
            }
            need(pick>=0 && top>0 && top<=Big(total)*den);
            result[2]=pick;
            result[10]=U(top>>64);
            result[11]=U(top);
            result[12]=tied;
            if(mode==5){
                for(int l=6;l<=9;++l) if(result[l]) need(peak==pick && tied==1);
            }
        }
        return out;
    }
};
}
PYBIND11_MODULE(_plum,m){
    py::class_<Table>(m,"Table")
        .def(py::init<I,I>())
        .def_readonly("limit",&Table::limit)
        .def_readonly("groups",&Table::count)
        .def_readonly("atoms",&Table::atoms)
        .def("read",&Table::read);
}
