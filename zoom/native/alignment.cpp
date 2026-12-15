// Bit-parallel semi-local LCS labels and certified max-plus chain scores.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace py=pybind11;
using Word=std::uint64_t;
using std::vector;
template<class T>
using Matrix=py::array_t<T,py::array::c_style | py::array::forcecast>;

static Matrix<int> labels(Matrix<int> passage,Matrix<int> ptr,Matrix<int> target, int grid) {
    if(passage.ndim()!=1 || ptr.ndim()!=1 || target.ndim()!=1 ||
       ptr.size()<2 || grid<1 || grid>2048 || target.size()>10000000 ||
       passage.size()>10000000 || ptr.data()[0]!=0 ||
       ptr.data()[ptr.size()-1]!=passage.size())
        throw std::invalid_argument("Check token arrays and grid");
    int n=int(ptr.size()-1),m=int(target.size());
    if(1LL*n*grid*grid>150000000) throw std::invalid_argument("Field too large");
    Matrix<int> result({n,grid,grid});
    std::fill(result.mutable_data(),result.mutable_data()+result.size(),0);
    vector<int> stop(grid+1);
    for(int i=0;i<=grid;++i) stop[i]=int((1LL*i*m)/grid);
    for(int r=0;r<n;++r) {
        const int start=ptr.data()[r],end=ptr.data()[r+1];
        if(start>end || end>passage.size() || end-start>65536)
            throw std::invalid_argument("Broken passage range");
        int count=(end-start+63)/64;
        if(!count || !m) continue;
        std::unordered_map<int,vector<Word>> bit;
        for(int p=start;p<end;++p) {
            auto &v=bit[passage.data()[p]];
            if(v.empty())v.resize(count,0);
            v[(p-start)>>6]|=Word(1)<<((p-start)&63);
        }
        vector<const Word*> scan(m,nullptr);
        for(int t=0;t<m;++t) {
            auto it=bit.find(target.data()[t]);
            if(it!=bit.end())scan[t]=it->second.data();
        }
        auto *h=result.mutable_data()+r*grid*grid;
        vector<int> previous(grid,0);
        vector<Word> state(count);
        for(int a=0;a<grid;++a) {
            std::fill(state.begin(),state.end(),0);
            int before=0;
            for(int j=a;j<grid;++j) {
                for(int t=stop[j];t<stop[j+1];++t) {
                    const Word *v=scan[t];
                    if(!v) continue;
                    Word shift=1,borrow=0;
                    for(int i=0;i<count;++i) {
                        Word old=state[i],x=old|v[i],y=(old<<1)|shift;
                        shift=old>>63;
                        Word sub=x-y-borrow;
                        borrow=(x<y || (borrow && x==y))?1:0;
                        state[i]=x&~sub;
                    }
                }
                int current=0;
                for(auto s:state)current+=__builtin_popcountll(s);
                int delta=current-before;
                if(delta<previous[j] || delta>stop[j+1]-stop[j])
                    throw std::logic_error("Invalid LCS difference");
                h[a*grid+j]=delta-previous[j];
                previous[j]=delta;
                before=current;
            }
        }
    }
    return result;
}

// Each sentence has U[a,b] for 0<=a<=b<=K. Coarse splits are multiples
// of step. For an upper bound, let adjacent sentences share a split bin.
// If a split is exactly at an endpoint, the same relaxation is harmless.
static Matrix<double> scores(Matrix<double> table, Matrix<int> indices,
                             Matrix<int> ptr, int step, bool relaxed) {
    if(table.ndim()!=3 || table.shape(0)<1 || table.shape(1)!=table.shape(2) ||
       table.shape(1)<2 || table.shape(1)>4097 || step<1 || (table.shape(1)-1)%step ||
       indices.ndim()!=1 || ptr.ndim()!=1 || ptr.size()<2 || ptr.data()[0]!=0 ||
       ptr.data()[ptr.size()-1]!=indices.size() || indices.size()>100000000)
        throw std::invalid_argument("Broken table or paths");
    const int n=int(ptr.size()-1),dim=int(table.shape(1)),k=dim-1,g=k/step;
    Matrix<double> result(n);
    vector<double> value(g+1),next(g+1);
    for(int p=0;p<n;++p) {
        const int a=ptr.data()[p],b=ptr.data()[p+1];
        if(a>b || b>indices.size()) throw std::invalid_argument("Invalid path offsets");
        if(a==b) {result.mutable_data()[p]=0.;continue;}
        for(int i=a;i<b;++i) {
            int id=indices.data()[i];
            if(id<0 || id>=table.shape(0)) throw std::invalid_argument("Invalid address");
            const double *u=table.data()+std::size_t(id)*dim*dim;
            for(int z=(i==b-1?g:0);z<=g;++z) {
                int stop=std::min(g,z+int(relaxed))*step;
                double best=-std::numeric_limits<double>::infinity();
                if(i==a) best=u[stop];
                else for(int r=0;r<=z;++r)
                    best=std::max(best,value[r]+u[r*step*dim+stop]);
                next[z]=best;
            }
            next.swap(value);
        }
        result.mutable_data()[p]=value[g];
    }
    return result;
}

PYBIND11_MODULE(_alignment, m) {
    m.def("labels",&labels);
    m.def("scores",&scores);
}
