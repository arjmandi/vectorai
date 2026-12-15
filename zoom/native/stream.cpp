// Compare equivalent scan orders and adaptive partitions on exactly the
// finite inputs of the earlier experiment, reusing its scoring and guards.
#include "water.cpp"

namespace {
struct Service : Index {
    using Index::Index;

    template<int D>
    void part(Kernel r,int i,double* scores, double* block) const {
        // Transpose only the active rows. Preserve the order of every dot product.
        for(int v=0;v<types;++v)
            for(int j=0;j<D;++j)
                block[v*D+j]=r.K[(i+j)*types+v];
        for(int g=0;g<groups;++g) {
            double sum[D]={};
            for(int u=ptr[g];u<ptr[g+1];++u) {
                auto p=words[u];
                const double* z=block+D*int(p.id);
                for(int j=0;j<D;++j) sum[j]+=z[j]*p.n;
            }
            double s=scores[g];
            for(int j=0;j<D;++j) s+=r.w[i+j]*logarithm(sum[j]/length[g]);
            scores[g]=s;
        }
    }

    template<int D>
    Result scan(Kernel r,int k,bool audit) const {
        Result out;
        out.winners.reserve(k);
        std::vector<double> scores(groups);
        int i=0;
        if constexpr (D>1) {
            std::vector<double> block(D*types);
            for(;i+D<=r.rows;i+=D)
                part<D>(r,i,scores.data(),block.data());
        }
        // Direct row-major alternative, also used for a partial last block.
        for(;i<r.rows;++i) {
            const double* z=r.K+i*types;
            double w=r.w[i];
            for(int g=0;g<groups;++g)
                scores[g]+=w*logarithm(dot(z,g));
        }
        for(int g=0;g<groups;++g) {
            out.add({r.a[g]+r.b[g]*scores[g],g},k);
            if(audit) out.visits.push_back(g);
        }
        out.pairs=L(words.size())*r.rows;
        out.opened=groups;
        out.finish();
        return out;
    }

    template<int D>
    Result split(Kernel r,int k,bool weighted,int first,bool audit) const {
        Result out;
        out.winners.reserve(k);
        if(audit) out.bounds.resize(groups);
        std::vector<Hit> pending(groups);
        std::vector<double> bag(D*types);
        int used=std::min(D,r.rows);
        double shares[D]={};
        int slot[max_rows]={};
        // Isolate up to D-1 of the largest masses. The other group
        // contains every remaining direction.
        if (weighted && D>1) {
            for(int g=1;g<used;++g) {
                int best=-1;
                for(int j=0;j<r.rows;++j)
                    if(slot[j]==0 && (best<0 || r.w[j]>r.w[best])) best=j;
                slot[best]=g;
            }
        } else {
            for(int i=0;i<r.rows;++i) slot[i]=i%D;
        }
        for(int i=0;i<r.rows;++i) {
            int g=slot[i];
            double w=r.w[i];
            const double* x=r.K+i*types;
            double *z=bag.data()+g;
            shares[g]+=w;
            for(int v=0;v<types;++v) z[v*D]+=w*x[v];
        }
        for(int g=0;g<groups;++g) {
            double total[D]={};
            for(int a=ptr[g];a<ptr[g+1];++a) {
                auto p=words[a];
                const double* z=bag.data()+D*p.id;
                for(int d=0;d<D;++d) total[d]+=z[d]*p.n;
            }
            double s=0.;
            for(int d=0;d<used;++d) {
                double mean=(total[d]/length[g])*(1.+tau)/shares[d];
                s+=shares[d]*logarithm(mean);
            }
            double bound=(r.a[g]+r.b[g]*s)+padding;
            pending[g]={bound,g};
            if(audit) out.bounds[g]=bound;
        }
        auto open=[&](Hit h) {
            int g=h.g;
            out.pairs+=L(ptr[g+1]-ptr[g])*r.rows;
            ++out.opened;
            out.add({exact(r,g),g},k);
            if(audit) out.visits.push_back(g);
        };
        if(first<=0) {
            std::make_heap(pending.begin(),pending.end(),Worse{});
            while(!pending.empty()) {
                auto h=pending.front();
                if(int(out.winners.size())==k && h.score<out.winners[0].score-2*tau) {
                    out.unseen=h.score;
                    break;
                }
                std::pop_heap(pending.begin(),pending.end(),Worse{});
                pending.pop_back();
                open(h);
            }
        } else {
            // One quickselect builds a strong initial threshold. The linear
            // pass may visit additional passages while improving that threshold.
            int n=std::min(groups,first*k);
            if(n<groups) std::nth_element(pending.begin(),pending.begin()+n,pending.end(),Better{});
            for(int j=0;j<n;++j) open(pending[j]);
            for(int j=n;j<groups;++j) {
                auto h=pending[j];
                if(h.score<out.winners[0].score-2*tau)
                    out.unseen=std::max(out.unseen,h.score);
                else open(h);
            }
        }
        out.finish();
        return out;
    }

    py::dict answer(const A<double>& K,const A<double>& w,const A<double>& a,const A<double>& b,
                    int k,int mode,bool audit) const {
        Kernel r=verify(K,w,a,b);
        if(k<1 || k>groups) throw std::invalid_argument("Check k");
        switch(mode) {
            case -16: return scan<16>(r,k,audit).output();
            case -8: return scan<8>(r,k,audit).output();
            case -4: return scan<4>(r,k,audit).output();
            case -2: return scan<1>(r,k,audit).output();
            case -1: case 0: case 1: case 4:
                return run(r,k,mode,audit).output();
            case 10: return split<1>(r,k,false,1,audit).output();
            case 11: return split<1>(r,k,false,4,audit).output();
            case 20: return split<2>(r,k,false,0,audit).output();
            case 21: return split<2>(r,k,false,1,audit).output();
            case 22: return split<2>(r,k,true,0,audit).output();
            case 23: return split<2>(r,k,true,1,audit).output();
            case 40: return split<4>(r,k,false,0,audit).output();
            case 41: return split<4>(r,k,false,1,audit).output();
            case 42: return split<4>(r,k,true,0,audit).output();
            case 43: return split<4>(r,k,true,1,audit).output();
            default: throw std::invalid_argument("Unknown search");
        }
    }
};

} // namespace

PYBIND11_MODULE(_stream,m) {
    py::class_<Service>(m,"Service")
        .def(py::init<const A<I>&,const A<I>&,const A<I>&,int>())
        .def("answer",&Service::answer)
        .def("bytes",[](const Service& s){return s.bytes();});
}
