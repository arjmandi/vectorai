// Move enclosures into a positive dictionary. The independent dense baseline
// uses the very same BLAS call, packed sites and common-prefix implementation.
#include "alignment_screen.cpp"

struct Family {
    int b,levels,k,n,c;
    const double *coef,*corr,*ratio,*laws;
    double padding;
    long long grids=0,formed=0,cost=0,world=0,edges=0,work=0,shared=0;
    vector<int> steps;
    vector<double> fixed,small,large,discard;
    Lattice &paths;
    const int *ids,*pos;
    bool reuse;
    vector<int> sorted;
    py::object matmul;
    Family(int banks,int levels_,int units,int cnt,
           const double *weights,const double *offset,const double *fact,
           const double *pred,const double *err,const int *items,const int *ptr,
           Lattice &p,double eps,bool share):
        b(banks),levels(levels_),k(1<<(levels-1)),n(units),c(cnt),
        coef(weights),corr(err),ratio(fact),laws(pred),padding(eps),
        fixed(offset,offset+p.n),small(p.n),large(p.n),discard(p.n),paths(p),ids(items),pos(ptr),
        reuse(share),sorted(paths.n),matmul(py::module_::import("numpy").attr("matmul")) {
        for(int i=0;i<paths.n;++i)sorted[i]=i;
        if(reuse) for(int j=0;j<3;++j) {
            auto compare=[&](int x,int y){
                return std::lexicographical_compare(ids+pos[x],ids+pos[x+1],ids+pos[y],ids+pos[y+1]);
            };
            std::sort(sorted.begin()+paths.base[j],sorted.begin()+paths.base[j]+paths.size[j],compare);
        }
    }

    // 'shape' dimensions are 3 x c x (d*d or 2*d*d).
    void evaluate(const M<double> &shape,int r,int previous,bool scalar,bool prune) {
        int d=r+1,unit=d*d,count=(!prune||scalar)?unit:2*unit;
        if(shape.ndim()!=3||shape.shape(0)!=3||shape.shape(1)!=c||shape.shape(2)!=count)
            throw std::invalid_argument("Check template layout");
        paths.lower=fixed;
        paths.upper=fixed;
        for(int j=0;j<3;++j) {
            vector<int> active;
            for(int i=paths.base[j];i<paths.base[j]+paths.size[j];++i)
                if(paths.live[sorted[i]]) active.push_back(sorted[i]);
            steps.push_back(int(active.size()));
            if(active.size()==1)continue;
            // Keep the original pointer arrays. Unrequested positions do not need a map.
            vector<int> map(n,-1),back,compact(pos[paths.n],0),multi;
            int peak=1;
            for(auto i:active) {
                int m=pos[i+1]-pos[i];
                peak=std::max(peak,m);
                if(m<=1)continue;
                multi.push_back(i);
                for(int p=pos[i];p<pos[i+1];++p) {
                    int name=ids[p];
                    if(map[name]<0) {
                        map[name]=int(back.size());
                        back.push_back(name);
                    }
                    compact[p]=map[name];
                }
            }
            int sites=int(back.size());
            // A singleton response is the full endpoint on every grid.
            if(previous==0) for(int a=0;a<b;++a) {
                auto w=coef+(3*a+j)*levels;
                double amount=0.;
                for(int z=0;z<levels;++z)amount+=w[z];
                if(amount==0)continue;
                for(int t:active)if(pos[t+1]-pos[t]==1) {
                    const double *mix=laws+((j*b+a)*n+ids[pos[t]])*c;
                    double y=0.;
                    for(int h=0;h<c;++h)y+=mix[h]*shape.data()[(j*c+h)*count+r];
                    double update=amount*ratio[t]*y;
                    fixed[t]+=update;paths.lower[t]+=update;paths.upper[t]+=update;
                }
            }
            if(!sites)continue;
            // Put all requested views from one level in one matrix product.
            M<double> mixture({b*sites,c});
            for(int a=0;a<b;++a)for(int z=0;z<sites;++z)
                std::copy_n(laws+((j*b+a)*n+back[z])*c,c,mixture.mutable_data()+(a*sites+z)*c);
            M<double> dictionary({c,count},{py::ssize_t(count*8),py::ssize_t(8)},
                shape.data()+j*c*count,shape);
            M<double> field=matmul(mixture,dictionary).cast<M<double>>();
            if(field.ndim()!=2||field.shape(0)!=b*sites||field.shape(1)!=count)
                throw std::runtime_error("BLAS shape");
            formed+=1LL*b*sites*count;
            cost+=1LL*b*sites;
            if(r==k)world+=1LL*b*sites;
            Read op(compact.data(),pos,peak,r,sites);
            vector<double> gathered(3*sites);
            vector<double> packed;
            if(count>unit) {
                // Template columns for lower and upper surfaces are interleaved per source.
                packed.resize(2*sites*unit);
            }
            for(int a=0;a<b;++a) {
                auto data=field.data()+a*sites*count;
                auto w=coef+(3*a+j)*levels;
                if(count>unit) {
                    for(int z=0;z<sites;z++)for(int h=0;h<2;h++)
                        std::copy_n(data+z*count+h*unit,unit,packed.data()+(h*sites+z)*unit);
                    data=packed.data();
                }
                for(int z=0;z<levels && (1<<z)<=r;++z) {
                    int q=1<<z;
                    if(q<=previous)continue;
                    bool bound=prune&&q==r;
                    if(!bound&&w[z]==0)continue;
                    op.compute(multi,data,q,0,reuse,small,discard);
                    for(auto t:multi) {
                        double update=w[z]*ratio[t]*small[t];
                        fixed[t]+=update;
                        paths.lower[t]+=update;
                        paths.upper[t]+=update;
                    }
                    if(!bound)continue;
                    double sum=0.,low=0.,high=0.;
                    for(int v=levels-1;v>z;--v) {
                        sum+=w[v];
                        high=std::max(high,sum);
                        low=std::min(low,sum);
                    }
                    if(!low&&!high)continue;
                    if(scalar) {
                        for(int i=0;i<sites;++i)for(int u=0;u<3;++u) {
                            double err=0.;
                            for(int l=0;l<c;++l)
                                err+=mixture.data()[(a*sites+i)*c+l]*corr[(j*3+u)*c+l];
                            gathered[i*3+u]=err;
                        }
                    } else op.compute(multi,data+unit*sites,r,0,reuse,large,discard);
                    for(auto t:multi) {
                        double gap=0.;
                        if(scalar) {
                            for(int p=pos[t];p<pos[t+1];++p) {
                                int type=(p==pos[t]?1:(p+1==pos[t+1]?2:0));
                                gap+=gathered[compact[p]*3+type];
                            }
                        } else gap=std::max(0.,large[t]-small[t]);
                        paths.lower[t]+=ratio[t]*(sum*small[t]+low*gap);
                        paths.upper[t]+=ratio[t]*(sum*small[t]+high*gap);
                    }
                }
            }
            edges+=op.cost.edges;if(r==k)work+=op.cost.work;shared+=op.cost.cache;
        }
        if(prune)paths.eliminate(padding);
        ++grids;
    }
};

static py::dict run(M<double> law,M<double> dense,M<double> same,M<double> error,
                    M<double> weights,M<int> names,M<int> ptr,M<double> offsets,
                    M<double> factor,M<bool> left,M<bool> right,int r,bool scalar,
                    bool reuse,double padding) {
    if(law.ndim()!=4||law.shape(0)!=3||law.shape(1)<1||law.shape(1)>50||
       law.shape(2)<1||law.shape(2)>4096||law.shape(3)<1||law.shape(3)>1024||
       weights.ndim()!=3||weights.shape(0)!=law.shape(1)||weights.shape(1)!=3||
       weights.shape(2)<1||weights.shape(2)>11||offsets.ndim()!=1||factor.ndim()!=1||
       names.ndim()!=1||ptr.ndim()!=1||left.ndim()!=2||right.ndim()!=2||
       left.shape(1)!=right.shape(0)||left.size()>10000000||right.size()>10000000||
       left.shape(0)<1||left.shape(1)<1||right.shape(1)<1||
       names.size()>100000000||padding<0||!std::isfinite(padding))
        throw std::invalid_argument("Invalid dictionary bundle");
    int n=int(law.shape(2)),c=int(law.shape(3)),b=int(law.shape(1));
    int levels=int(weights.shape(2)),k=1<<(levels-1);
    if((r&(r-1))||r<1||r>k||(r<k&&scalar&&error.size()!=9*c)||
       1LL*(k+1)*(k+1)*n*b>100000000)
        throw std::invalid_argument("Invalid grid size");
    Lattice graph(left,right);
    int total=graph.n;
    if(ptr.size()!=total+1||offsets.size()!=total||factor.size()!=total||
       ptr.data()[0]!=0||ptr.data()[total]!=names.size())
        throw std::invalid_argument("Check offsets");
    const int *s=ptr.data();
    for(int j=0;j<total;++j)
        if(s[j+1]<s[j]||s[j+1]>names.size()||s[j+1]-s[j]>n||!std::isfinite(offsets.data()[j])||
           factor.data()[j]<0||!std::isfinite(factor.data()[j]))
            throw std::invalid_argument("Check vertices");
    for(int j=0;j<names.size();++j)
        if(names.data()[j]<0||names.data()[j]>=n)throw std::invalid_argument("Missing source");
    for(int j=0;j<law.size();++j)
        if(!std::isfinite(law.data()[j])||law.data()[j]<0)
            throw std::invalid_argument("A law must be a nonnegative mixture");
    for(int j=0;j<weights.size();++j)
        if(!std::isfinite(weights.data()[j]))throw std::invalid_argument("Invalid weights");
    Family session(b,levels,n,c,weights.data(),offsets.data(),factor.data(),
                   law.data(),error.data(),names.data(),ptr.data(),graph,padding,reuse);
    if(r<k)session.evaluate(same,r,0,scalar,true);
    session.evaluate(dense,k,r<k?r:0,false,false);
    Path result=graph.best(session.fixed,false);
    for(int j=0;j<3;++j)result[j]-=graph.base[j];
    py::dict out;
    out["path"]=result;
    out["visits"]=session.steps;
    out["stages"]=session.grids;
    out["sites"]=session.cost;
    out["final"]=session.world;
    out["formed"]=session.formed;
    out["edges"]=session.edges;
    out["full"]=session.work;
    out["shared"]=session.shared;
    return out;
}

PYBIND11_MODULE(_alignment_basis,m) {
    m.def("run",&run);
}
