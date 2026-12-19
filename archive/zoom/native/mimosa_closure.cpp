// Extend the sealed interval evaluator without modifying its normalization or derivative.
#include "mimosa.cpp"

namespace {
struct Bin { int a,b; double p; };
struct Transfer {
    int width;
    const int *left,*right;
    std::vector<int> address,batch;
    std::vector<double> mass;
    double legal=0,large=0;

    void prepare(int n,int width0,const int* a,const int* b) {
        width=width0;left=a;right=b;
        address.assign(a,a+n);
        std::sort(address.begin(),address.end());
        address.resize(std::unique(address.begin(),address.end())-address.begin());
        batch.resize(n);
        for(int i=0;i<n;i++) {
            need(left[i]>=0 && right[i]>left[i]);
            batch[i]=int(std::lower_bound(address.begin(),address.end(),a[i])-address.begin())*width;
        }
        mass.assign(address.size()*width,0.);
    }
    void add(int i,int j,double probability) {
        int d=right[j]-left[i];
        need(d>=1);
        if(d>width) large+=probability;
        else {
            legal+=probability;
            mass[batch[i]+d-1]+=probability;
        }
    }
    py::tuple finish(int limit) const {
        std::vector<Bin> records;
        for(int j=0;j<int(address.size());j++) {
            for(int d=1;d<=width;d++) {
                double p=mass[j*width+d-1];
                if(p>0) records.push_back({address[j],address[j]+d,p});
            }
        }
        size_t distinct=records.size();
        if(limit>0 && int(distinct)>limit) {
            auto prefer=[](const Bin& a,const Bin& b){
                if(a.p!=b.p) return a.p>b.p;
                if(a.a!=b.a) return a.a<b.a;
                return a.b<b.b;
            };
            std::nth_element(records.begin(),records.begin()+limit,records.end(),prefer);
            records.resize(limit);
            std::sort(records.begin(),records.end(),[](const Bin& a,const Bin& b){
                return a.a!=b.a?a.a<b.a:a.b<b.b;
            });
        }
        py::array_t<double> entries({int(records.size()),3});
        double* out=entries.mutable_data();
        for(auto v:records){ *out++=v.a;*out++=v.b;*out++=v.p; }
        return py::make_tuple(entries,distinct,legal,large);
    }
};

py::tuple integrate(In<double> x, In<int> ptr, In<double> bias, In<double> length,
                    In<int> low,In<int> high, int mode,double logz,int limit) {
    need(x.ndim()==2 && x.shape(1)==4 && x.shape(0)>0 && x.shape(0)<=100000);
    int n=int(x.shape(0));
    need(ptr.ndim()==1 && ptr.size()>1 && ptr.size()<=100001);
    int m=int(ptr.size()-1);
    need(bias.ndim()==1 && bias.size()==m && mode>=0 && mode<=transport);
    need(length.ndim()==1 && length.size()>0 && length.size()<=224);
    need(low.ndim()==2 && low.shape(0)==2 && low.shape(1)==n);
    need(high.ndim()==2 && high.shape(0)==2 && high.shape(1)==n);
    need(std::isfinite(logz) && logz>=0 && limit>=0);
    Run v;
    v.m=m;v.group=m;v.width=int(length.size());v.limit=0;
    v.x=x.data();v.ptr=ptr.data();v.bias=bias.data();v.length=length.data();
    need(v.ptr[0]==0 && v.ptr[m]==n);
    for(int i=0;i<m;i++) need(v.ptr[i]>=0 && v.ptr[i]<v.ptr[i+1] && v.ptr[i+1]<=n);
    for(auto a:{x,bias,length})
        for(py::ssize_t t=0;t<a.size();t++) need(std::isfinite(a.data()[t]));
    Transfer sentence,cue;
    double total=std::exp(-logz);
    {
        py::gil_scoped_release release;
        v.prepare(mode);
        sentence.prepare(n,v.width,low.data(),high.data());
        cue.prepare(n,v.width,low.data()+n,high.data()+n);
        for(int i=0;i<m;i++) {
            v.weight.clear();
            double largest=0;
            switch(mode){
                case ends:v.build<ends>(i,largest);break;
                case conditioned:v.build<conditioned>(i,largest);break;
                case average:v.build<average>(i,largest);break;
                case halves:v.build<halves>(i,largest);break;
                case additive:v.build<additive>(i,largest);break;
                case scaled:v.build<scaled>(i,largest);break;
                case transport:v.build<transport>(i,largest);break;
            }
            need(largest<=logz+1e-10);
            size_t k=0;
            for(int a=v.ptr[i];a<v.ptr[i+1];a++){
                int stop=std::min(v.ptr[i+1],a+v.width);
                for(int last=a;last<stop;last++) {
                    double p=std::exp(v.weight[k++]-logz);
                    sentence.add(a,last,p);
                    cue.add(a,last,p);
                    total+=p;
                }
            }
            need(k==v.weight.size());
        }
        need(std::isfinite(total) && std::abs(total-1)<2e-8);
    }
    return py::make_tuple(sentence.finish(0),cue.finish(limit));
}
} // namespace

PYBIND11_MODULE(_mimosa_closure,m) { m.def("integrate",&integrate); }
