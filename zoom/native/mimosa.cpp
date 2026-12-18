// Joint span normalization, response and interval-moment adjoint on one book.
// All word coordinates refer to the unpadded concatenated passages, never to a model window.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
template<class T> using In=py::array_t<T,py::array::c_style | py::array::forcecast>;
using Row=std::array<double,3>;
struct Span {double score;int i,a,b;};
enum Mode {ends, conditioned, average, halves, additive, scaled, transport};

void need(bool x) {
    if (!x) throw std::invalid_argument("Invalid interval evidence or addresses");
}
bool prefer(const Span& a,const Span& b) {
    if (a.score!=b.score) return a.score>b.score;
    if (a.a!=b.a) return a.a<b.a;
    return a.b<b.b;
}
void keep(std::vector<Span>& heap,int limit,Span t) {
    if ((int)heap.size()==limit) {
        if (!prefer(t,heap.front())) return;
        std::pop_heap(heap.begin(),heap.end(),prefer);
        heap.back()=t;
    } else heap.push_back(t);
    std::push_heap(heap.begin(),heap.end(),prefer);
}

struct Run {
    int width,group,m,limit;
    const int *ptr;
    const double *x,*bias,*length;
    double *gx,*gb,*gl,*summary,*document,*top;
    std::vector<std::vector<std::pair<int,int>>> truth;
    std::vector<double> factor,weight;
    std::vector<Row> moment,delta;
    std::vector<Span> heap;

    void prepare(int mode) {
        factor.resize(width+1);
        for (int l=1;l<=width;l++) {
            double c=0;
            if (mode==conditioned) c=std::tanh(std::log(l/24.0));
            if (mode==average || mode==halves) c=1./l;
            if (mode==additive) c=1./24;
            if (mode==scaled || mode==transport) c=1./std::sqrt(l*24.);
            factor[l]=c;
        }
    }

    template<int K> void build(int i,double& maximum) {
        int base=ptr[i],n=ptr[i+1]-base;
        const double* z=x+4*base;
        if constexpr(K>=average) {
            moment.resize(n+1);
            moment[0]={};
            for (int t=0;t<n;t++) {
                Row v=moment[t];
                v[0]+=z[4*t+2];
                v[1]+=z[4*t+3];
                v[2]+=(2*t+1)*z[4*t+3];
                moment[t+1]=v;
            }
        }
        for (int a=0;a<n;a++) {
            const double left=z[4*a]+bias[i];
            int count=std::min(n-a,width);
            for (int l=1;l<=count;l++) {
                int b=a+l;
                double s=left+z[4*(b-1)+1]+length[l-1];
                if constexpr(K==conditioned) s+=factor[l]*(z[4*a+2]+z[4*(b-1)+3]);
                if constexpr(K>=average) {
                    double u=moment[b][0]-moment[a][0];
                    if constexpr(K==halves)
                        u+=moment[b][1]-moment[b-l/2][1]-moment[a+l/2][1]+moment[a][1];
                    if constexpr(K==transport)
                        u+=(moment[b][2]-moment[a][2]-(a+b)*(moment[b][1]-moment[a][1]))/l;
                    s+=u*factor[l];
                }
                weight.push_back(s);
                maximum=std::max(maximum,s);
                if (limit) keep(heap,limit,{s,i,base+a,base+b});
            }
        }
    }

    template<int K> void derivative(int a,int b,double g,double* y) {
        int l=b-a;
        gl[l-1]+=g;
        y[4*a]+=g;
        y[4*(b-1)+1]+=g;
        double f=g*factor[l];
        if constexpr(K==conditioned) {
            y[4*a+2]+=f;
            y[4*(b-1)+3]+=f;
        }
        if constexpr(K>=average) {
            delta[a][0]+=f;
            delta[b][0]-=f;
            if constexpr(K==halves) {
                delta[a][1]-=f;
                delta[a+l/2][1]+=f;
                delta[b-l/2][1]+=f;
                delta[b][1]-=f;
            }
            if constexpr(K==transport) {
                double d=f/l;
                delta[a][1]-=(a+b)*d;
                delta[b][1]+=(a+b)*d;
                delta[a][2]+=d;
                delta[b][2]-=d;
            }
        }
    }

    template<int K> void run(bool learn) {
        for (int q=0;q<m/group;q++) {
            int start=q*group,stop=start+group;
            heap.clear();
            weight.clear();
            double maximum=0;
            int targets=0;
            double target_sum=0;
            for (int i=start;i<stop;i++) {
                size_t base=weight.size();
                build<K>(i,maximum);
                int n=ptr[i+1]-ptr[i];
                for (auto v:truth[i]) {
                    int a=v.first,b=v.second;
                    int k=std::min(a,std::max(0,n-width+1));
                    // First k starts have a full row, then the row lengths decrease by one.
                    size_t before=size_t(k)*width+size_t(a-k)*(2*(n-k)-(a-k)+1)/2;
                    size_t addr=base+before+b-a-1;
                    need(addr<weight.size());
                    target_sum+=weight[addr];
                    targets++;
                }
            }
            const double null=std::exp(-maximum);
            double total=null;
            for (double& s:weight) {
                s=std::exp(s-maximum);
                total+=s;
            }
            need(std::isfinite(total) && total>0);
            const double normal=maximum+std::log(total);
            const double inv=1./total;
            double loss=targets?normal-target_sum/targets:normal;
            size_t j=0;
            for (int i=start;i<stop;i++) {
                int n=ptr[i+1]-ptr[i];
                auto y=gx+4*ptr[i];
                if (learn && K>=average) delta.assign(n+1,Row{});
                double mass=0;
                for (int a=0;a<n;a++) {
                    int count=std::min(n-a,width);
                    for (int l=1;l<=count;l++,j++) {
                        double g=weight[j]*inv;
                        mass+=g;
                        if (learn) derivative<K>(a,a+l,g,y);
                    }
                }
                document[i]=mass;
                if (learn) {
                    gb[i]=mass;
                    for (auto v:truth[i]) {
                        int a=v.first,b=v.second;
                        derivative<K>(a,b,-1./targets,y);
                        gb[i]-=1./targets;
                    }
                    if constexpr(K>=average) {
                        Row r{};
                        for (int t=0;t<n;t++) {
                            for (int k=0;k<3;k++) r[k]+=delta[t][k];
                            y[4*t+2]+=r[0];
                            y[4*t+3]+=r[1]+(2*t+1)*r[2];
                        }
                    }
                }
            }
            need(j==weight.size() && std::isfinite(loss));
            auto u=summary+6*q;
            u[0]=double(j);u[1]=normal;u[2]=null*inv;u[3]=learn?loss:0;u[4]=targets;u[5]=0;
            if (limit) {
                std::sort(heap.begin(),heap.end(),prefer);
                for (int h=0;h<int(heap.size());h++) {
                    auto t=heap[h];
                    auto v=top+5*(size_t(q)*limit+h);
                    v[0]=t.i;v[1]=t.a;v[2]=t.b;v[3]=t.score;
                    v[4]=std::exp(t.score-maximum)*inv;
                    u[5]+=v[4];
                }
            }
        }
    }
};

py::tuple evaluate(In<double> x,In<int> ptr,In<double> bias,In<double> lengths,
                   In<int> marks,int group,int mode,int limit,bool learn) {
    need(x.ndim()==2 && x.shape(1)==4 && x.shape(0)>0 && x.shape(0)<100000000);
    int n=int(x.shape(0));
    need(ptr.ndim()==1 && ptr.size()>1 && ptr.size()<10000000 && group>0);
    int m=int(ptr.size()-1);
    need(m%group==0 && bias.ndim()==1 && bias.size()==m && mode>=0 && mode<=transport);
    need(lengths.ndim()==1 && lengths.size()>=1 && lengths.size()<=224);
    need(limit>=0 && limit<=65536 && size_t(limit)*(m/group)<=10000000);
    need(marks.ndim()==2 && marks.shape(1)==3 && (learn || !marks.shape(0)));
    const int* p=ptr.data();
    need(p[0]==0 && p[m]==n);
    for (int j=0;j<m;j++) need(p[j]>=0 && p[j]<p[j+1] && p[j+1]<=n);
    for (auto a:{x,bias,lengths})
        for (py::ssize_t i=0;i<a.size();i++) need(std::isfinite(a.data()[i]));
    Run v;
    v.m=m;v.group=group;v.width=int(lengths.size());v.limit=limit;
    v.ptr=p;v.x=x.data();v.bias=bias.data();v.length=lengths.data();
    v.truth.resize(m);
    for (py::ssize_t j=0;j<marks.shape(0);j++) {
        const int* key=marks.data()+3*j;
        int i=key[0];
        need(0<=i && i<m && p[i]<=key[1] && key[1]<key[2] && key[2]<=p[i+1]);
        need(key[2]-key[1]<=v.width);
        v.truth[i].push_back({key[1]-p[i],key[2]-p[i]});
    }
    py::array_t<double> dx({n,4}), db(m), dl(v.width), summary({m/group,6}),mass(m),top({m/group,limit,5});
    v.gx=dx.mutable_data();v.gb=db.mutable_data();v.gl=dl.mutable_data();
    v.summary=summary.mutable_data();v.document=mass.mutable_data();v.top=top.mutable_data();
    std::fill_n(v.gx,dx.size(),0.);
    std::fill_n(v.gb,m,0.);
    std::fill_n(v.gl,v.width,0.);
    std::fill_n(v.top,top.size(),-1.);
    {
        py::gil_scoped_release release;
        v.prepare(mode);
        switch (mode) {
            case ends:v.run<ends>(learn);break;
            case conditioned:v.run<conditioned>(learn);break;
            case average:v.run<average>(learn);break;
            case halves:v.run<halves>(learn);break;
            case additive:v.run<additive>(learn);break;
            case scaled:v.run<scaled>(learn);break;
            case transport:v.run<transport>(learn);break;
        }
    }
    return py::make_tuple(summary,mass,top,dx,db,dl);
}
} // namespace

PYBIND11_MODULE(_mimosa,m) { m.def("evaluate",&evaluate); }
