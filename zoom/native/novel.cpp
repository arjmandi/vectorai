// Fast input and end-to-end implementation for the nonnegative two-directional field.
// Keep the score implementation identical across dense and sparse input routes.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <tuple>
#include <utility>
#include "waves.cpp"
#include "spacing.hpp"

namespace py=pybind11;
namespace {
using std::string;
using View=std::string_view;
using Set=std::unordered_set<string>;
using Pair=std::pair<string,string>;
int runes(View v) {
    int len=0;
    for(unsigned char c:v)len+=(c&192)!=128;
    return len;
}
bool ends(View v,View q) {
    return v.size()>=q.size() && v.substr(v.size()-q.size())==q;
}
string reduced(View w,int len) {
    if(len>4&&ends(w,"ies"))return "~"+string(w.substr(0,w.size()-3))+"y";
    for(View e:{"ing","ed","s"}){
        if(len>int(e.size())+3 && ends(w,e) && !ends(w,"ss"))return "~"+string(w.substr(0,w.size()-e.size()));
    }
    return "~"+string(w);
}

struct Posting {int i;float y;};
struct Bound {double center,fwd,bwd;int book,begin,end;};
struct Job {const Posting* list;double factor;int m,side;};
struct Estimate {
    double center=0,fwd=0,bwd=0;
    double upper()const{return quality(fwd,bwd,center);}
};
struct Gram {std::vector<Posting> at;float idf;bool rare;int first,last;};
using Input=std::array<string,4>;
struct Index {
    std::vector<Bound> bounds;
    std::vector<std::vector<Job>> plans;
    std::vector<Estimate> estimates;
    bool building=false,ready=false;
    Set common;
    std::unordered_map<string,int> id;
    std::vector<Gram> grams;
    std::vector<int> split{0},lens;
    int n=0;
    std::vector<Mass> left,right;
    std::vector<double> scratch;
    std::vector<std::array<double,2>> hit;
    std::vector<uint64_t> presence;
    std::vector<int> sites,ptr;
    std::vector<double> events;
    std::vector<int> count,touched;
    std::vector<unsigned char> flags;
    std::vector<double> factors;

    explicit Index(const Set &words):common(words){}
    template<typename Add>
    int each(const string &s,Add &&add) {
        size_t from=0,prev=0,old=0;
        bool before=false,older=false;
        int nword=0;
        while(from<s.size()){
            size_t end=s.find(' ',from);
            if(end==string::npos)end=s.size();
            if(end==from){++from;continue;}
            View sub(s.data()+from,end-from);
            string w(sub);
            int k=runes(sub);
            bool useful=common.count(w)==0;
            if(useful && k>=3){
                add(w,.6,1);
                add(reduced(sub,k),.4,1);
            }
            if(nword>0 && (useful||before))add(s.substr(prev,end-prev),2.,2);
            if(nword>1 && (useful||before||older))add(s.substr(old,end-old),2.,3);
            old=prev;prev=from;from=end+1;
            older=before;before=useful;++nword;
        }
        return nword;
    }

    void insert(const std::vector<string> &sentences) {
        if(!hit.empty() || sentences.size()<5 || n+sentences.size()>1000000000)throw std::invalid_argument("Invalid book");
        for(const auto &s:sentences){
            lens.push_back(each(s,[&](const string&w,double,int){
                auto pair=id.try_emplace(w,static_cast<int>(grams.size()));
                if(pair.second)grams.emplace_back();
                auto &events=grams[pair.first->second].at;
                if(events.empty() || events.back().i!=n)events.push_back({n,1.f});
                else events.back().y+=1.f;
            }));
            ++n;
        }
        split.push_back(n);
    }
    void seal() {
        if(n==0||!hit.empty())throw std::invalid_argument("Index is empty or sealed");
        double total=0;
        for(auto j:lens)total+=j;
        float mean=std::max(1.f,float(total/n));
        std::vector<float> penalty;
        for(int j:lens)penalty.push_back(1.2f*(.25f+.75f*j/mean));
        for(auto &g:grams){
            double df=g.at.size();
            g.rare=df<=.012*n;
            g.idf=static_cast<float>(std::log1p((n+.5-df)/(.5+df)));
            for(auto &e:g.at)e.y=2.2f*e.y/(e.y+penalty[e.i]);
        }
        hit.resize(n);presence.resize((n+63)/64);ptr.resize(split.size());
        flags.resize(grams.size());
        count.resize(grams.size());
        factors.resize(grams.size());
    }

    void write_bounds(){
        if(hit.empty()||ready)throw std::invalid_argument("Seal once before extending the index");
        std::vector<int> doc(n);
        for(int b=0;b+1<int(split.size());++b)
            std::fill(doc.begin()+split[b],doc.begin()+split[b+1],b);
        size_t count_runs=0;
        for(auto &g:grams){
            int last=-1;
            for(auto &e:g.at)if(doc[e.i]!=last){last=doc[e.i];++count_runs;}
        }
        bounds.reserve(count_runs);
        for(auto &g:grams){
            g.first=int(bounds.size());
            const auto &v=g.at;
            for(int i=0;i<int(v.size());){
                int j=i,d=doc[v[i].i],prev=v[i].i;
                Mass left{0,0,0},right{0,0,0};
                double f=0.,r=0.,c=0.;
                while(j<int(v.size())&&doc[v[j].i]==d){
                    const auto &e=v[j++];
                    left=left.step(table(e.i-prev),e.y);
                    f=std::max(f,left.value());
                    c=std::max(c,double(e.y));
                    prev=e.i;
                }
                for(int h=j-1;h>=i;--h){
                    right=right.step(table(prev-v[h].i),v[h].y);
                    r=std::max(r,right.value());prev=v[h].i;
                }
                bounds.push_back({c,f,r,d,i,j});
                i=j;
            }
            g.last=int(bounds.size());
        }
        plans.resize(split.size()-1);
        estimates.resize(plans.size());
        ready=true;
    }
    void apply_job(const Job &task){
        for(int j=0;j<task.m;j++){
            const auto &e=task.list[j];
            hit[e.i][task.side]+=task.factor*e.y;
            presence[e.i>>6]|=uint64_t(1)<<(e.i&63);
        }
    }

    void side(const string& s,const string& marked,int r) {
        touched.clear();
        // Quotes are already tokenized. A quote bypasses the common-frequency cap
        // only for complete matching unigrams. All quotes have equal weight.
        std::vector<int> hot;
        for(size_t a=0;a<marked.size();){
            size_t b=marked.find(' ',a);
            if(b==string::npos)b=marked.size();
            auto it=id.find(marked.substr(a,b-a));
            if(it!=id.end()){flags[it->second]=1;hot.push_back(it->second);}
            a=b+1;
        }
        each(s,[&](const string&w,double f,int size){
            auto iter=id.find(w);
            if(iter==id.end())return;
            int k=iter->second;
            if(size==1&&!grams[k].rare&&!flags[k])return;
            if(!count[k]++){
                touched.push_back(k);
                factors[k]=f*(1+flags[k]);
            }
        });
        for(int j:touched){
            auto &g=grams[j];
            double val=(1.+std::log(double(count[j])))*g.idf*factors[j];
            if(building){
                for(int i=g.first;i<g.last;++i){
                    const auto &e=bounds[i];
                    plans[e.book].push_back({g.at.data()+e.begin,val,e.end-e.begin,r});
                    auto &s=estimates[e.book];
                    s.center+=val*e.center;
                    if(r==0)s.fwd+=val*e.fwd;
                    else s.bwd+=val*e.bwd;
                }
            }else apply_job({g.at.data(),val,static_cast<int>(g.at.size()),r});
            count[j]=0;
        }
        for(int j:hot)flags[j]=0;
    }

    void prepare(const Input &q) {
        if(hit.empty())throw std::invalid_argument("Seal the book first");
        side(q[0],q[1],0);side(q[2],q[3],1);
        sites.clear();events.clear();
        size_t doc=1;
        for(size_t h=0;h<presence.size();++h){
            uint64_t bits=presence[h];
            if(!bits)continue;
            while(bits){
                int pos=int(64*h+__builtin_ctzll(bits));
                while(pos>=split[doc])ptr[doc++]=int(sites.size());
                sites.push_back(pos-split[doc-1]);
                auto &v=hit[pos];
                events.push_back(v[0]);events.push_back(v[1]);events.push_back(v[0]+v[1]);
                v[0]=v[1]=0;
                bits&=bits-1;
            }
            presence[h]=0;
        }
        while(doc<split.size())ptr[doc++]=int(sites.size());
    }
    py::tuple impulses(const Input &q){
        prepare(q);
        return py::make_tuple(sites,ptr,events);
    }

    std::array<int,4> verify(const Input &query,int k,int mode,Top &result){
        if(!ready)throw std::invalid_argument("Build book envelopes before asking for this mode");
        std::fill(estimates.begin(),estimates.end(),Estimate{});
        for(auto &q:plans)q.clear();
        building=true;
        side(query[0],query[1],0);side(query[2],query[3],1);
        building=false;
        std::vector<std::pair<double,int>> priority;
        for(int b=0;b<int(plans.size());++b)priority.push_back({-estimates[b].upper(),b});
        std::sort(priority.begin(),priority.end());
        int opened=0,visited=0,total=0,maxima=0;
        for(auto [negative,d]:priority){
            double upper=-negative;
            // Do not assume a floating comparison resolves an equality.
            const double tolerance=1.e-8*(1.+upper);
            if(mode==6 && result.n==k && result.buf[k-1].score>upper+tolerance)break;
            if((mode==8 && opened==1)||(mode==9&&opened==3))break;
            int base=split[d],end=split[d+1];
            ++opened;
            for(auto &task:plans[d])apply_job(task);
            sites.clear();events.clear();
            for(size_t h=base>>6;h<=size_t((end-1)>>6);++h){
                uint64_t bits=presence[h];
                if(!bits)continue;
                while(bits){
                    int pos=int(64*h+__builtin_ctzll(bits));
                    sites.push_back(pos-base);
                    auto &v=hit[pos];
                    events.push_back(v[0]);events.push_back(v[1]);events.push_back(v[0]+v[1]);
                    v[0]=v[1]=0;
                    bits&=bits-1;
                }
                presence[h]=0;
            }
            total+=int(sites.size());
            if(sites.empty()){
                for(int i=0;i<std::min(k,end-base);++i)result.put({0.,base+i,0,false});
                continue;
            }
            Query q(end-base,int(sites.size()),std::min(k,end-base),sites.data(),events.data(),left,right,scratch);
            q.expand(true);
            visited+=q.visits;
            maxima+=q.best.buf[0].score>upper+tolerance;
            for(int t=0;t<q.best.n;++t){
                auto rec=q.best.buf[t];rec.pos+=base;result.put(rec);
            }
        }
        return {total,visited,opened,maxima};
    }
    Passage passage;
    // Expose local evidence at the 64 candidates, never label or expected length.
    py::tuple describe(const std::vector<Input>& batch){
        int m=int(batch.size());
        py::array_t<int> answer({m,MAXK}),stats({m,4});
        py::array_t<float> features({m,MAXK,36});
        auto a=answer.mutable_unchecked<2>();
        auto z=features.mutable_unchecked<3>();
        auto v=stats.mutable_unchecked<2>();
        std::fill_n(features.mutable_data(),features.size(),0.f);
        for(int b=0;b<m;b++){
            prepare(batch[b]);
            auto info=passage.run(7,split,ptr,sites,events);
            for(int j=0;j<4;j++)v(b,j)=info[j];
            for(int j=0;j<MAXK;j++){
                Record e=passage.frontier.buf[j];
                a(b,j)=e.pos;
                int at=e.slot;
                Mass f=e.event?passage.f[at]:passage.f[at].step(table(e.pos-passage.pos[at]));
                Mass g=e.event?passage.r[at]:passage.r[at+1].step(table(passage.pos[at+1]-e.pos));
                if(g.a<0.)g.a=-1.-g.a;
                z(b,j,0)=float(e.score);
                z(b,j,1)=float(f.a);z(b,j,2)=float(f.b);z(b,j,3)=float(f.c);
                z(b,j,4)=float(g.a);z(b,j,5)=float(g.b);z(b,j,6)=float(g.c);
                int bi=int(std::upper_bound(split.begin(),split.end(),e.pos)-split.begin());
                int lo=ptr[bi-1],hi=ptr[bi],addr=e.pos-split[bi-1];
                int h=int(std::lower_bound(sites.begin()+lo,sites.begin()+hi,addr-16)-sites.begin());
                for(;h<hi&&sites[h]<=addr+16;++h){
                    int dist=sites[h]-addr;
                    for(int t=0;t<2;t++){
                        float y=float(events[3*h+t]);
                        int band=dist<-4?0:(dist>4?1:6+dist);
                        z(b,j,7+2*band+t)+=y;
                    }
                }
                for(int s=-3;s<=3;s++){
                    int p=std::max(split[bi-1],std::min(e.pos+s,split[bi]-1));
                    z(b,j,29+s+3)=float(lens[p]);
                }
            }
        }
        return py::make_tuple(answer,features,stats);
    }
    py::tuple peaks(const std::vector<Input>& batch){
        int m=int(batch.size());
        py::array_t<int> answer({m,MAXK}),stats({m,4});
        py::array_t<double> score({m,MAXK});
        auto a=answer.mutable_unchecked<2>();
        auto z=score.mutable_unchecked<2>();
        auto v=stats.mutable_unchecked<2>();
        for(int b=0;b<m;b++){
            prepare(batch[b]);
            auto info=passage.run(7,split,ptr,sites,events);
            for(int j=0;j<4;j++)v(b,j)=info[j];
            for(int j=0;j<MAXK;j++){
                a(b,j)=passage.frontier.buf[j].pos;
                z(b,j)=passage.frontier.buf[j].score;
            }
        }
        return py::make_tuple(answer,score,stats);
    }
    py::tuple separated(const std::vector<Input>& batch,int mode){
        if(mode<0||mode>6)throw std::invalid_argument("Unknown passage method");
        int m=int(batch.size());
        py::array_t<int> answer({m,8}),stats({m,4});
        py::array_t<double> score({m,8});
        auto a=answer.mutable_unchecked<2>();
        auto z=score.mutable_unchecked<2>();
        auto v=stats.mutable_unchecked<2>();
        for(int b=0;b<m;b++){
            prepare(batch[b]);
            auto info=passage.run(mode,split,ptr,sites,events);
            for(int j=0;j<4;j++)v(b,j)=info[j];
            for(int j=0;j<8;j++){
                a(b,j)=passage.choice.output[j].pos;
                z(b,j)=passage.choice.output[j].score;
            }
        }
        return py::make_tuple(answer,score,stats);
    }
    py::tuple select(const std::vector<Input>& batch,int k,int mode){
        if(k<1 || k>MAXK || k>n || mode<0 || mode>9)throw std::invalid_argument("Invalid search options");
        int m=int(batch.size());
        py::array_t<int> answer({m,k}),stats({m,4});
        py::array_t<double> score({m,k});
        auto a=answer.mutable_unchecked<2>();
        auto z=score.mutable_unchecked<2>();
        auto v=stats.mutable_unchecked<2>();
        for(int b=0;b<m;++b){
            Top result(k);
            if(mode>=6){
                auto cost=verify(batch[b],k,mode,result);
                for(int i=0;i<4;i++)v(b,i)=cost[i];
            }else {
            prepare(batch[b]);
            int visited=0;
            for(size_t j=1;j<split.size();++j){
                int base=split[j-1];
                int len=split[j]-base;
                int start=ptr[j-1];
                int p=ptr[j]-start;
                if(!p){
                    for(int i=0;i<std::min(k,len);++i)result.put({0.,base+i,0,false});
                    continue;
                }
                Query q(len,p,std::min(k,len),sites.data()+start,events.data()+start*3,left,right,scratch);
                switch(mode){
                    case 0:q.scan();break;
                    case 1:q.events();break;
                    case 2:q.expand(false);break;
                    case 3:q.expand(true);break;
                    case 4:if(p*10LL>=len*8LL)q.scan();else q.expand(true);break;
                    case 5:
                        for(int i=0;i<p;++i)q.best.put({q.v[i*3+2],q.x[i],i,true});
                        q.visits=p;
                        break;
                }
                visited+=q.visits;
                for(int t=0;t<q.best.n;++t){
                    auto rec=q.best.buf[t];
                    rec.pos+=base;
                    result.put(rec);
                }
            }
            v(b,0)=int(sites.size());v(b,1)=visited;v(b,2)=int(split.size()-1);v(b,3)=0;
            }
            for(int t=0;t<k;++t){
                a(b,t)=t<result.n?result.buf[t].pos:-1;
                z(b,t)=t<result.n?result.buf[t].score:-1.;
            }
        }
        return py::make_tuple(answer,score,stats);
    }
};
}
PYBIND11_MODULE(_wordfield,m){
    py::class_<Index>(m,"Index",py::module_local())
        .def(py::init<const Set&>())
        .def("insert",&Index::insert)
        .def("seal",&Index::seal)
        .def("write_bounds",&Index::write_bounds)
        .def_property_readonly("extra_bytes",[](const Index &x){return x.bounds.capacity()*sizeof(Bound);})
        .def("select",&Index::select)
        .def("separated",&Index::separated)
        .def("peaks",&Index::peaks)
        .def("describe",&Index::describe)
        .def("impulses",&Index::impulses)
        .def_readonly("offsets",&Index::split)
        .def_property_readonly("terms",[](const Index &x){return x.grams.size();});
}
