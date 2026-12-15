// Conditional multinomial regression over lines of one supplied article.
// All features are available at query time. Training labels are supplied separately.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
namespace {
using U = std::uint32_t;
using Text = std::vector<std::string>;
using Vector = py::array_t<float, py::array::c_style>;
using Features = std::vector<U>;
constexpr U width=1u<<23, mask=width-1;
inline U hash32(U x){
    x^=x>>16; x*=0x85ebca6bu;
    x^=x>>13; x*=0xc2b2ae35u;
    return x^(x>>16);
}
inline bool part(unsigned char b){
    return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') ||
           (b >= '0' && b <= '9') || b >= 128;
}
std::string fold(std::string s){
    for(char& c:s) if(c>='A'&&c<='Z') c+=32;
    return s;
}
static Features extract(const std::string& raw, U role,U group,const Text& names,U j,U n){
    Features out;
    out.reserve(80);
    auto term = [&](U k,U data,U scale=0){
        U code=hash32(data+k*0x9e3779b9u);
        out.push_back((code&mask) | (scale<<23));
    };
    auto local = [&](U k,U data,U scale=0){
        term(k+role*128u,data,scale);
    };
    auto structure = [&](U k,U x){
        local(k,x,2);
        term(k+10000,x,1);
    };
    structure(1,std::min(j,12u));
    structure(2,std::min(n-j,5u));
    structure(3,(j==0)*10+std::min(n,10u));
    structure(4,std::min(j*8/n,7u));
    const std::string s=fold(raw);
    U hit=0, start=0, directed=0;
    for(const auto& name:names){
        if(name.empty()) continue;
        size_t pos=s.find(name);
        if(pos!=std::string::npos){
            ++hit;
            if(pos<12)++start;
            if(pos>=3 && s.compare(pos-3,3,"by ")==0)++directed;
        }
    }
    structure(5,std::min(hit,3u));
    structure(6,start);
    structure(7,directed);
    auto count = [&](char ch){return U(std::count(s.begin(),s.end(),ch));};
    structure(8,std::min(count('('),3u));
    structure(9,std::min(count(')'),3u));
    structure(10,std::min(count(','),6u));
    structure(11,s.empty()?0:U((unsigned char)s.front()));
    structure(12,s.empty()?0:U((unsigned char)s.back()));
    structure(13,std::min(U(s.size()/35),12u));
    structure(14,j==0?hit+10u:hit);
    structure(15,s.find(" - ")!=std::string::npos||s.find("–")!=std::string::npos);
    structure(16,s.find("born")!=std::string::npos);
    structure(17,s.find("died")!=std::string::npos);
    structure(18,s.find("directed")!=std::string::npos);
    U previous=1, shape=1, words=0, dates=0, numbers=0, capitals=0;
    auto p=reinterpret_cast<const unsigned char*>(raw.data());
    auto end=p+raw.size();
    while(p<end){
        if(!part(*p)){++p;continue;}
        bool upper=*p>='A'&&*p<='Z';
        U len=0,digits=0,h=2166136261u;
        while(p<end && part(*p)){
            unsigned char c=*p++;
            if(c>='A'&&c<='Z')c+=32;
            digits+=c>='0'&&c<='9';
            h=(h^c)*16777619u;
            ++len;
        }
        ++words;capitals+=upper;
        numbers+=digits!=0;
        dates+=len==4 && digits==4;
        U code=digits==len?(len==4?2:3):upper?4:5;
        local(32,h,1);
        local(33,h+previous*17u);
        local(34,shape*179u+code);
        if(group!=role) term(8000+group,h,1);
        if(words==1)local(35,h,1);
        if(upper||digits==len)local(36,previous*13u+code);
        previous=h;shape=code;
    }
    structure(19,std::min(words/5,10u));
    structure(20,std::min(dates,3u));
    structure(21,std::min(numbers,6u));
    structure(22,std::min(capitals/2,10u));
    structure(23,j==0?std::min(dates,2u)+10u:std::min(dates,2u));
    std::sort(out.begin(),out.end());
    out.erase(std::unique(out.begin(),out.end()),out.end());
    return out;
}
inline double scale(U x){return double(1u<<(x>>23))/4.;}
double value(const Features& line,const float* w){
    double sum=0;
    for(U x:line)sum+=scale(x)*w[x&mask];
    return sum;
}
std::vector<Features> matrix(const Text& lines,int role,int group,Text names){
    if(role<0||role>=64||group<0||group>=64||lines.empty()) throw std::invalid_argument("Check inputs");
    for(auto& n:names)n=fold(n);
    std::vector<Features> result;
    result.reserve(lines.size());
    for(size_t j=0;j<lines.size();++j)result.push_back(extract(lines[j],role,group,names,j,lines.size()));
    return result;
}
struct Example{
    std::vector<Features> rows;
    std::vector<int> labels;
    int count;
};
struct Corpus{
    std::vector<Example> examples;
    long long features=0;
    void add(const Text& lines,int role,int group,const Text& names,const std::vector<int>& yes){
        if(lines.size()!=yes.size())throw std::invalid_argument("Check response count");
        for(int v:yes)if(v!=0&&v!=1)throw std::invalid_argument("Check response");
        int count=std::accumulate(yes.begin(),yes.end(),0);
        if(count==0||lines.size()<2)return;
        auto rows=matrix(lines,role,group,names);
        for(auto& r:rows) features+=r.size();
        examples.push_back({std::move(rows),yes,count});
    }
    std::pair<size_t,long long> size()const{return {examples.size(),features};}
    py::tuple fit(int epochs, double eta, int seed){
        if(epochs<1||epochs>50||eta<=0||eta>1||examples.empty())throw std::invalid_argument("Check fit");
        Vector weights(width);
        float* w=weights.mutable_data();
        std::fill_n(w,width,0.f);
        std::vector<float> accum(width,3.f);
        std::vector<size_t> perm(examples.size());
        std::iota(perm.begin(),perm.end(),0);
        std::mt19937 rng(seed);
        std::vector<double> p;
        std::vector<double> logs;
        for(int epoch=0;epoch<epochs;++epoch){
            // Preserve identical order across C++ standard libraries.
            for(size_t i=perm.size();i>1;--i)std::swap(perm[i-1],perm[size_t(rng())%i]);
            double loss=0;
            for(size_t i:perm){
                const auto& d=examples[i];
                p.clear();
                for(const auto& r:d.rows)p.push_back(value(r,w));
                const double best=*std::max_element(p.begin(),p.end());
                double total=0;
                for(auto& s:p){s=std::exp(s-best);total+=s;}
                for(size_t j=0;j<p.size();++j){
                    const double target=double(d.labels[j])/d.count;
                    p[j]/=total;
                    if(target)loss-=target*std::log(std::max(p[j],1e-120));
                    const double residual=target-p[j];
                    if(std::abs(residual)<1.e-7)continue;
                    for(auto x:d.rows[j]){
                        U k=x&mask;
                        float g=float(residual*scale(x));
                        accum[k]+=g*g;
                        w[k]+=float(eta)*g/std::sqrt(accum[k]);
                    }
                }
            }
            logs.push_back(loss/perm.size());
        }
        return py::make_tuple(weights,logs);
    }
};
static std::vector<double> log_odds(Vector w,const Text& lines,int role,int group,const Text& names){
    if(w.ndim()!=1||w.size()!=width)throw std::invalid_argument("Check model");
    auto data=matrix(lines,role,group,names);
    std::vector<double> scores;
    for(auto& r:data)scores.push_back(value(r,w.data()));
    return scores;
}
}
PYBIND11_MODULE(_two_linear,m){
    py::class_<Corpus>(m,"Corpus").def(py::init<>()).def("add",&Corpus::add).def("size",&Corpus::size)
        .def("fit",&Corpus::fit);
    m.def("read",&log_odds,py::arg("w").noconvert(),py::arg("lines"),py::arg("role"),py::arg("group"),py::arg("names"));
}
