#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>

namespace beech {
namespace py=pybind11;
using Count=uint32_t;
using Cost=uint64_t;
using Big=__uint128_t;
template<class T> using Input=py::array_t<T,py::array::c_style>;
using I=Input<int32_t>;
using V=Input<float>;
using F=Input<double>;

constexpr int K=30;
constexpr int L=31;
constexpr int N=384;
constexpr int W=K*N;
constexpr int Metrics=11;
using Line=std::array<Big,L>;
using Mass=std::array<Count,L>;

inline void check(bool valid) {
    if(!valid) throw std::invalid_argument("Check quotation blocks, visible endpoints, or decision settings");
}

template<class T> std::vector<int> copy_int(const T& a, int limit) {
    check(a.ndim()==1 && a.size()<=limit);
    if(a.size()==0) return {};
    return {a.data(),a.data()+a.size()};
}

struct Part {
    int g,base,after,suffix,prefix,single;
};

struct Words{
    int n;
    int data[K];
};

struct Page {
    std::vector<Part> rows;
    std::vector<int> center,material,ptr,single;
    int n,vocabulary;

    Page(I cuts,I center0,I material0,I ptr0,I single0) :
       center(copy_int(center0,N*K)),material(copy_int(material0,(3*N+W)*K)),
       ptr(copy_int(ptr0,3*N+W+1)),single(copy_int(single0,W)) {
        check(cuts.ndim()==2 && cuts.shape(0)>=1 && cuts.shape(0)<=N && cuts.shape(1)==6);
        check(!ptr.empty() && ptr.front()==0 && size_t(ptr.back())==material.size());
        for(size_t i=1;i<ptr.size();++i)
            check(ptr[i]>=ptr[i-1] && size_t(ptr[i])<=material.size());
        n=int(cuts.shape(0));
        rows.reserve(n);
        auto test=[&](int w){check(w>=0 && w<65536);vocabulary=std::max(vocabulary,w+1);};
        vocabulary=0;
        for(int w:center) test(w);
        for(int w:material) test(w);
        auto slice=[&](int k){check(k>=0 && size_t(k)+1<ptr.size());};
        for(int j:single) slice(j);
        for(int i=0;i<n;++i){
            const int* p=cuts.data()+6*i;
            Part t{p[0],p[1],p[2],p[3],p[4],p[5]};
            check(t.base>=0 && t.after>=t.base && size_t(t.after)<=center.size());
            check(t.single>=0 && size_t(t.single)<single.size());
            slice(t.suffix);slice(t.prefix);
            if(i==0) check(t.g==0 && t.base==0);
            else{
                Part u=rows.back();
                if(u.g==t.g) check(u.base==t.base && u.after==t.after);
                else check(u.g+1==t.g && u.after==t.base);
            }
            rows.push_back(t);
        }
        check(size_t(rows.back().after)==center.size());
        // Check all index arithmetic once. No part of a word is matched by a hash.
        for(int i=0;i<n;++i)
            for(int j=i;j<std::min(n,i+K);++j){
                if(rows[i].g==rows[j].g) check(size_t(rows[i].single+j-i)<single.size());
                check(length(i,j)<=K);
            }
    }
    size_t bytes() const{
        return rows.size()*sizeof(Part)+(center.size()+material.size()+ptr.size()+single.size())*sizeof(int);
    }
    size_t retained() const{
        return rows.capacity()*sizeof(Part)+(center.capacity()+material.capacity()+ptr.capacity()+single.capacity())*sizeof(int);
    }
    inline int size(int u) const{return ptr[u+1]-ptr[u];}
    inline int length(int i,int j) const{
        const Part& a=rows[i];
        const Part& b=rows[j];
        if(a.g==b.g) return size(single[a.single+j-i]);
        return size(a.suffix)+(b.base-a.after)+size(b.prefix);
    }
    inline void append(Words& w,int u) const{
        int d=size(u);
        if(d){
            std::memcpy(w.data+w.n,material.data()+ptr[u],d*sizeof(int));
            w.n+=d;
        }
    }
    inline void load(int i,int j,Words& w) const{
        const Part& a=rows[i];
        const Part& b=rows[j];
        w.n=0;
        if(a.g==b.g){
            append(w,single[a.single+j-i]);
            return;
        }
        append(w,a.suffix);
        if(b.base>a.after){
            std::memcpy(w.data+w.n,center.data()+a.after,(b.base-a.after)*sizeof(int));
            w.n+=b.base-a.after;
        }
        append(w,b.prefix);
    }
    py::array_t<int> display() const{
        int m=0;
        for(int i=0;i<n;++i) m+=std::min(n-i,K);
        py::array_t<int> result({m,K});
        int* y=result.mutable_data();
        std::fill(y,y+size_t(m)*K,-1);
        Words w;
        for(int i=0;i<n;++i)
            for(int j=i;j<std::min(n,i+K);++j){
                load(i,j,w);
                std::copy(w.data,w.data+w.n,y);
                y+=K;
            }
        return result;
    }
};

inline Big unit(){
    Big v=1;
    for(int k=1;k<=2*K;++k) v=(v/std::gcd(Cost(v%k),Cost(k)))*k;
    return v;
}

struct Rates{
    Big den;
    std::array<Big,2*K+1> inv{};
    Rates():den(unit()){
        for(int j=1;j<=2*K;++j) inv[j]=den/j;
    }
};

struct Offer{
    int left,right;
    float score;
    double cumulative;
    Count weight;
};

inline Count nearest(double v){
    // v is nonnegative, at most 2^25. Match nearest with ties to even.
    Count a=Count(v);
    double r=v-double(a);
    return a+(r>0.5 || (r==0.5 && (a&1)));
}

// Inactive locations never enter the candidate list. Keep the same increasing order.
struct Support {
    std::array<Offer,W> row;
    std::array<int,W> positive;
    int total,nb,best;
    Count mass;
    void enumerate(const float* y,int n,bool just_max=false){
        float peak=-std::numeric_limits<float>::infinity();
        total=nb=0;best=-1;
        for(int i=0;i<n;++i){
            float a=y[2*i],b=y[2*i+1];
            if(!(std::isfinite(a)&&std::isfinite(b))){
                check(a==-std::numeric_limits<float>::infinity() && a==b);
            } else check(std::abs(a)<1000.0f && std::abs(b)<1000.0f);
        }
        for(int i=0;i<n;++i){
            float s=y[2*i];
            if(!std::isfinite(s))continue;
            for(int j=i;j<std::min(i+K,n);++j){
                float e=y[2*j+1];
                if(!std::isfinite(e))continue;
                float z=s+e;
                if(z>peak){
                    peak=z;
                    best=just_max?0:total;
                    if(just_max){
                        row[0].left=i;row[0].right=j;row[0].score=z;
                    }
                }
                if(!just_max){
                    Offer& current=row[total];
                    current.left=i;current.right=j;current.score=z;
                }
                ++total;
            }
        }
        check(best>=0 && total<=W);
    }
    void accumulate(double temp,int depth){
        check(std::isfinite(temp) && temp>0. && temp<=100. && depth>=1 && depth<=25);
        double high=row[best].score;
        double c=0.0;
        for(int j=0;j<total;++j){
            c+=std::exp((double(row[j].score)-high)/temp);
            row[j].cumulative=c;
        }
        mass=1u<<depth;
        check(c>=1.0 && std::isfinite(c));
    }
    Count cumulative(int j) const{
        return j<0?0:nearest((row[j].cumulative/row[total-1].cumulative)*mass);
    }
    void tickets(){
        Count old=0;
        for(int j=0;j<total;++j){
            Count w=cumulative(j);
            check(w>=old);
            row[j].weight=w-old;
            if(w>old) positive[nb++]=j;
            old=w;
        }
        check(old==mass && nb>0);
    }
};
}
