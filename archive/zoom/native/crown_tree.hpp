// An ordered list of best openings for a common range of future ends.
// Values for each pair of openings can change order at most twice.
// This implementation is shared by the integer oracle and the log-weight solver.
#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace crown {
struct Run {
    int stop; // exclusive
    int start;
};
using List=std::vector<Run>;

struct Stats {
    size_t pairs=0,comparisons=0,slope_tests=0,merges=0,overlaps=0;
    size_t doubles=0,fragments=0,longest=0,violations=0,dominated=0;
    int i=-1,j=-1;
};

template<typename Oracle> struct Tree {
    const Oracle& model;
    int n;
    Stats work;
    typename Oracle::Score maximum{};
    Tree(const Oracle& o,int length):model(o),n(length){}

    void score(int i,int j) {
        ++work.pairs;
        const auto v=model.score(i,j);
        const int length=j-i,old=work.j-work.i;
        if(work.i<0 || maximum<v || (v==maximum && (length<old || (length==old && i<work.i)))) {
            maximum=v;
            work.i=i;
            work.j=j;
        }
    }
    static void append(List& out,int stop,int i) {
        if(!out.empty() && out.back().start==i)out.back().stop=stop;
        else out.push_back({stop,i});
    }
    int winner(int left,int right,int j) {
        ++work.comparisons;
        return model.value(right,j)>=model.value(left,j)?right:left;
    }
    bool down(int a,int b,int j) {
        ++work.slope_tests;
        return model.slope(a,j)>model.slope(b,j);
    }
    // Range endpoints have different winners. There is a unique switch.
    int first(int left,int right,int a,int b,int initial) {
        while(a+1<b) {
            int m=a+(b-a)/2;
            if(winner(left,right,m)==initial)a=m;
            else b=m;
        }
        return b;
    }
    void interval(List& result,int a,int b,int left,int right) {
        ++work.overlaps;
        const int leader=model.dominance(left,right);
        if(leader>=0) {
            ++work.dominated;
            append(result,b+1,leader);
            return;
        }
        const int f=winner(left,right,a);
        if(a==b) {append(result,b+1,f);return;}
        const int g=winner(left,right,b);
        if(g!=f) {
            append(result,first(left,right,a,b,f),f);
            append(result,b+1,g);
            return;
        }
        const int other=(f==left?right:left);
        if(b>a+1 && model.can_dip(f,other) && down(f,other,a) && !down(f,other,b-1)) {
            int l=a,h=b-1;
            while(l+1<h) {
                int m=l+(h-l)/2;
                if(down(f,other,m))l=m;
                else h=m;
            }
            if(winner(left,right,h)==other) {
                append(result,first(left,right,a,h,f),f);
                append(result,first(left,right,h,b,other),other);
                ++work.doubles;
            }
        }
        append(result,b+1,f);
    }
    List cover(int l,int r) {
        if(l+1==r) {
            score(l,l);
            return r==n?List():List{{n,l}};
        }
        int m=l+(r-l)/2;
        auto left=cover(l,m);
        auto right=cover(m,r);
        size_t a=0,b=0;
        // These are all pairs that cross the split. Only one opening
        // per end can win, even for an end equal to the split point.
        for(int j=m;j<r;++j) {
            while(left[a].stop<=j)++a;
            score(left[a].start,j);
        }
        if(r==n)return {};
        int start=r;
        ++work.merges;
        List result;
        result.reserve(left.size()-a+right.size());
        while(start<n) {
            while(left[a].stop<=start)++a;
            while(right[b].stop<=start)++b;
            const auto x=left[a],y=right[b];
            const int stop=std::min(x.stop,y.stop);
            interval(result,start,stop-1,x.start,y.start);
            start=stop;
        }
        if(result.size()>size_t(2*(r-l)-1))++work.violations;
        work.longest=std::max(work.longest,result.size());
        work.fragments+=result.size();
        return result;
    }
    Stats solve() {
        if(n<1)throw std::invalid_argument("No valid end");
        cover(0,n);
        return work;
    }
};
}
