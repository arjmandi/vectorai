#pragma once
#include "beech_text.h"

namespace beech {
struct PairMass{int r,t;Count w;};

// Live entries of the occurrence field. A word with j copies activates a prefix.
struct Field{
    std::vector<int> seen,freq,address;
    std::vector<Mass> count;
    std::vector<Line> value;
    std::array<Mass,L> joint;
    std::vector<PairMass> support;
    std::vector<Big> order;
    int a,loads;
    Count active,peak;
    Big own;

    template<class Callback> inline void visit(const Words& w,Callback f){
        for(int p=0;p<w.n;++p){
            int u=w.data[p];
            f(u,seen[u]++);
        }
        for(int p=0;p<w.n;++p) seen[w.data[p]]=0;
    }
    void overlap(const Page& text,const Support& s,const Words& raw,const Rates& cost){
        freq.assign(text.vocabulary,0);
        for(int j=0;j<a;++j) ++freq[raw.data[j]];
        for(auto& row:joint)row.fill(0);
        Words w;
        active=0;own=0;
        for(int z=0;z<s.nb;++z){
            const auto& r=s.row[s.positive[z]];
            text.load(r.left,r.right,w);++loads;
            if(!w.n) continue;
            active+=r.weight;
            int t=0;
            visit(w,[&](int u,int k){t+=k<freq[u];});
            joint[w.n][t]+=r.weight;
            own+=cost.inv[w.n+a]*(2*t*r.weight);
        }
        peak=joint[a][a];
        support.clear();
        for(int r=1;r<=K;++r)
            for(int t=0;t<=std::min(r,a);++t)
                if(joint[r][t])support.push_back({r,t,joint[r][t]});
    }

    bool lengths(const Rates& cost) const{
        Mass sizes{};
        for(auto q:support)sizes[q.r]+=q.w;
        sizes[a]-=peak;
        Big sum=0;
        for(int r=1;r<=K;++r)sum+=cost.inv[a+r]*sizes[r];
        if(Big(peak)*cost.den<2*a*sum)return false;
        for(int h=1;h<=K-a;++h){
            sum=0;
            for(int r=1;r<=K;++r)sum+=cost.inv[a+h+r]*sizes[r]*std::min(h,r);
            if(Big(peak)*cost.den*h<2*(2*a+h)*sum)return false;
        }
        return true;
    }

    inline void prefix(Line& h,int n) const{
        Big s=0;
        for(int j=K;j>0;--j){s+=h[j];h[j]=s;}
        h[0]=0;
        for(int j=1;j<=n;++j)h[j]+=h[j-1];
    }

    // The overlap distribution test, then optionally the identities inside A.
    bool names(const Rates& cost,const Words& raw,bool identity){
        std::array<int,K> ids{};
        int used=0;
        if(identity)visit(raw,[&](int u,int k){ids[used++]=address[u*K+k];});
        for(int b=1;b<=K;++b){
            Line left{},right{};
            int m=std::min(a,b);
            for(auto r:support){
                Big v=cost.inv[b+r.r]*(2*r.w);
                if(!identity)left[r.t]+=v;
                right[r.r-r.t]+=v;
            }
            if(identity){
                for(int j=0;j<a;++j)left[j+1]=value[ids[j]][b];
                std::sort(left.begin()+1,left.begin()+a+1,std::greater<Big>());
                for(int j=1;j<=m;++j)left[j]+=left[j-1];
            }else prefix(left,m);
            prefix(right,b);
            for(int c=0;c<=m;++c)if(left[c]+right[b-c]>own)return false;
        }
        return true;
    }

    void make(const Page& text,const Support& s,const Rates& cost){
        address.assign(text.vocabulary*K,0);
        count.clear();
        count.emplace_back(Mass{});
        active=0;
        Words w;
        for(int z=0;z<s.nb;++z){
            const auto& r=s.row[s.positive[z]];
            text.load(r.left,r.right,w);++loads;
            if(!w.n)continue;
            active+=r.weight;
            visit(w,[&](int u,int j){
                int& g=address[u*K+j];
                if(!g){
                    g=int(count.size());
                    count.emplace_back(Mass{});
                }
                count[g][w.n]+=r.weight;
            });
        }
        value.assign(count.size(),Line{});
        for(size_t g=1;g<count.size();++g)
            for(int r=1;r<=K;++r)if(count[g][r]){
                Big factor=2*count[g][r];
                for(int b=1;b<=K;++b)value[g][b]+=factor*cost.inv[r+b];
            }
    }

    bool unlimited(){
        order.resize(value.size()-1);
        for(int b=1;b<=K;++b){
            for(size_t g=1;g<value.size();++g)order[g-1]=value[g][b];
            auto mid=order.begin()+std::min(order.size(),size_t(b));
            if(mid!=order.end())std::nth_element(order.begin(),mid,order.end(),std::greater<Big>());
            if(std::accumulate(order.begin(),mid,Big(0))>own)return false;
        }
        return true;
    }

    inline Big score(const Words& w){
        Big total=0;
        visit(w,[&](int u,int j){total+=value[address[u*K+j]][w.n];});
        return total;
    }

    int exhaustive(const Support& s,const Page& text,const Rates& cost){
        int winner=s.best;
        Big best=0;
        Words w;
        for(int j=0;j<s.total;++j){
            const Offer& z=s.row[j];
            text.load(z.left,z.right,w);++loads;
            Big v=score(w);
            if(v>best || (v==best && z.score>s.row[winner].score)){
                winner=j;
                best=v;
            }
        }
        check(best<=Big(s.mass)*cost.den && (best>0)==(active>0));
        return winner;
    }

    // A non-strict bound suffices because the proposal wins the endpoint tie rule.
    int solve(const Page& text,Support& s,const Rates& cost,int mode,Cost* record){
        const Offer& top=s.row[s.best];
        Words raw;
        text.load(top.left,top.right,raw);
        a=raw.n;loads=1;
        Count q=s.cumulative(s.best)-s.cumulative(s.best-1);
        record[5]=q;
        record[6]=a;
        auto accept=[&](int level){
            record[2]=level;
            record[7]=loads;
            return s.best;
        };
        if(mode>=2 && a>0){
            Cost other=s.mass-q;
            if(a==K?Cost(q)*(a+1)>=other*2*a:Cost(q)*(a+2)>=other*(4*a+2))
                return accept(1);
        }
        s.tickets();
        record[4]=s.nb;
        seen.assign(text.vocabulary,0);
        if(mode>=3 && a>0){
            overlap(text,s,raw,cost);
            record[8]=peak;
            record[9]=active;
            if(!active)return accept(6);
            if(lengths(cost))return accept(2);
            if(mode>=4 && names(cost,raw,false))return accept(3);
        }
        make(text,s,cost);
        record[9]=active;
        if(!active)return accept(6);
        if(mode>=5 && a>0){
            check(score(raw)==own);
            if(names(cost,raw,true))return accept(4);
            if(mode>=6 && unlimited())return accept(5);
        }
        int j=exhaustive(s,text,cost);
        record[7]=loads;
        record[10]=s.total;
        return j;
    }
};
}
