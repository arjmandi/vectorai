// Robust comparison of nested menus. No access to scores outside the callback.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace holly {
using Mass=std::int64_t;
using List=std::vector<int>;
using Records=std::vector<Mass>;
using Path=std::array<int,3>;
using Scores=std::array<Records,3>;
using Masks=std::vector<std::vector<unsigned char>>;
constexpr Mass ceiling=Mass(1)<<48;
constexpr Mass invalid=-(Mass(1)<<61);

inline void demand(bool ok) {
    if (!ok) throw std::invalid_argument("Invalid quotation bounds, path or mass");
}
struct Result {
    Path winner;
    Mass gap;
};
struct Transcript {
    Path path;
    int rounds=0, tests=0, early=0, unresolved=0, used=0, reused=0;
    List purchased;
    std::vector<Path> route;
};
struct Menu {
    int m,r;
    std::vector<List> runs, left, right;
    List passage, mid;
    Masks subset;
    Menu(std::vector<List> groups, List doc, const Masks& allowed, Masks containment)
        :m(int(groups.size())),r(int(doc.size())),runs(std::move(groups)),
         left(m),right(m),passage(std::move(doc)),subset(std::move(containment)) {
        demand(m>0 && int(subset.size())==m && allowed.size()==3);
        for (auto& row:allowed) demand(int(row.size())==m);
        for (int i=0;i<m;i++) {
            demand(int(subset[i].size())==m && subset[i][i] && allowed[2][i]);
            auto &a=runs[i];
            demand(a.size()<=256 && std::is_sorted(a.begin(),a.end()));
            for (int k=0;k<int(a.size());k++)
                demand(a[k]>=0 && a[k]<r && (k==0 || a[k]>a[k-1]));
        }
        demand(std::is_sorted(passage.begin(),passage.end()));
        for (int j=0;j<m;j++) if (allowed[1][j]) {
            for (int i=0;i<m;i++) {
                if (allowed[0][i] && subset[i][j]) left[j].push_back(i);
                if (allowed[2][i] && subset[j][i]) right[j].push_back(i);
            }
            if (!left[j].empty() && !right[j].empty()) mid.push_back(j);
        }
        demand(!mid.empty());
    }
    static int choose(const List& ids,const Records& score,Mass& gap) {
        int i=-1;
        Mass high=invalid, low=invalid;
        for (int j:ids) {
            if (score[j]>high) { i=j; low=high; high=score[j]; }
            else low=std::max(low,score[j]);
        }
        gap=(low==invalid ? -1 : high-low);
        return i;
    }
    Result maximize(const Records& a,const Records& b,const Records& c) const {
        Path best{};
        Mass high=invalid,low=invalid;
        for (int j:mid) {
            Mass x,y;
            int i=choose(left[j],a,x), k=choose(right[j],c,y);
            Mass value=a[i]+b[j]+c[k];
            Path h{i,j,k};
            if (value>high || (value==high && h<best)) {
                low=high; high=value; best=h;
            } else low=std::max(low,value);
            if (x>=0) low=std::max(low,value-x);
            if (y>=0) low=std::max(low,value-y);
        }
        return {best,low==invalid?-1:high-low};
    }
    Mass units(int i,const Records& v,const Records& caps) const {
        int prev=-1;
        Mass total=0,part=0;
        for (int k:runs[i]) {
            int p=passage[k];
            if (prev!=p) {total+=part; part=0; prev=p;}
            part=std::min(caps[p],part+v[k]);
        }
        return total+part;
    }
    static Mass ceildiv(Mass z,Mass d) {
        return z/d+Mass(z%d>0);
    }
    static Mass difference(const List& a,const List& b,const Records& high,const Records& low) {
        auto i=a.begin(), j=b.begin();
        Mass s=0;
        while (i!=a.end() || j!=b.end()) {
            if (j==b.end() || (i!=a.end() && *i<*j)) s+=high[*i++];
            else if (i==a.end() || *j<*i) s-=low[*j++];
            else {i++; j++;}
        }
        return s;
    }
    bool certificate(const Path& p,const Records& high,const Records& low,
                     const Records& upper,const Records& lower,Mass d) const {
        Scores votes;
        for (int u=0;u<3;u++) {
            int j=p[u];
            auto& row=votes[u]; row.resize(m);
            for (int i=0;i<m;i++) {
                Mass z=upper[i]-lower[j];
                if (subset[i][j]) z=std::min(z,Mass(0));
                if (i==j) z=0;
                else z=std::min(z,ceildiv(difference(runs[i],runs[j],high,low),d));
                row[i]=z;
            }
        }
        return maximize(votes[0],votes[1],votes[2]).winner==p;
    }
    template<class Get>
    Transcript search(const Records& caps, Records low, Records high, Mass d, bool cancel,
                      Get get, bool save=false) const {
        demand(int(low.size())==r && high.size()==low.size() && d>0 && d<=ceiling);
        Mass all=0;
        for (Mass t:caps) { demand(t>=0 && t<=ceiling-all);all+=t; }
        for (int k=0;k<r;k++) {
            int p=passage[k];
            demand(p>=0 && p<int(caps.size()) && 0<=low[k] && low[k]<=high[k] && high[k]<=caps[p]);
        }
        Transcript out{};
        for (int k=0;k<r;k++) out.unresolved+=low[k]!=high[k];
        Records upper(m),lower(m);
        std::vector<unsigned char> measured(r);
        for (;;) {
            for (int i=0;i<m;i++) {
                upper[i]=units(i,high,caps)/d;
                lower[i]=units(i,low,caps)/d;
            }
            auto [p,gap]=maximize(upper,upper,upper);
            if (save) out.route.push_back(p);
            out.path=p;
            Mass spread=0;
            for (int i:p) spread+=upper[i]-lower[i];
            if (spread==0 || gap<0 || gap>spread) return out;
            if (cancel) {
                out.tests++;
                if (certificate(p,high,low,upper,lower,d)) {out.early=1;return out;}
            }
            auto before=out.purchased.size();
            for (int i:p) for (int k:runs[i]) {
                out.used++;
                if (measured[k]) out.reused++;
                if (low[k]==high[k]) continue;
                Mass t=get(k);
                demand(low[k]<=t && t<=high[k]);
                low[k]=high[k]=t; measured[k]=1;
                out.purchased.push_back(k);
            }
            demand(before<out.purchased.size() && int(out.purchased.size())<=out.unresolved);
            out.rounds++;
        }
    }
};
} // namespace holly
