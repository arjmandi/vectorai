// Exponential evidence flows. Workspace capacities can be reused across requests.
// Cost functions use identical impulse inputs. Caller validates all bounds and addresses.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
constexpr int TAIL=68800;
constexpr int MAXK=64;
struct Mass {
    double a,b,c;
    inline double value() const { return a + 0.5*b + 0.125*c; }
    inline Mass step(const Mass &m, double kick=0) const {
        return {a*m.a+kick,b*m.b+kick,c*m.c+kick};
    }
};
struct Table {
    std::array<Mass,TAIL+1> power;
    Table(){
        for(int i=0;i<TAIL;i++)
            power[i]={std::exp2(-i/2.),std::exp2(-i/10.),std::exp2(-i/64.)};
        power[TAIL]={0.,0.,0.};
    }
    inline const Mass &operator()(int d) const {return power[std::min(d,TAIL)];}
};
const Table table;
inline double quality(double a,double b,double local=0) {
    return local+(a+b)+.125*a*b;
}
struct Record {
    double score;
    int pos;
    int slot; // impulse index, or the impulse immediately on the left of an interior position
    bool event;
};
inline bool better(const Record &a,const Record &b) {
    return a.score>b.score || (a.score==b.score && a.pos<b.pos);
}
struct Top {
    int k,n;
    std::array<Record,MAXK> buf;
    explicit Top(int want):k(want),n(0){}
    inline void put(Record x) {
        if(n==k && !better(x,buf[n-1]))return;
        if(n<k)n++;
        int i=n-1;
        while(i>0 && better(x,buf[i-1])){buf[i]=buf[i-1];--i;}
        buf[i]=x;
    }
    inline void distinct(Record x) {
        if(n==k && !better(x,buf[n-1]))return;
        for(int i=0;i<n;++i)if(buf[i].pos==x.pos)return;
        put(x);
    }
};
struct Query {
    int n,p,k;
    const int *x;
    const double *v;
    std::vector<Mass> &left,&right;
    std::vector<double> &array;
    int visits=0;
    Top best;
    Query(int N,int P,int K,const int *X,const double *V,std::vector<Mass>&L,std::vector<Mass>&R,std::vector<double>&A):
         n(N),p(P),k(K),x(X),v(V),left(L),right(R),array(A),best(K) {}

    void scan() {
        array.resize(n);
        Mass f{0,0,0},b{0,0,0};
        const Mass step=table(1);
        for(int i=0,j=0;i<n;++i){
            const double impulse=(j<p && x[j]==i)?v[3*j++]:0.;
            f=f.step(step,impulse);
            array[i]=f.value();
        }
        for(int i=n-1,j=p-1;i>=0;--i){
            bool at=(j>=0 && x[j]==i);
            b=b.step(step,at?v[3*j+1]:0.);
            double local=at?v[3*j+2]:0.;
            best.put({quality(array[i],b.value(),local),i,j,at});
            j-=at;
        }
        visits=n;
    }
    void events() {
        left.resize(p);
        right.resize(p);
        Mass f{0,0,0},b{0,0,0};
        for(int i=0,prev=0;i<p;prev=x[i++]){
            f=f.step(table(x[i]-prev),v[i*3]);
            left[i]=f;
        }
        for(int i=p-1,prev=n-1;i>=0;prev=x[i--]){
            b=b.step(table(prev-x[i]),v[3*i+1]);
            right[i]=b;
            best.put({quality(left[i].value(),b.value(),v[3*i+2]),x[i],i,true});
        }
        visits=p;
    }
    Record gap(int j,int pos) {
        double a=(j>=0)?left[j].step(table(pos-x[j])).value():0.;
        double b=(j+1<p)?right[j+1].step(table(x[j+1]-pos)).value():0.;
        ++visits;
        return {quality(a,b),pos,j,false};
    }
    bool inside(int gap_id,int pos) const {
        return pos>=0 && pos<n && (gap_id<0 || pos>x[gap_id]) && (gap_id+1>=p || pos<x[gap_id+1]);
    }
    void expand(bool lazy) {
        events();
        if(k==1 && best.n && best.buf[0].score>0.)return;
        if(!lazy) {
            Top leaders=best;
            for(int i=0;i<leaders.n;++i){
                auto r=leaders.buf[i];
                for(int sign: {-1,1}){
                    int j=r.slot-(sign<0);
                    for(int h=1;h<k;++h){
                        int a=r.pos+sign*h;
                        if(!inside(j,a))break;
                        best.distinct(gap(j,a));
                    }
                }
            }
        } else {
            // Unopened events and exposed non-events compete in a bounded queue.
            // Every positive non-event has a monotonic route to a higher event.
            auto reverse=[](const Record&a,const Record&b){return better(b,a);};
            std::array<Record,MAXK*3+2> candidates;
            int m=best.n;
            std::copy_n(best.buf.begin(),m,candidates.begin());
            std::make_heap(candidates.begin(),candidates.begin()+m,reverse);
            best.n=0;
            while(best.n<k && m){
                std::pop_heap(candidates.begin(),candidates.begin()+m,reverse);
                auto r=candidates[--m];
                best.put(r);
                if(best.n==k)break;
                for(int sign: {-1,1}){
                    int j=r.slot-((sign<0)&&r.event);
                    int pos=r.pos+sign;
                    if(!inside(j,pos))continue;
                    bool duplicate=false;
                    for(int t=0;t<best.n;++t)duplicate |= best.buf[t].pos==pos;
                    for(int t=0;t<m;++t)duplicate |= candidates[t].pos==pos;
                    if(duplicate)continue;
                    candidates[m++]=gap(j,pos);
                    std::push_heap(candidates.begin(),candidates.begin()+m,reverse);
                }
            }
        }
        // Handle an all-zero field, exact zero-score tails and underflow ties.
        if(best.n<k || best.buf[k-1].score==0.){
            int j=-1;
            for(int i=0;i<k;++i){
                if(j+1<p && x[j+1]==i){++j;continue;}
                best.distinct(gap(j,i));
            }
        }
    }
};
}

extern "C" int waves_batch(int method,int count,int k,const int* n,const int*ptr,const int*x,
          const double*v,int*ids,double*score,int*visits,int cycles){
    if(k<1 || k>MAXK || count<1 || method<0 || method>4 || cycles<1)return -1;
    std::vector<Mass> l,r;
    std::vector<double> a;
    for(int h=0;h<cycles;++h){
        for(int i=0;i<count;++i){
            if(k>n[i])return -2;
            auto p=ptr[i+1]-ptr[i];
            Query q(n[i],p,k,x+ptr[i],v+3*ptr[i],l,r,a);
            if(method==0 || (method==4 && 4LL*p>n[i]))q.scan();
            else if(method==1)q.events();
            else q.expand(method==3||method==4);
            for(int t=0;t<k;++t){
                ids[k*i+t]=t<q.best.n?q.best.buf[t].pos:-1;
                score[k*i+t]=t<q.best.n?q.best.buf[t].score:-1.;
            }
            visits[i]=q.visits;
        }
    }
    return 0;
}
