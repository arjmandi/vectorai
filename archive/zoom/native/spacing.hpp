// Exact fixed-size interval selection and sparse center search for a disjoint view.
// Requires the field primitives in waves.cpp. K=8, width=5, sufficient count=64.
#include <numeric>
namespace {
constexpr int NWIN=8;
constexpr int WIDTH=5;
constexpr int SUFFICIENT=(NWIN-1)*(2*WIDTH-1)+1;
static_assert(SUFFICIENT==MAXK);
static constexpr double FAIL=-std::numeric_limits<double>::infinity();

struct Choice {
    std::array<Record,NWIN> output;
    double total=FAIL;
    double outside=FAIL;
    int count=0;

    // Score ties in the native implementation prefer excluding the last address
    // recursively. This colexicographic order also prefers replacing one site with
    // an earlier one, hence satisfies the finite candidate reduction.
    void small(const Top &rank, bool greedy=false, bool distinct=true,double cut=-1.){
        const int n=rank.n;
        if(greedy || !distinct){
            count=0;total=0.;
            for(int j=0;j<n && count<NWIN;++j){
                bool ok=true;
                if(distinct)for(int z=0;z<count;++z)
                    ok &= std::abs(output[z].pos-rank.buf[j].pos)>=WIDTH;
                if(!ok)continue;
                output[count++]=rank.buf[j]; total+=rank.buf[j].score;
            }
            return;
        }
        std::array<Record,MAXK> a;
        std::copy_n(rank.buf.begin(),n,a.begin());
        std::sort(a.begin(),a.begin()+n,[](const auto&u,const auto&v){return u.pos<v.pos;});
        double dp[MAXK+1][NWIN+1];
        std::array<int,MAXK> prev,chosen;
        dp[0][0]=0.;
        for(int t=1;t<=NWIN;t++)dp[0][t]=FAIL;
        for(int j=0,p=0;j<n;j++){
            while(p<j&&a[p].pos<=a[j].pos-WIDTH)++p;
            prev[j]=p;
            chosen[j]=0;dp[j+1][0]=0.;
            for(int t=1;t<=NWIN;t++){
                double inc=dp[p][t-1]+a[j].score, keep=dp[j][t];
                if(inc>keep){chosen[j]|=1<<t;dp[j+1][t]=inc;}
                else dp[j+1][t]=keep;
            }
        }
        total=dp[n][NWIN];
        outside=FAIL;
        if(n && cut<0.)cut=rank.buf[n-1].score;
        if(n)for(int t=0;t<NWIN;t++)
            outside=std::max(outside,dp[n][t]+(NWIN-t)*cut);
        count=0;
        if(!std::isfinite(total))return;
        int t=NWIN;
        for(int j=n-1;j>=0&&t>0;){
            if(chosen[j]&(1<<t)){
                output[count++]=a[j];
                t--;j=prev[j]-1;
            }else --j;
        }
        std::sort(output.begin(),output.begin()+count,better);
    }
    void full(const std::vector<double>&score,std::vector<double>&prev,std::vector<double>&cur,
              std::vector<uint16_t>&chosen){
        int n=int(score.size());
        prev.assign(n+1,0.);
        cur.resize(n+1);
        chosen.assign(n,0);
        for(int t=1;t<=NWIN;t++){
            cur[0]=FAIL;
            for(int j=0;j<n;j++){
                double inc=prev[std::max(0,j-WIDTH+1)]+score[j],keep=cur[j];
                if(inc>keep){chosen[j]|=uint16_t(1)<<t;cur[j+1]=inc;}
                else cur[j+1]=keep;
            }
            cur.swap(prev);
        }
        total=prev.back();count=0;
        if(!std::isfinite(total))return;
        int t=NWIN;
        for(int j=n-1;j>=0&&t>0;){
            if(chosen[j]&(1<<t)){
                output[count++]={score[j],j,0,false};--t;j-=WIDTH;
            }else --j;
        }
        std::sort(output.begin(),output.begin()+count,better);
    }
};

struct Passage {
    std::vector<int> pos;
    std::vector<Mass> f,r;
    std::vector<double> dense,dp,cache;
    std::vector<uint16_t> chosen;
    Top seeds{MAXK}, frontier{MAXK};
    Choice choice;
    int visited=0,expanded=0,probes=0;

    void start(){
        pos.clear();f.clear();r.clear();
        choice=Choice{};visited=expanded=probes=0;seeds.n=0;
    }
    void index(int base,int length,int m,const int*x,const double*v) {
        const int first=2,last=length-3;
        // Add both legal endpoints as zero-local-mass seeds when they are not events.
        int a=int(pos.size()),i=0;
        Mass z{0,0,0};
        int prev=0;
        auto add=[&](int t) {
            z=z.step(table(t-prev));
            pos.push_back(base+t); f.push_back(z);
            prev=t;
        };
        for(;i<m && x[i]<first;++i){z=z.step(table(x[i]-prev),v[i*3]);prev=x[i];}
        if(i==m||x[i]!=first)add(first);
        for(;i<m && x[i]<=last;++i){
            z=z.step(table(x[i]-prev),v[i*3]);
            pos.push_back(base+x[i]);f.push_back(z);prev=x[i];
        }
        if(pos.back()<base+last)add(last);
        z=Mass{0,0,0};prev=length-1;
        r.resize(pos.size());
        i=m-1;
        for(;i>=0 && x[i]>last;--i){z=z.step(table(prev-x[i]),v[i*3+1]);prev=x[i];}
        for(int j=int(pos.size())-1;j>=a;--j){
            int t=pos[j]-base;
            bool hit=i>=0&&x[i]==t;
            z=z.step(table(prev-t),hit?v[i*3+1]:0.);
            r[j]=z; prev=t;
            double y=quality(f[j].value(),z.value(),hit?v[3*i+2]:0.);
            if(seeds.n<MAXK || y>=seeds.buf[MAXK-1].score)
                seeds.put({y,pos[j],j,true});
            if(hit)--i;
        }
        // Gaps between books have width 5 and carry no legal sites.
        r[a].a=-1.-r[a].a;
    }
    // A minus sign on the first right state records book boundaries for gap search.
    bool inside(int j,int t)const {
        return j>=0 && j+1<int(pos.size()) && r[j+1].a>=0. && pos[j]<t && t<pos[j+1];
    }
    Record gap(int j,int t){
        ++visited;
        return {quality(f[j].step(table(t-pos[j])).value(),r[j+1].step(table(pos[j+1]-t)).value()),t,j,false};
    }
    void zero(Top &q,const std::vector<int> &split){
        if(q.n==MAXK && q.buf[MAXK-1].score>0.)return;
        int filled=0,j=0;
        for(int d=1;d<int(split.size())&&filled<MAXK;d++){
            for(int x=split[d-1]+2;x<split[d]-2&&filled<MAXK;x++,filled++){
                while(j+1<int(pos.size()) && pos[j+1]<=x)++j;
                if(pos[j]==x)continue;
                q.distinct(gap(j,x));
            }
        }
    }
    void radius(const std::vector<int> &split){
        Top top=seeds;
        for(int i=0;i<seeds.n;i++)for(int s:{-1,1}){
            auto e=seeds.buf[i];
            int j=e.slot-(s<0);
            for(int h=1;h<MAXK;h++){
                int t=e.pos+s*h;
                if(!inside(j,t))break;
                top.distinct(gap(j,t));
            }
        }
        zero(top,split);
        expanded=top.n;
        choice.small(top);++probes;
    }
    void lazy(const std::vector<int>&split,int mode){
        Top q(MAXK);
        int m=seeds.n;
        std::array<Record,MAXK*3+2> candidates;
        auto cmp=[](const Record&a,const Record&b){return better(b,a);};
        std::copy_n(seeds.buf.begin(),m,candidates.begin());
        std::make_heap(candidates.begin(),candidates.begin()+m,cmp);
        while(m && q.n<MAXK){
            std::pop_heap(candidates.begin(),candidates.begin()+m,cmp);
            Record e=candidates[--m];
            if(e.score==0.)break;
            q.put(e);
            expanded=q.n;
            for(int s:{-1,1}){
                int j=e.slot-((s<0)&&e.event);
                int t=e.pos+s;
                if(!inside(j,t))continue;
                bool dup=false;
                for(int h=0;h<q.n;h++)dup|=q.buf[h].pos==t;
                for(int h=0;h<m;h++)dup|=candidates[h].pos==t;
                if(dup)continue;
                candidates[m++]=gap(j,t);
                std::push_heap(candidates.begin(),candidates.begin()+m,cmp);
            }
            if(q.n>=8 && ((mode==4 && !(q.n&(q.n-1)))||mode==5||mode==6)){
                choice.small(q,mode==5,mode!=6,m?candidates[0].score:0.);++probes;
                if(choice.count==8 && (mode!=4 || choice.total>choice.outside+1.e-10*(1.+choice.total)))return;
            }
        }
        if(q.n<MAXK){
            for(int i=0;i<seeds.n;i++)q.distinct(seeds.buf[i]);
            zero(q,split);
        }
        expanded=q.n;
        if(mode==7){frontier=q;return;}
        choice.small(q,mode==5,mode!=6);++probes;
    }
    void scan(int base,int length,int m,const int*x,const double*v,bool full){
        const Mass step=table(1);
        Mass a{0,0,0},b{0,0,0};
        for(int i=0,j=0;i<length;++i){
            a=a.step(step,j<m&&x[j]==i?v[3*j++]:0.);
            dense[i+base]=a.value();
        }
        for(int i=length-1,j=m-1;i>=0;--i){
            bool hit=j>=0&&x[j]==i;
            b=b.step(step,hit?v[3*j+1]:0.);
            double u=hit?v[3*j+2]:0.;
            j-=hit;
            if(i<2||i+2>=length){dense[i+base]=FAIL;continue;}
            double y=quality(dense[i+base],b.value(),u);
            dense[i+base]=y;
            if(!full)seeds.put({y,i+base,0,true});
        }
        visited+=length;
    }
    std::array<int,4> run(int mode,const std::vector<int>&split,const std::vector<int>&ptr,
        const std::vector<int>&sites,const std::vector<double>&events){
        start();
        if(mode<2)dense.resize(split.back());
        for(int b=1;b<int(split.size());b++){
            int base=split[b-1],len=split[b]-base,i=ptr[b-1],p=ptr[b]-i;
            const int*x=p?sites.data()+i:nullptr;
            const double*v=p?events.data()+i*3:nullptr;
            if(mode<=1)scan(base,len,p,x,v,mode==0);
            else index(base,len,p,x,v);
        }
        visited+=int(pos.size());
        if(mode==0){choice.full(dense,dp,cache,chosen);++probes;expanded=split.back();}
        else if(mode==1){choice.small(seeds);++probes;expanded=seeds.n;}
        else if(mode==2)radius(split);
        else lazy(split,mode);
        if((mode!=7 && choice.count!=8)||(mode==7 && frontier.n!=MAXK))throw std::invalid_argument("Insufficient independent windows");
        return {int(sites.size()),visited,expanded,probes};
    }
};
}
