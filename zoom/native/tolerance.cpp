// Constrained optimal values of a whole paragraph. The common tail has no observations.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
using I=py::array_t<int,py::array::c_style|py::array::forcecast>;
using D=py::array_t<double,py::array::c_style|py::array::forcecast>;
using Table=std::vector<double>;
struct Line { double price,gap; };
struct Work {
    const int *c;
    const double *v;
    const int n,m,B;
    double *out;
    // Number of effective updates, join entries and comparisons. Space counts
    // objective table cells only, excluding the input and two outputs per item.
    long long changes=0,joins=0,scans=0,active=0,required=0,space=0;
    std::vector<int> order;
    double eps=0;
    void add(double *a,int top,int i,int lo=0) {
        const int weight=c[i];
        const double gain=v[i];
        const int bottom=weight+lo;
        if(bottom>top || gain<=0)return;
        changes+=top-bottom+1;
        for(int b=top;b>=bottom;--b)a[b]=std::max(a[b],a[b-weight]+gain);
    }
    double join(const double *x,const double *y,int top,int sx,int sy){
        if(top>=sx+sy)return x[sx]+y[sy];
        int low=std::max(0,top-sy),high=std::min(top,sx);
        joins+=high-low+1;
        double a=0,b=0,h=0,g=0;
        for(;low+3<=high;low+=4){
            a=std::max(a,x[low]+y[top-low]);
            b=std::max(b,x[low+1]+y[top-low-1]);
            h=std::max(h,x[low+2]+y[top-low-2]);
            g=std::max(g,x[low+3]+y[top-low-3]);
        }
        for(;low<=high;++low)a=std::max(a,x[low]+y[top-low]);
        return std::max(std::max(a,b),std::max(h,g));
    }
    void sort_density(){
        order.clear();
        double total=0.;
        for(int i=0;i<n;++i)if(c[i]<=B && v[i]>0.){
            order.push_back(i);total+=v[i];
        }
        eps=1.e-10*std::max(1.,total);
        std::vector<double> density(n);
        for(int i:order)density[i]=v[i]/c[i];
        std::sort(order.begin(),order.end(),[&](int a,int b){
            const auto x=density[a],y=density[b];
            return x>y || (x==y && a<b);
        });
    }
    Line bound(int skip,int cap){
        // Profit of the greedy prefix cancels from the fractional gap.
        int left=cap;
        double price=-1,gap=0;
        int visits=0;
        for(int i:order){
            if(i==skip)continue;
            ++scans;
            if(price>=0 && ++visits>48)break;
            if(c[i]<=left){
                left-=c[i];
                if(price>=0)gap-=v[i];
            }else if(price<0){
                price=v[i]/c[i];
                gap=price*left;
            }
            if(left==0)break;
        }
        // A tight integral prefix gives a zero gap for the next density.
        if(left==0 && price<0){
            int remaining=cap;
            for(int i:order)if(i!=skip){
                ++scans;
                remaining-=c[i];
                if(!remaining){price=v[i]/c[i];break;}
            }
        }
        return {std::max(0.,price),std::max(0.,gap)+eps};
    }

    double constrained(int skip,int cap){
        if(!cap)return 0.;
        Line line=bound(skip,cap);
        int room=cap;
        double offset=0;
        std::vector<int> open;
        for(int i:order)if(i!=skip){
            ++scans;
            double r=v[i]-line.price*c[i];
            if(r>line.gap){
                room-=c[i];offset+=v[i];
            }else if(r>=-line.gap && c[i]<=cap)open.push_back(i);
        }
        if(room<0)throw std::runtime_error("Negative free capacity");
        space=std::max(space,room+1LL);
        Table state(room+1,0.);
        for(int i:open)add(state.data(),room,i);
        return offset+state.back();
    }
    void separate(){
        sort_density();
        // One unconstrained value is shared. At a breakpoint, the lower
        // bound can sometimes prove which side already attains that value.
        double opt=constrained(-1,B);
        Line line=bound(-1,B);
        for(int i=0;i<m;++i){
            if(c[i]>B){out[2*i]=opt;out[2*i+1]=-1.;continue;}
            double r=v[i]-line.price*c[i];
            if(r>line.gap){
                out[2*i]=constrained(i,B);
                out[2*i+1]=std::max(0.,opt-v[i]);
            }else if(r< -line.gap){
                out[2*i]=opt;
                out[2*i+1]=constrained(i,B-c[i]);
            }else{
                double a=constrained(i,B);
                out[2*i]=a;
                if(a<opt-eps)out[2*i+1]=std::max(0.,opt-v[i]);
                else out[2*i+1]=constrained(i,B-c[i]);
            }
        }
    }

    void divide(int l,int r,const double* original,Table &scratch,int nest){
        if(l+1==r){
            out[2*l]=original[B];out[2*l+1]=c[l]>B?-1.:original[B-c[l]];
            return;
        }
        int k=(l+r)/2;
        double *next=scratch.data()+nest*(B+1);
        std::copy(original,original+B+1,next);
        for(int i=k;i<r;++i)add(next,B,i);
        divide(l,k,next,scratch,nest+1);
        std::copy(original,original+B+1,next);
        for(int i=l;i<k;++i)add(next,B,i);
        divide(k,r,next,scratch,nest+1);
    }
    void recursive(){
        int depth=0;
        while((1LL<<depth)<m)++depth;
        space=(B+1LL)*(depth+1);
        if(space>50000000LL)throw std::invalid_argument("Excessive workspace");
        Table all(B+1,0.),scratch(depth*(B+1),0.);
        for(int i=m;i<n;++i)add(all.data(),B,i);
        divide(0,m,all.data(),scratch,0);
    }

    void duplex(int top,double offset,Table& tail,int sy,bool block){
        int stride=top+1;
        int width=block?int(std::ceil(std::sqrt(double(m)))):m;
        int parts=(m+width-1)/width;
        int stored=parts-1;
        space=(width+stored+1LL)*stride;
        if(space>50000000LL)throw std::invalid_argument("Excessive workspace");
        Table prefix(width*stride,0.),keep(stored*stride,0.);
        std::vector<int> total(m+1,0);
        for(int i=0;i<m;++i)total[i+1]=std::min(top,total[i]+(c[i]<=top?c[i]:0));
        if(parts>1){
            for(int r=0;r<stored;++r){
                double* ptr=keep.data()+r*stride;
                if(r)std::copy(ptr-stride,ptr,ptr);
                for(int i=r*width;i<(r+1)*width;++i)add(ptr,top,i);
            }
        }
        for(int r=parts-1;r>=0;--r){
            int left=r*width,stop=std::min(m,left+width);
            if(r)std::copy(keep.begin()+(r-1)*stride,keep.begin()+r*stride,prefix.begin());
            else if(parts>1)std::fill(prefix.begin(),prefix.begin()+stride,0.);
            for(int i=left+1;i<stop;++i){
                double* ptr=prefix.data()+(i-left)*stride;
                std::copy(ptr-stride,ptr,ptr);add(ptr,top,i-1);
            }
            for(int i=stop-1;i>=left;--i){
                const double* initial=prefix.data()+(i-left)*stride;
                out[2*i]=offset+join(initial,tail.data(),top,total[i],sy);
                if(c[i]>B)out[2*i+1]=-1.;
                else if(c[i]==B)out[2*i+1]=0.;
                else{
                    if(c[i]>top)throw std::runtime_error("Inconsistent common reduction");
                    out[2*i+1]=offset+join(initial,tail.data(),top-c[i],total[i],sy);
                }
                if(i && c[i]<=top){
                    add(tail.data(),top,i);
                    sy=std::min(top,sy+c[i]);
                }
            }
        }
    }
    void dominance(bool block, bool split=false, bool lower=true){
        std::vector<int> rank;
        for(int j=m;j<n;++j)if(c[j]<=B && v[j]>0.)rank.push_back(j);
        std::sort(rank.begin(),rank.end(),[&](int i,int j){
            return v[i]>v[j] || (v[i]==v[j] && (c[i]<c[j] || (c[i]==c[j] && i<j)));
        });
        Table tail(B+1,0.);
        std::vector<int> prefix(B+1,0);
        int sy=0;
        for(int i:rank){
            int earlier=0;
            for(int x=c[i];x>0;x-=x&-x){earlier+=prefix[x];++scans;}
            if(earlier+c[i]<=B){
                add(tail.data(),B,i,lower?earlier:0);++active;
                sy=std::min(B,sy+c[i]);
            }
            for(int x=c[i];x<=B;x+=x&-x){prefix[x]=std::min(B,prefix[x]+c[i]);++scans;}
        }
        if(split){
            int depth=0;
            while((1LL<<depth)<m)++depth;
            space=(B+1LL)*(depth+1);
            if(space>50000000LL)throw std::invalid_argument("Excessive workspace");
            Table scratch(depth*(B+1),0.);
            divide(0,m,tail.data(),scratch,0);
        }else duplex(B,0.,tail,sy,block);
    }

    void common(bool reduce,bool refine,bool block){
        int top=B;
        double offset=0;
        std::vector<int> rest;
        if(reduce){
            sort_density();
            double min_price=1.e40,max_price=0,max_gap=0;
            std::vector<Line> lines;
            for(int k=0;k<m;++k){
                for(int b:{B,B-c[k]})if(b>0){
                    Line line=bound(k,b);
                    lines.push_back(line);
                    min_price=std::min(min_price,line.price);
                    max_price=std::max(max_price,line.price);
                    max_gap=std::max(max_gap,line.gap);
                }
            }
            for(int i=m;i<n;++i){
                if(c[i]>B || v[i]<=0.)continue;
                bool drop=v[i]-min_price*c[i]<-max_gap;
                bool take=v[i]-max_price*c[i]>max_gap;
                ++scans;
                if(!drop && !take && refine){
                    drop=take=true;
                    for(auto line:lines){
                        ++scans;
                        const double r=v[i]-line.price*c[i];
                        if(r>=-line.gap)drop=false;
                        if(r<=line.gap)take=false;
                        if(!take && !drop)break;
                    }
                }
                if(take){
                    top-=c[i];offset+=v[i];++required;
                }else if(!drop)rest.push_back(i);
            }
        }else for(int i=m;i<n;++i)if(c[i]<=B && v[i]>0)rest.push_back(i);
        if(top<0)throw std::runtime_error("Negative shared capacity");
        Table tail(top+1,0.);
        int sy=0;
        for(int i:rest)if(c[i]<=top){
            add(tail.data(),top,i);
            ++active;sy=std::min(top,sy+c[i]);
        }
        duplex(top,offset,tail,sy,block);
    }
};
py::tuple run(const I& words,const D& gains,int cap,int count,int method){
    if(words.ndim()!=2 || gains.ndim()!=2 || !words.size() || words.shape(0)!=gains.shape(0) ||
       words.shape(1)!=gains.shape(1) || cap<1 || cap>100000 || count<1 || count>words.shape(1)
       || words.shape(1)>1000000 || method<0 || method>10)
        throw std::invalid_argument("Check inputs");
    int n=words.shape(0),d=words.shape(1);
    D result({n,count,2}),book({n,6});
    for(int q=0;q<n;q++){
        for(int j=0;j<d;++j)
            if(words.data(q)[j]<=0 || words.data(q)[j]>100000000 ||
               !std::isfinite(gains.data(q)[j]) || gains.data(q)[j]<0 || gains.data(q)[j]>1.e30)
                throw std::invalid_argument("Invalid data");
        Work x{words.data(q),gains.data(q),d,count,cap,result.mutable_data(q)};
        switch(method){
            case 0:x.recursive();break;
            case 1:x.separate();break;
            case 2:x.common(false,false,false);break;
            case 3:x.common(false,false,true);break;
            case 4:x.common(true,false,false);break;
            case 5:x.common(true,true,false);break;
            case 6:x.common(true,true,true);break;
            case 7:x.dominance(false);break;
            case 8:x.dominance(false,true);break;
            case 9:x.dominance(true);break;
            case 10:x.dominance(false,false,false);break;
        }
        auto z=book.mutable_data(q);
        z[0]=x.changes;z[1]=x.joins;z[2]=x.scans;z[3]=x.active;z[4]=x.required;z[5]=x.space;
    }
    return py::make_tuple(result,book);
}
}
PYBIND11_MODULE(_tolerance,m){m.def("run",&run);}
