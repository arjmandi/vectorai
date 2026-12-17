// Use the original distance solver verbatim. Only mode 3 is required here.
// Compiling this as a separate extension leaves the earlier reference untouched.
#include "gather.cpp"

namespace fir {
A<float> field(const A<float>& scores,const A<float>& gate,const A<int>& shapes) {
    need(scores.ndim()==3 && gate.ndim()==2 && shapes.ndim()==2 &&
         scores.shape(0)==gate.shape(0) && scores.shape(0)==shapes.shape(0) &&
         scores.shape(1)==gate.shape(1) && shapes.shape(1)==4 &&
         scores.shape(0)>0 && scores.shape(0)<100000);
    const int count=int(scores.shape(0));
    A<float> result({count,TOTAL});
    auto a=scores.unchecked<3>();
    auto b=gate.unchecked<2>();
    auto use=shapes.unchecked<2>();
    auto target=result.mutable_data();
    {
        py::gil_scoped_release release;
        Vec w,p,sum,out(TOTAL);
        for(int k=0;k<count;++k) {
            int h=use(k,0),n=use(k,1),first=use(k,2),end=use(k,3);
            need(n>=1 && n<=384 && h>=1 && h<=384 && n<=a.shape(2) &&
              h<=a.shape(1) && first>=0 && first<end && end<=n);
            w.resize(h);
            p.resize(n*h);
            sum.assign(n,0.);
            out.assign(TOTAL,0.);
            double z=0.,max_gate=0.;
            for(int j=0;j<h;++j) {
                w[j]=b(k,j);
                need(w[j]>0. && w[j]<=2.);
                max_gate=std::max(max_gate,w[j]);
                z+=w[j];
            }
            out[3]=1.01;
            out[4]=-1.01;
            for(int j=0;j<h;++j) {
                w[j]/=z;
                double top=a(k,j,0);
                for(int t=0;t<n;++t) {
                    const double v=a(k,j,t);
                    need(v>=-1.0001 && v<=1.0001);
                    if(v>top) top=v;
                }
                double* row=p.data()+j*n;
                double norm=0.,total=0.;
                for(int t=0;t<n;++t) {
                    row[t]=std::exp(24.*(a(k,j,t)-top));
                    norm+=row[t];
                }
                for(int t=0;t<n;++t) {
                    row[t]*=w[j]/norm;
                    sum[t]+=row[t];
                    total+=row[t]*a(k,j,t);
                }
                out[0]+=7.*b(k,j)*top;
                out[1]+=top/h;
                out[2]+=w[j]*top;
                out[3]=std::min(out[3],top);
                out[4]=std::max(out[4],top);
                out[5]+=w[j]*top*top;
                out[6]+=w[j]/norm;
                out[7]+=total;
                out[8]+=w[j]*std::log(norm)+24.*(w[j]*top-total);
                out[9]+=w[j]*w[j];
            }
            out[5]=std::sqrt(std::max(0.,out[5]-out[2]*out[2]));
            out[10]=z/h;
            out[11]=max_gate;
            for(int l=0;l<LEVELS;++l)
                joint(n,h,first,end,scale[l],false,p,w,sum,out.data()+BASE+GROUP*(2*LEVELS+l));
            for(int t=0;t<TOTAL;++t) target[k*TOTAL+t]=static_cast<float>(out[t]);
        }
    }
    return result;
}
}
PYBIND11_MODULE(_fir,m) {
    m.def("field",&fir::field);
}
