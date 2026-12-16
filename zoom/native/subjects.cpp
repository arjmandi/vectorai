// Online, nonnegative polynomial arithmetic for a fixed-size subset prior.
// Elementary polynomials with one variable removed are evaluated by splitting
// the list, avoiding subtraction of nearly equal probabilities.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using In = py::array_t<double, py::array::c_style | py::array::forcecast>;
using D = py::array_t<double>;
using Vec = std::vector<double>;

struct Series {
    int n, m, stride;
    Vec a, b, u, v;
    Series(int n, int m) : n(n), m(m), stride(m + 1), a((n+1)*stride),
                          b(a.size()), u(a.size()), v(a.size()) {
        a[0] = b[n*stride] = 1.;
    }

    // Differentiate the product once in the direction w*p when p is non-null.
    void expand(const Vec& w, const double* p) {
        for(int i=0; i<n; ++i) {
            int k = i*stride;
            a[k+stride] = 1.;
            for(int j=1; j<=m; ++j)
                a[k+j+stride] = a[k+j] + w[i]*a[k+j-1];
            if(p) for(int j=1; j<=m; ++j)
                u[k+j+stride] = u[k+j] + w[i]*(u[k+j-1]+p[i]*a[k+j-1]);
        }
        for(int i=n-1; i>=0; --i) {
            int k = (i+1)*stride;
            b[k-stride] = 1.;
            for(int j=1; j<=m; ++j)
                b[k+j-stride] = b[k+j] + w[i]*b[k+j-1];
            if(p) for(int j=1; j<=m; ++j)
                v[k+j-stride] = v[k+j] + w[i]*(v[k+j-1]+p[i]*b[k+j-1]);
        }
    }

    double logit(double mu) const {
        return std::log(mu)-std::log1p(-mu);
    }

    // Conditional moments under an unnormalised product-weighted law.
    void inclusion(const Vec& w, double* out, const double* p = nullptr,
                   double noise = 1., double redraw = 0.) {
        expand(w,p);
        const double coeff = (1.-noise)*n/m;
        for(int i=0; i<n; ++i) {
            int l = i*stride, r=l+stride;
            double e=0., z=0., s=0., t=0.;
            for(int j=0; j<m; ++j) {
                int k=r+m-1-j;
                double left = a[l+j];
                e += left*b[k];
                z += left*b[k+1];
                if(p) {
                    s += u[l+j]*b[k]+left*v[k];
                    t += u[l+j]*b[k+1]+left*v[k+1];
                }
            }
            z += a[l+m];
            if(p) {
                t += u[l+m];
                z = noise*z + coeff*t;
                e = (noise+coeff*p[i])*e+coeff*s;
            }
            double included = w[i]*e;
            if(!(included>0. && z>0. && std::isfinite(included+z)))
                throw std::runtime_error("Degenerate elementary symmetric coefficient");
            out[i] = (1.-redraw)*(included/(included+z)) + redraw*(double(m)/n);
            if(!(out[i]>0. && out[i]<1.))
                throw std::runtime_error("Boundary marginal");
        }
    }

    int project(Vec& w, double* mu, const double* y, bool single, double tol) {
        if(n==2 || m==1) {
            // m=1 admits a closed form. Still run the specified single step
            // when only the approximate comparison was requested.
            if(!single) {
                std::copy(y,y+n,w.begin());
                inclusion(w,mu);
                return 1;
            }
        }
        Vec point(n);
        for(int i=0;i<n;++i) point[i]=logit(y[i]);
        for(int step=1; step<=4096; ++step) {
            double peak=0.;
            for(int i=0; i<n; ++i) {
                w[i] *= std::exp(point[i]-logit(mu[i]));
                peak=std::max(peak,w[i]);
            }
            for(double& x:w) x/=peak;
            inclusion(w,mu);
            if(single) return step;
            double err=0.;
            for(int i=0;i<n;++i) err=std::max(err,std::abs(mu[i]-y[i]));
            if(err<=tol) return step;
        }
        throw std::runtime_error("Marginals did not converge");
    }
};

py::tuple run(const In& raw, int m, double noise, double redraw, bool single, double tol) {
    if(raw.ndim()!=2 || raw.shape(0)<1 || raw.shape(1)<2 ||
       raw.shape(1)>65536 || m<1 || m>=raw.shape(1) || m>16 ||
       !(noise>0. && noise<=1. && redraw>0. && redraw<=1.) ||
       !(tol>=1.e-14 && tol<=1.e-5) || raw.shape(0)>1000000)
        throw std::invalid_argument("Check history parameters");
    const int count=raw.shape(0), n=raw.shape(1);
    D mu({count+1,n}), state({count+1,n}), target({count,n});
    py::array_t<int> iterations(count);
    double *u=mu.mutable_data(), *w=state.mutable_data(), *y=target.mutable_data();
    int* it=iterations.mutable_data();
    Vec prob(n,1.);
    Series panel(n,m);
    const double* p=raw.data();
    std::fill(u,u+n,double(m)/n);
    std::fill(w,w+n,1.);
    for(int q=0; q<count; ++q, p+=n, y+=n, w+=n, u+=n) {
        double mass=0.;
        for(int i=0;i<n;++i) {
            if(!(p[i]>=0. && std::isfinite(p[i])))
                throw std::invalid_argument("Check proposed probabilities");
            mass+=p[i];
        }
        if(std::abs(mass-1.)>1.e-10) throw std::invalid_argument("Unnormalised proposal");
        panel.inclusion(prob,y,p,noise,redraw);
        std::copy(u,u+n,u+n);
        it[q]=panel.project(prob,u+n,y,single,tol);
        std::copy(prob.begin(),prob.end(),w+n);
    }
    return py::make_tuple(mu,state,target,iterations);
}
} // namespace

PYBIND11_MODULE(_subjects,m) {
    m.def("run",&run);
}
