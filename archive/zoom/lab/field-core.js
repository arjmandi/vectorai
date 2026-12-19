/* Offline numerical reader. All inputs are local. Each case has 32 positive
   candidate masses and a final outside option. See THEORY.md sections 220,
   228, 353 and the independent count-tree implementation in review_gradient.cpp. */
"use strict";
globalThis.VectorField = (() => {
  const size=32, freq=16, entries=n=>Array.from({length:n},(_,i)=>i);
  const ids=entries(size), sum=a=>a.reduce((x,y)=>x+y,0);
  const zeros=n=>new Float64Array(n);
  const check=(v,s)=>{ if (!v) throw new RangeError(s); };
  const theta=ids.map(i=>Math.PI*(i+0.5)/size);
  const points=theta.map(x=>0.5*(1+Math.cos(x)));
  const cosine=ids.map(k=>theta.map(x=>Math.cos(k*x)*(k?2:1)/size));
  const map2=(a,b,f)=>a.map((v,i)=>f(v,b[i]));
  function validate(p) {
    check(p.length===size+1&&p.every(x=>Number.isFinite(x)&&x>=0)&&
      Math.abs(sum(p)-1)<1e-10,"Expected 32 probabilities and an outside option");
  }
  function adjust(p,j,bits) {
    // Change the odds of site j relative to other in-list sites only.
    validate(p);
    check(Number.isInteger(j)&&j>=0&&j<size&&bits>=-4&&bits<=4,"Invalid adjustment");
    const a=Array.from(p);
    if (!bits) return a;
    const total=sum(a.slice(0,size));
    a[j]*=2**bits;
    const modified=sum(a.slice(0,size));
    if (modified>0) for (const i of ids) a[i]*=total/modified;
    validate(a);
    return a;
  }
  function predict(weights,p) {
    validate(p);
    const sigmoid=x=>1/(1+Math.exp(-x)), silu=x=>x*sigmoid(x);
    function layer(key,input,activate=silu) {
      const w=weights[key+".weight"], b=weights[key+".bias"];
      return w.map((row,j)=>{
        let v=b[j];
        for(let i=0;i<row.length;i++) v+=row[i]*input[i];
        return Math.fround(activate(Math.fround(v)));
      });
    }
    const mass=p.slice(0,size), total=sum(mass)||1;
    const q=mass.map(x=>x/total), log=q.map(x=>Math.log(Math.max(x,1e-16)));
    const ref=log.slice().sort((x,y)=>y-x);
    const entry=x=>Math.fround((x+Math.log(size))/8);
    const context=layer("context",ref.map(entry));
    const g=ids.map(i=>{
      const gaps=[0,1,2,4,9,15,31].map(j=>Math.fround((log[i]-ref[j])/6));
      const local=[entry(log[i]),Math.fround(Math.sqrt(q[i])),...gaps,...context];
      const h=layer("second",layer("first",local));
      return layer("head",h,sigmoid).map(x=>x*mass[i]);
    });
    const z=g.map(row=>{
      let running=0;
      return [0,...row.map(x=>(running+=x)/size)];
    });
    return {g,z,read:bernstein,basis:bernsteinBasis};
  }
  function bernsteinBasis(n,t) {
    check(t>=0&&t<=1,"t outside [0,1]");
    const out=zeros(n+1);
    // Evaluate from the near endpoint. The largest degree used here is 32.
    let x=Math.min(t,1-t), u=(1-x)**n;
    for(let i=0;i<=n;i++) {
      out[t<=0.5?i:n-i]=u;
      u*=x/(1-x)*(n-i)/(i+1);
    }
    return out;
  }
  function bernstein(a,t) {
    return dot(a,bernsteinBasis(a.length-1,t));
  }
  function dot(a,b) { let x=0; for(let i=0;i<a.length;i++) x+=a[i]*b[i]; return x; }
  function chebBasis(n,t) {
    const x=2*t-1, out=zeros(n+1);
    out[0]=1; out[1]=x;
    for(let i=2;i<=n;i++) out[i]=2*x*out[i-1]-out[i-2];
    return out;
  }
  function cheb(a,t) {
    let v=0,u=0;
    const x=2*t-1;
    for(let j=a.length-1;j>0;j--) { const w=v; v=a[j]+2*x*v-u; u=w; }
    return a[0]+x*v-u;
  }
  function primitive(a) {
    // Antiderivative in x=2t-1, anchored at t=0.
    const z=zeros(a.length+1);
    z[1]=a[0]/2; z[2]=a[1]/8;
    for(let j=2;j<a.length;j++) {
      z[j+1]+=a[j]/(4*(j+1));
      z[j-1]-=a[j]/(4*(j-1));
    }
    z[0]=-cheb(z,0);
    return z;
  }
  function divide(x,y,X,Y) {
    const norm=X*X+Y*Y;
    return [(x*X+y*Y)/norm,(y*X-x*Y)/norm];
  }
  function solver({a,b,d}) {
    // All possible ranks are 0..32. The 33-point transform is odd, so
    // no Bernoulli generating function has a zero at a transform root.
    check(a.length===b.length&&a.length&&a.every(x=>x>0)&&b.every(x=>x>=0)&&
      Math.abs(sum(a)-1)<1e-11&&Math.abs(sum(b)-1)<1e-11,"Invalid response law");
    check(d.length===10&&d.every((x,i)=>x>=0&&(!i||d[i-1]>=x)),"Invalid discounts");
    const count=size+1;
    const atoms=a.map((m,i)=>({ratio:b[i]/m,m,skip:false}));
    atoms.push({ratio:1,m:0,skip:true});
    atoms.sort((u,v)=>u.ratio-v.ratio);
    const z=entries(freq).map(h=>{
      const angle=2*Math.PI*(h+1)/count;
      const start=d.reduce(([x,y],v,j)=>{
        const phi=(size-j)*angle;
        return [x+2*v*Math.cos(phi)/count,y+2*v*Math.sin(phi)/count];
      },[0,0]);
      return [Math.cos(angle)-1,Math.sin(angle),...start];
    });
    const tables=points.map(t=>{
      let free=0, paid=0;
      const table=Array(atoms.length);
      for(let j=atoms.length-1;j>=0;j--) {
        const {m,skip}=atoms[j];
        const high=t*paid+(1-t)*free;
        const jump=skip?-1:m, base=skip?paid:free;
        paid+=m;
        if(skip) free=1;
        const low=t*paid+(1-t)*free;
        const terms=zeros(freq*4);
        for(let h=0;h<freq;h++) {
          const [x,y]=z[h];
          const ax=1+high*x, ay=high*y, bx=1+low*x, by=low*y;
          const [rx,ry]=divide(ax,ay,bx,by);
          const [jx,jy]=divide(jump*(1+base*x),jump*base*y,ax*bx-ay*by,ax*by+ay*bx);
          terms.set([rx,ry,jx,-jy],4*h);
        }
        table[j]=terms;
      }
      return table;
    });
    function rates(events,table) {
      const g=zeros(size), X=zeros(freq), Y=zeros(freq), sx=zeros(freq), sy=zeros(freq);
      for(let i=0;i<freq;i++) {X[i]=z[i][2];Y[i]=z[i][3];}
      let last=0;
      // The zero frequency integrates to zero for the strictly positive law.
      // Accumulate the common integral only at the events of its own site.
      for(const event of events) {
        const width=event.value-last, u=table[event.id];
        last=event.value;
        let contribution=0;
        for(let i=0;i<freq;i++) {
          const k=4*i, x=X[i], y=Y[i];
          sx[i]+=width*x; sy[i]+=width*y;
          X[i]=x*u[k]-y*u[k+1]; Y[i]=x*u[k+1]+y*u[k];
          contribution+=sx[i]*u[k+2]+sy[i]*u[k+3];
        }
        g[event.site]+=contribution;
      }
      return g;
    }
    return function draw(p) {
      validate(p);
      const events=[];
      for(const i of ids) atoms.forEach((v,j)=>events.push({value:p[i]*v.ratio,id:j,site:i}));
      events.sort((x,y)=>(x.value-y.value)||(x.id-y.id));
      const samples=tables.map(t=>rates(events,t));
      const g=ids.map(i=>{
        const values=samples.map(v=>v[i]);
        return cosine.map(c=>dot(c,values));
      });
      return {g,z:g.map(primitive),read:cheb,basis:chebBasis};
    };
  }
  function integrate(field,n,mid=false) {
    check(Number.isInteger(n)&&n>=1&&n<=65536,"Invalid interval count");
    // All 32 posts share one basis vector at a given t.
    const weights=zeros(size);
    for(let i=0;i<n;i++) {
      const b=field.basis(size-1,(i+(mid?0.5:0))/n);
      for(let j=0;j<size;j++) weights[j]+=b[j]/n;
    }
    return field.g.map(row=>dot(row,weights));
  }
  function path(field,j,n,mid=false) {
    check(Number.isInteger(n)&&n>=1&&n<=65536,"Invalid interval count");
    const z=zeros(n+1);
    for(let i=0;i<n;i++) z[i+1]=z[i]+field.read(field.g[j],(i+(mid?0.5:0))/n)/n;
    return z;
  }
  function ranking(scores,fees) {
    const priority=map2(scores,fees,(s,f)=>s/Math.sqrt(f));
    return ids.slice().sort((x,y)=>(priority[y]-priority[x])||(x-y));
  }
  function endpoints(field) {return field.z.map(x=>field.read(x,1));}
  return {adjust,predict,solver,integrate,path,ranking,endpoints};
})();
