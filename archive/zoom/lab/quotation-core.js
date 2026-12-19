/* Offline port of the trained 64-dimensional field in src/flow_model.py.
   The small compiler below is independent of the model. */
"use strict";
const Quotation = (() => {
  const N=64, f=Math.fround;
  const punct=/[\x21-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e\p{P}]/u;
  const space=/[\s\p{Zs}]/u, ignore=/[\p{C}\uFFFD]/u, accent=/\p{Mn}/u;
  const character=/[\p{L}\p{N}]/u, upper=/\p{Uppercase}/u;
  const han=/[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\u{20000}-\u{2A6DF}\u{2A700}-\u{2B73F}\u{2B740}-\u{2B81F}\u{2B820}-\u{2CEAF}\u{2F800}-\u{2FA1F}]/u;

  function tokenize(text, vocab) {
    // All coordinates address the exact UTF-16 source for String.slice.
    // Normalize individual characters, retaining the original boundaries.
    const all=[];
    let word=[], offset=0;
    function flush(){
      if(!word.length) return;
      const group=[];
      for(let i=0;i<word.length;){
        let j=word.length, id;
        if(j<=100) for(;j>i;j--){
          const piece=(i ? "##" : "")+word.slice(i,j).map(a=>a[0]).join("");
          if(vocab.has(piece)){id=vocab.get(piece);break;}
        }
        if(id===undefined){
          group.length=0;
          group.push({id:100,start:word[0][1],end:word.at(-1)[2],flags:word[0][3]});
          break;
        }
        group.push({id,start:word[i][1],end:word[j-1][2],flags:word[i][3]});
        i=j;
      }
      all.push(...group);
      word=[];
    }
    let previous="";
    for(const c of text){
      const start=offset;
      offset+=c.length;
      const flags=3+(upper.test(c)?1:0)+(/[\p{Nd}²³¹]/u.test(c)?2:0)+(character.test(previous)?4:0);
      previous=c;
      if(space.test(c)){flush();continue;}
      if(ignore.test(c)) continue;
      const single=punct.test(c)||han.test(c);
      if(single) flush();
      for(const u of c.toLowerCase().normalize("NFD")){
        if(!accent.test(u)) word.push([u,start,offset,flags]);
      }
      if(single) flush();
    }
    flush();
    return all;
  }

  function pack(title,source,vocab) {
    if(!title.trim()||!source.trim()) throw Error("Enter a title and a sentence.");
    if(/\[(?:UNK|PAD|SEP|MASK|CLS)\]/.test(title+source)) throw Error("Remove reserved model tags.");
    const subject=tokenize(title,vocab), tokens=tokenize(source,vocab);
    if(!subject.length||!tokens.length) throw Error("Use at least one word in each field.");
    if(subject.length>40) throw Error("Shorten the title to 40 model tokens or fewer.");
    const first=subject.length+2;
    if(first+tokens.length+1>512) throw Error("Shorten the sentence. Title and text may use up to 509 model tokens together.");
    for(let i=1;i<tokens.length;i++)
      if(tokens[i-1].end>tokens[i].start) throw Error("Overlapping character boundaries. Try another spelling.");
    return {title,source,first,tokens,ids:[101,...subject.map(t=>t.id),102,...tokens.map(t=>t.id),102],
            flags:[...new Array(first).fill(1),...tokens.map(t=>t.flags),2],
            unknowns:[...tokens,...subject].filter(t=>t.id===100).length};
  }

  function fromBase64(encoded) {
    const bytes=atob(encoded);
    const data=new Uint8Array(bytes.length);
    for(let i=0;i<bytes.length;i++) data[i]=bytes.charCodeAt(i);
    if(new Uint8Array(new Uint16Array([1]).buffer)[0]!==1){
      const v=new DataView(data.buffer);
      for(let i=0;i<bytes.length;i+=4) v.setUint32(i,v.getUint32(i,true),false);
    }
    return new Float32Array(data.buffer);
  }

  function unpack(record) {
    const flat=fromBase64(record.data), dict=Object.create(null);
    let at=0;
    for(const [name,n] of record.parts){
      dict[name]=flat.subarray(at,at+n);
      at+=n;
    }
    if(flat.length!==at||record.words.length!==30522||dict.emb.length!==N*30522)
      throw Error("Incomplete local model.");
    const vocab=new Map(record.words.map((s,i)=>[s,i]));
    return {weights:dict,vocab,roles:record.roles,cut:record.cut};
  }

  function norm(x,y,n,g,b){
    for(let i=0;i<n;i++){
      const off=i*N;
      let u=0,v=0;
      for(let j=off;j<off+N;j++) u+=x[j];
      u/=N;
      for(let j=off;j<off+N;j++) v+=(x[j]-u)*(x[j]-u);
      const k=1/Math.sqrt(v/N+1e-5);
      for(let j=0;j<N;j++) y[off+j]=(x[off+j]-u)*k*g[j]+b[j];
    }
  }

  function dense(x,y,n,w,b,skip=false) {
    const m=b.length;
    for(let i=0;i<n;i++){
      const off=i*N;
      for(let j=0;j<m;j++){
        let s=b[j];
        const start=j*N;
        for(let k=0;k<N;k++) s+=x[off+k]*w[start+k];
        y[i*m+j]=(skip ? y[i*m+j] : 0)+f(s);
      }
    }
  }

  function gelu(x) {
    // Normal CDF via the Abramowitz and Stegun 26.2.17 polynomial.
    const t=1/(1+0.2316419*Math.abs(x));
    const a=0.3989422804014327*Math.exp(-0.5*x*x)*t*
      (0.31938153+t*(-0.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));
    return x*(x>=0 ? 1-a : a);
  }

  function retention(p,steps){
    if(steps===0) return f(1/(1+Math.exp(-p)));
    const rate=Math.max(0,-p)+Math.log1p(Math.exp(-Math.abs(p)));
    return f(Math.exp(-steps*Math.log1p(rate/steps)));
  }

  function write(model,input,steps=0){
    if(!Number.isInteger(steps)||steps<0||steps>1048576) throw Error("Invalid resolution.");
    const w=model.weights,n=input.ids.length,m=model.roles.length*2;
    const x=new Float32Array(n*N),y=new Float32Array(n*N),g=new Float32Array(2*n*N);
    const raw=new Float32Array(n*m);
    for(let i=0;i<n;i++){
      const origin=N*input.ids[i],flag=N*input.flags[i];
      for(let j=0;j<N;j++){
        const a=i*N+j;
        x[a]=f(w.emb[origin+j]+w.flag[flag+j])+w.position[a];
      }
    }
    for(let l=0;l<4;l++){
      const a="b"+l+".";
      norm(x,y,n,w[a+"norm.weight"],w[a+"norm.bias"]);
      dense(y,g,n,w[a+"rates.weight"],w[a+"rates.bias"]);
      for(let j=0;j<N;j++){
        let last=0;
        for(let t=0;t<n;t++){
          const i=j<N/2 ? t : n-t-1;
          const p=i*N*2+j;
          const keep=retention(g[p+N],steps);
          last=f(keep*last+f(1-keep)*g[p]);
          y[i*N+j]=gelu(last);
        }
      }
      dense(y,x,n,w[a+"mix.weight"],w[a+"mix.bias"],true);
    }
    norm(x,y,n,w["norm.weight"],w["norm.bias"]);
    dense(y,raw,n,w["out.weight"],w["out.bias"]);
    return model.roles.map((name,j)=>{
      const values=[];
      for(let i=input.first;i<n-1;i++){
        for(const k of [2*j,2*j+1]) values.push(f(raw[i*m+k]-raw[k]));
      }
      return {name,...compile(values)};
    });
  }

  // The upper neighbor of an inexact threshold, so a strict test against a
  // binary64 price cannot reverse at the boundary. Inputs are binary32.
  const dv=new DataView(new ArrayBuffer(8));
  function sum(x,y){
    if(Math.abs(x)<Math.abs(y)) [x,y]=[y,x];
    const s=x+y;
    if(y-(s-x)<=0) return s;
    if(s===0) return Number.MIN_VALUE;
    dv.setFloat64(0,s);
    dv.setBigUint64(0,dv.getBigUint64(0)+(s<0?-1n:1n));
    return dv.getFloat64(0);
  }

  function compile(w){
    if(!w.length||w.length%2||!w.every(Number.isFinite)) throw Error("Invalid event scores.");
    const stack=[], rate=[], mate=[], retained=[];
    function pair(){
      const j=stack.pop(),i=stack.pop();
      rate[i]=rate[j]=sum(w[i],w[j]);
      mate[i]=j;mate[j]=i;
    }
    for(let j=0;j<w.length;j++){
      while(stack.length>1&&w[stack[stack.length-2]]<w[j]) pair();
      stack.push(j);
    }
    while(stack.length) pair();
    let top=null;
    for(let j=0;j<w.length;j++){
      if(j<mate[j]){
        stack.push(top);
        top=top&&top.level===rate[j] ? top.prev :
          {level:rate[j],base:top ? top.base : rate[j],prev:top};
      } else top=stack.pop();
      if(!(j%2)) retained.push(top ? top.base : null);
    }
    const maximum=Math.max(...rate);
    return {w,rate,mate,retained,maximum};
  }

  function select(field,price){
    if(!Number.isFinite(price)) throw Error("Invalid price.");
    const pairs=[],active=new Uint8Array(field.rate.length/2);
    let start=null;
    for(let j=0;j<field.rate.length;j++){
      if(field.rate[j]<=price) continue;
      if(j%2){
        if(start===null) throw Error("Invalid closing.");
        const end=(j+1)/2;
        pairs.push([start,end]);active.fill(1,start,end);start=null;
      } else {
        if(start!==null) throw Error("Invalid opening.");
        start=j/2;
      }
    }
    if(start!==null) throw Error("Unclosed quotation.");
    const held=field.retained.map((t,i)=>!active[i]&&t!==null&&t>price);
    return {pairs,active,held};
  }

  function ticks(x){
    // Exact integer units of the smallest subnormal binary64 number.
    if(!Number.isFinite(x)) throw Error("The control needs finite numbers.");
    dv.setFloat64(0,Math.abs(x));
    const raw=dv.getBigUint64(0), e=raw>>52n, m=raw&((1n<<52n)-1n);
    const units=e ? ((1n<<52n)+m)<<(e-1n) : m;
    return x<0 ? -units : units;
  }

  function reference(w,price){
    // Full maximum recursion in exact arithmetic, independent of the thresholds.
    let a=0n, b=null, u=null, v=null;
    const p=ticks(price);
    for(let j=0;j<w.length;j+=2){
      const start=a+ticks(w[j])-p;
      if(b===null||start>b){b=start;v=[j,u];}
      const end=b+ticks(w[j+1]);
      if(end>a){a=end;u=[j+1,v];}
    }
    const pairs=[];
    while(u){
      const hi=(u[0]+1)/2;
      u=u[1];pairs.push([u[0]/2,hi]);u=u[1];
    }
    return {pairs:pairs.reverse()};
  }

  function calibrated(field,cut) {
    if(field.maximum<=cut) return [];
    const answer=select(field,0).pairs;
    if(answer.length) return answer;
    const i=field.rate.indexOf(field.maximum);
    return [[i/2,(field.rate.indexOf(field.maximum,i+1)+1)/2]];
  }

  function text(input,pairs) {
    return pairs.map(([a,b])=>input.source.slice(input.tokens[a].start,input.tokens[b-1].end));
  }

  return {unpack,tokenize,pack,write,compile,reference,select,calibrated,text,sum,retention};
})();
if(typeof module!=="undefined"&&module.exports) module.exports=Quotation;
