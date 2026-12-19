"use strict";
(() => {
  const $=id=>document.getElementById(id);
  const api=globalThis.VectorField, data=JSON.parse($("data").textContent);
  const exact=api.solver(data.law);
  const ids=Array.from({length:32},(_,i)=>i);
  const format=n=>Number(n).toLocaleString("en-US");
  const show=x=>(1000*x).toFixed(4);
  const pct=x=>(100*x).toFixed(2)+"%";
  const delta=(x,y)=>Math.abs(x-y)<0.00000005?"<0.0001":show(Math.abs(x-y));
  const checked=id=>$(id).querySelector("input:checked").value;
  const times=n=>Array.from({length:n+1},(_,i)=>i/n);
  const sample=times(256);
  const soft=value=>Number(value.toFixed(2));
  function option(x,i){return new Option(x,String(i));}
  function text(id,x) {$(id).textContent=x;}
  function remap(sel,items,index) {
    $(sel).replaceChildren(...items); $(sel).value=String(index);
  }
  remap("scenario",data.cases.map((u,j)=>option(u.label,j)),0);
  let mode="trajectory",state,left=55,width=400,frame=0;
  let inputKey="",solutionKey="";
  function reset() {
    const c=data.cases[+$("scenario").value];
    $("odds").value="0"; $("depth").value="650"; $("steps").value=c.index===219?"0":"2";
    $("engine").querySelector("input[value=ai]").checked=true;
    $("method").querySelector("input[value=left]").checked=true;
    mode="trajectory";
    remap("site",ids.map(i=>option("Post "+(i+1)+" · "+c.fee[i]+" tokens",i)),c.site);
    remap("compare",ids.map(i=>option("Post "+(i+1)+" · "+c.fee[i]+" tokens",i)),c.other);
    text("origin",c.name);
    const paid=ids.filter(i=>c.paid[i]);
    const cost=paid.reduce((s,j)=>s+c.fee[j],0);
    text("receipt","For the original probabilities, the full-precision rule bought "+paid.length+
      " reviews costing "+format(cost)+" input tokens. It chose posts "+paid.map(i=>i+1).join(", ")+".");
    refresh();
  }
  function calculate() {
    const c=data.cases[+$("scenario").value], a=+$("site").value;
    if(+$("compare").value===a) $("compare").value=String(a===c.other?c.site:c.other);
    for(const o of $("compare").options) o.disabled=+o.value===a;
    const b=+$("compare").value, bits=+$("odds").value;
    const key=[c.index,a,bits].join("/");
    if(key!==inputKey){
      const p=api.adjust(c.p,a,bits), law=exact(p), net=api.predict(data.weights,p);
      const full=api.endpoints(law), ai=api.endpoints(net);
      state={c,a,p,law,net,full,ai};
      inputKey=key;
    }
    const n=2**(+$("steps").value),mid=checked("method")==="mid", neural=checked("engine")==="ai";
    const currentKey=[key,n,mid,neural].join("/");
    if(currentKey!==solutionKey) {
      const field=neural?state.net:state.law;
      const scores=api.integrate(field,n,mid);
      const path=api.path(field,a,n,mid);
      Object.assign(state,{neural,n,mid,field,scores,path});
      solutionKey=currentKey;
    }
    state.b=b;
    state.t=+$("depth").value/1000;
    state.factor=2**bits;
  }
  function interp(path,t){
    const u=t*(path.length-1), i=Math.floor(u);
    return i===path.length-1?path[i]:path[i]+(u-i)*(path[i+1]-path[i]);
  }
  function slope(f,i,t){return f.read(f.g[i],t);}
  function position(f,i,t){return f.read(f.z[i],t);}
  function switches(f,i,j){
    const gap=t=>slope(f,i,t)-slope(f,j,t);
    const changes=[];
    let u=gap(0);
    for(let k=1;k<=256;k++){
      const v=gap(k/256);
      if(Math.sign(u)!==Math.sign(v)&&Math.max(Math.abs(u),Math.abs(v))>1e-12){
        let a=(k-1)/256, b=k/256;
        for(let l=0;l<25;l++){
          const mid=(a+b)/2;
          if(Math.sign(gap(mid))===Math.sign(u)) a=mid; else b=mid;
        }
        changes.push((a+b)/2);
      }
      u=v;
    }
    return changes;
  }
  function crossingText(f,i,j) {
    const hits=switches(f,i,j);
    return hits.length?("near "+hits.map(t=>(t*100).toFixed(1)+"%").join(", ")):"no switch detected";
  }
  function draw(){
    const {a,b,t,n,mid,law,net,field,path,neural}=state;
    const W=$("chart").clientWidth, H=$("chart").clientHeight, compact=W<480;
    if(W<100||H<100) return;
    const solution=mode==="trajectory", top=34, bottom=H-47, ht=bottom-top;
    left=compact?49:61; width=W-left-(compact?20:27);
    const X=x=>left+width*x;
    const A=x=>solution?position(law,a,x):slope(law,a,x);
    const B=x=>solution?position(net,a,x):slope(law,b,x);
    const C=x=>solution?interp(path,x):slope(net,a,x);
    const D=x=>slope(net,b,x);
    const data=sample.flatMap(x=>solution?[A(x),B(x),C(x)]:[A(x),B(x),C(x),D(x)]);
    const hi=Math.max(...data)*1000, lo=Math.min(...data)*1000;
    const padding=Math.max(0.055*(hi-lo),0.0005*hi,1e-8);
    let ymin=solution?0:Math.max(0,lo-padding),ymax=hi+padding;
    const order=10**Math.floor(Math.log10((ymax-ymin)/4));
    let dy=order*[1,1.5,2,2.5,3,4,5,6,8,10].find(u=>u*order>=(ymax-ymin)/5-1e-14);
    if(!Number.isFinite(dy)) dy=order*10;
    const precision=Math.min(5,Math.max(0,-Math.floor(Math.log10(dy)))+
      (Math.abs(dy/order-Math.round(dy/order))>0.05?1:0));
    const display=x=>x.toFixed(precision);
    const Y=y=>bottom-ht*(1000*y-ymin)/(ymax-ymin);
    const pieces=[];
    const el=s=>pieces.push(s);
    function line(x1,y1,x2,y2,cls="line") {
      el('<line class="'+cls+'" x1="'+soft(x1)+'" y1="'+soft(y1)+'" x2="'+soft(x2)+'" y2="'+soft(y2)+'"/>');
    }
    function label(x,y,s,anchor="middle",cls="") {
      el('<text x="'+soft(x)+'" y="'+soft(y)+'" text-anchor="'+anchor+'" class="'+cls+'">'+s+'</text>');
    }
    function curve(f,cls,grid=sample) {
      el('<polyline class="'+cls+'" points="'+grid.map(x=>soft(X(x))+","+soft(Y(f(x)))).join(" ")+'"/>');
    }
    function circle(x,y,color,r=3,edge="var(--sheet)") {
      el('<circle cx="'+soft(X(x))+'" cy="'+soft(Y(y))+'" r="'+r+'" fill="'+color+'" stroke="'+edge+'" stroke-width="1.25"/>');
    }
    el('<svg aria-hidden="true" viewBox="0 0 '+W+' '+H+'" xmlns="http://www.w3.org/2000/svg">');
    label(2,20,(solution?"Value":"Gain rate")+" · thousandths","start","axis");
    for(let v=Math.ceil((ymin-1e-11)/dy)*dy;v<ymax;v+=dy) {
      const y=Y(v/1000);
      line(left,y,X(1),y);
      label(left-8,y+4,display(v),"end");
    }
    const ticks=times(compact?4:5);
    for(const x of ticks) {
      line(X(x),top,X(x),bottom);
      label(X(x),bottom+18,Math.round(100*x)+"%");
    }
    label((left+X(1))/2,H-4,compact?"Rival inspection chance":"Chance each other post has been checked","middle","axis");
    if(solution) {
      const capacity=Math.max(1,Math.floor(width/24));
      const cols=n<=capacity?n*Math.floor(capacity/n):capacity, rows=Math.max(4,Math.floor(ht/30));
      let arrows="";
      for(let j=0;j<cols;j++) {
        const g=(j+0.5)/cols, idx=Math.min(n-1,Math.floor(g*n));
        const obs=(idx+(mid?0.5:0))/n;
        const slopeOnScreen=-slope(field,a,obs)*1000*ht/(width*(ymax-ymin));
        const len=Math.min(16,0.67*width/cols);
        const dx=len/Math.hypot(1,slopeOnScreen), dy=dx*slopeOnScreen;
        const off=k=>soft(k);
        for(let r=0;r<rows;r++) {
          const cx=X(g), cy=top+(r+0.5)*ht/rows;
          const px=cx+dx/2, py=cy+dy/2;
          arrows+="M"+off(cx-dx/2)+" "+off(cy-dy/2)+"L"+off(px)+" "+off(py)+
            "m"+off(-0.25*dx-0.15*dy)+" "+off(-0.25*dy+0.15*dx)+
            "L"+off(px)+" "+off(py)+"l"+off(-0.25*dx+0.15*dy)+" "+off(-0.25*dy-0.15*dx);
        }
      }
      el('<path class="arrows" d="'+arrows+'"/>');
      curve(A,"formula");
      if(neural) curve(B,"network");
      curve(C,"calc",times(Math.min(n,512)));
      for(const x of times(Math.min(n,16))) circle(x,C(x),"var(--blue)",2.8);
    } else {
      curve(A,"formula");
      curve(B,"network");
      for(const x of times(compact?12:21)) {
        circle(x,C(x),"var(--field)",3.1);
        circle(x,D(x),"var(--emphasis)",3.1);
      }
    }
    line(X(t),top,X(t),bottom,"pointer");
    circle(t,A(t),"var(--field)",4.3);
    if(!solution||neural) circle(t,B(t),"var(--emphasis)",4);
    if(solution) circle(t,C(t),"var(--blue)",4.1);
    el("</svg>");
    $("chart").innerHTML=pieces.join("");
    const description=solution?
      "Field slope "+show(slope(field,a,t))+" · Value here "+show(C(t))+" · Exact "+show(A(t)):
      "Post "+(a+1)+" · "+show(A(t))+" vs "+show(C(t))+"     /     Post "+(b+1)+" · "+show(B(t))+" vs "+show(D(t));
    text("atpoint",description);
    $("chart").setAttribute("aria-label",$("chart-name").textContent+". "+$("desc").textContent+" At "+(t*100).toFixed(1)+"%, "+description+". Values in thousandths.");
  }
  function decide(){
    const {a,c,neural,full,ai,scores}=state;
    const rank=x=>api.ranking(x,c.fee).slice(0,8);
    const truth=rank(full), predicted=rank(ai), selected=rank(scores);
    const lines=[["Grid solution",selected],["Neural integral",predicted],["Exact integral",truth]];
    const choices=$("choice-rows");
    choices.replaceChildren();
    for(const [name,positions] of lines) {
      const row=document.createElement("div");
      row.className="rank";
      const cap=document.createElement("span");cap.textContent=name;row.appendChild(cap);
      positions.forEach((v,j)=>{
        const miss=!truth.includes(v);
        const btn=document.createElement("button");
        btn.type="button";btn.dataset.post=String(v);
        btn.classList.toggle("miss",miss);
        btn.classList.toggle("current",a===v);
        btn.setAttribute("aria-label",name+", position "+(j+1)+", post "+(v+1)+
          (miss?", outside the exact top eight":"")+". Inspect this post with its original odds.");
        btn.innerHTML=String(v+1)+(miss?"<sup>≠</sup>":"");
        row.appendChild(btn);
      });
      choices.appendChild(row);
    }
    const diff=v=>v.filter(i=>!truth.includes(i)).length;
    const wording=(v,f)=>diff(v)?
      f+" replaces "+diff(v)+" of the eight choices.":f+" keeps the same eight"+
      (truth.join()===v.join()?" in the same order.":", in a different order.");
    text("difference",wording(selected,"This grid")+" "+wording(predicted,"The fully integrated neural field")+
      (neural?"":" The grid uses the direct formula."));
  }
  function refresh(){
    calculate();
    const {a,b,p,t,n,neural,full,ai,scores,law,net,factor}=state;
    text("factor",String(Number(factor.toPrecision(3)))+"×");
    $("odds").setAttribute("aria-valuetext",$("factor").textContent+" the original odds");
    text("howmany",format(n)+(n===1?" step":" steps"));
    $("steps").setAttribute("aria-valuetext",$("howmany").textContent);
    text("prior",pct(p[a])+" for post "+(a+1)+" · "+pct(p[32])+" outside");
    text("chance",(100*t).toFixed(1)+"%");
    $("depth").setAttribute("aria-valuetext",$("chance").textContent);
    const sol=mode==="trajectory";
    document.querySelectorAll("[data-view]").forEach(btn=>btn.setAttribute("aria-pressed",String(btn.dataset.view===mode)));
    $("compare-wrap").hidden=sol;
    text("chart-name",sol?"Solution for post "+(a+1):"Posts "+(a+1)+" and "+(b+1));
    text("desc",sol?"Each arrow shows the slope used in its interval. Follow the dashed line from zero to see the accumulated value of a review.":"The rate for each post varies with earlier inspections. Lines are exact under the model. The dots are neural estimates. This view is independent of the integration grid.");
    $("legend").innerHTML=sol?'<span><i></i>Exact</span>'+(neural?'<span><i class="other"></i>Neural integral</span>':'')+
      '<span><i class="broken"></i>Grid solution</span>':
      '<span><i></i>Post '+(a+1)+'</span><span><i class="other"></i>Post '+(b+1)+'</span><span><i class="dot"></i>Neural estimates</span>';
    text("computed",show(scores[a]));
    text("exact",show(full[a]));
    text("deviation",delta(scores[a],full[a]));
    if(sol){
      const ref=neural?ai[a]:full[a];
      text("interpretation","At the end, grid error is "+delta(scores[a],ref)+
        (neural?". The network’s own error is "+delta(ai[a],full[a])+". The two can partly cancel.":". The direct formula removes the network’s error.")+
        " All values are in thousandths.");
    } else {
      const c1=crossingText(law,a,b),c2=crossingText(net,a,b);
      const explain=(who,s)=>s.startsWith("near")?who+" switch "+s+".":who+" show no clear switch.";
      text("interpretation",explain("The exact rates",c1)+" "+explain("The neural estimates",c2)+
        " The values above are final integrals for post "+(a+1)+", in thousandths.");
    }
    decide();
    document.querySelectorAll("#metrics tr").forEach(row=>row.classList.toggle("active",
      neural&&factor===1&&!state.mid&&n===Number(row.dataset.n)));
    draw();
  }
  function schedule() {
    cancelAnimationFrame(frame);
    frame=requestAnimationFrame(refresh);
  }
  $("metrics").innerHTML=data.figures.map(v=>'<tr data-n="'+v.n+'"><td>'+(v.n||"Analytic")+
    '</td><td>'+(v.integration*1e6).toFixed(2)+'</td><td>'+(v.model*1e6).toFixed(2)+
    '</td><td>'+format(v.changes)+'</td><td>'+v.ndcg.toFixed(2)+'</td></tr>').join("");
  $("chooser").addEventListener("submit",e=>e.preventDefault());
  $("scenario").addEventListener("change",reset);
  $("restore").addEventListener("click",reset);
  $("site").addEventListener("change",()=>{$("odds").value="0";refresh();});
  $("compare").addEventListener("change",refresh);
  for(const name of ["odds","steps","engine","method"]) $(name).addEventListener("input",schedule);
  function depth(){
    state.t=+$("depth").value/1000;
    text("chance",(100*state.t).toFixed(1)+"%");
    $("depth").setAttribute("aria-valuetext",$("chance").textContent);
    draw();
  }
  $("depth").addEventListener("input",depth);
  document.querySelectorAll("[data-view]").forEach(btn=>btn.addEventListener("click",()=>{
    mode=btn.dataset.view;refresh();
  }));
  function point(e) {
    const x=(e.clientX-$("chart").getBoundingClientRect().left-left)/width;
    $("depth").value=String(Math.round(Math.min(1,Math.max(0,x))*1000));
    depth();
  }
  $("chart").addEventListener("pointerdown",e=>{
    if(e.button===0) { $("chart").setPointerCapture(e.pointerId); point(e); }
  });
  $("chart").addEventListener("pointermove",e=>{
    if($("chart").hasPointerCapture(e.pointerId)) point(e);
  });
  $("choice-rows").addEventListener("click",e=>{
    const button=e.target.closest("[data-post]");
    if(!button) return;
    $("site").value=button.dataset.post;
    $("odds").value="0";
    refresh();
    $("site").focus({preventScroll:true});
    $("work").scrollIntoView({block:"start"});
  });
  reset();
  new ResizeObserver(draw).observe($("chart"));
})();
