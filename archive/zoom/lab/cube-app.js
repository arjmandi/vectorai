/* Interactive reader for immutable, anonymized score tables. All computation stays local. */
"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const el = (kind, parent, cls = "", text = "") => {
    const node = document.createElement(kind);
    if (cls) node.className = cls;
    node.textContent = text;
    parent.append(node);
    return node;
  };
  const show = (id, value) => { $(id).textContent = String(value); };
  const number = x => x.toLocaleString("en-US");
  const sign = x => x > 0 ? "rise" : x < 0 ? "fall" : "tied";
  const f1 = (x, d=1) => (100*x).toFixed(d);
  const signed = (x,d=1) => (Math.abs(x*100)<0.5*10**(-d) ? "" : x>0 ? "+" : "−") + f1(Math.abs(x),d);
  const error = x => Math.abs(x) < 1e-12 ? "0" : Math.abs(x)<.00001 ? "<0.001" : f1(Math.abs(x),3);
  const plural = (x, word) => x + " " + word + (x===1 ? "" : "s");
  const sources = "ABCD";
  const panel = JSON.parse($("data").textContent);
  const {masks,bits,arcs,size,names} = Cube;
  const buckets = Array.from({length:5}, (_,i) => masks.filter(m=>size(m)===i));
  const places = masks.map(m => {
    const b = buckets[size(m)];
    return [10 + 20*size(m),50 + (b.indexOf(m)-(b.length-1)/2)*16.5];
  });
  const point = [1,1,1,1];
  let index = 0, selected = 15, row, edge;
  const nodes = [], lines = [];
  for (const [s,t] of arcs) {
    const r = document.createElementNS("http://www.w3.org/2000/svg","line");
    for (const [key,x] of [["1",s],["2",t]]) {
      r.setAttribute("x"+key,places[x][0]+"%");
      r.setAttribute("y"+key,places[x][1]+"%");
    }
    $("edges").append(r);
    lines.push({r,s,t});
  }
  for (const m of buckets.flat()) {
    const n = el("button",$("lattice"),"node");
    const [x,y] = places[m];
    n.style.left=x+"%"; n.style.top=y+"%";
    n.dataset.mask=m;
    el("span",n,"",names(m));
    el("strong",n);
    n.onclick=()=>choose(m);
    nodes[m]=n;
  }
  function offers() {
    const cap = Number($("budget").value);
    show("budget-text", number(cap)+" tokens");
    $("offers").replaceChildren();
    for (const [name, z] of [["Field",edge],["Direct",row.direct],["Best measured",row.actual]]) {
      const m = Cube.winner(z,row.price,cap);
      const n = el("button",$("offers"),"offer");
      el("span",n,"",name); el("span",n,"",names(m));
      el("b",n,"",f1(row.actual[m])+" F1");
      n.dataset.mask=m;
      n.setAttribute("aria-label",name+" chose "+names(m)+", "+row.price[m]+" tokens, "+f1(row.actual[m])+" measured F1");
      n.onclick=()=>choose(m);
    }
    show("allowance","Each method buys at least one passage. Only “Best measured” sees the scores in advance. The field uses all interactions here.");
  }
  function choose(m) {
    selected = m;
    for (const x of masks) {
      const n = nodes[x];
      n.setAttribute("aria-pressed",String(x===m));
      n.className="node"+(size(m^x)===1?" "+sign(row.actual[x]-row.actual[m]):"");
    }
    for (const {r,s,t} of lines) {
      const show = s===m || t===m;
      r.setAttribute("class",show?"reveal "+sign(row.actual[s===m?t:s]-row.actual[m]):"");
      if (show) $("edges").append(r);
    }
    show("picked",m===0?"No passages":names(m));
    show("bill",number(row.price[m])+" tokens");
    show("actual",f1(row.actual[m]));
    const move = Cube.neighbors(m);
    const changes = move.map(x=>row.actual[x.next]-row.actual[m]);
    const good = changes.filter(x=>x>0).length, bad = changes.filter(x=>x<0).length;
    show("verdict","F1 rises with "+plural(good,"change")+", falls with "+bad+" and stays the same with "+(4-good-bad)+".");
    $("moves").replaceChildren();
    for (const {letter,next,add} of move) {
      const n = el("button",$("moves"),"choice");
      el("span",n,"",(add?"Add ":"Remove ")+letter);
      el("span",n,"",signed(edge[next]-edge[m]));
      const actual = row.actual[next]-row.actual[m];
      el("b",n,sign(actual),signed(actual));
      n.dataset.mask=next;
      n.onclick=()=>{
        // Keep the keyboard in this row so a second click reverses the move.
        const j=sources.indexOf(letter);
        choose(next);
        $("moves").children[j].focus({preventScroll:true});
      };
    }
    sync();
  }
  function load(j,m=15) {
    index=(j+panel.length)%panel.length;
    row=panel[index];
    edge=Cube.recover(row.edge);
    $("case").value=index;
    show("case-number",number(index+1)+" / "+number(panel.length));
    for (const x of masks) {
      const n=nodes[x];
      n.lastElementChild.textContent=f1(row.actual[x]);
      n.setAttribute("aria-label",names(x)+", "+f1(row.actual[x])+" F1, "+number(row.price[x])+" input tokens");
    }
    const min=Math.min(...row.price.slice(1)), max=Math.max(...row.price.slice(1));
    $("budget").min=min;
    $("budget").max=max;
    $("budget").value=Math.max(min,Math.floor(row.price[15]*.6));
    offers();
    choose(m);
  }
  function reversal(current) {
    for (let k=1;k<=panel.length;k++) {
      const j=(current+k)%panel.length;
      const w=panel[j];
      const h=Cube.recover(w.edge);
      const good=bits.map(b=>15^b).filter(s=>w.actual[s]>w.actual[15]+.1 && h[s]<h[15]);
      if (good.length && w.actual[15]>0) return load(j,15);
    }
    return load(current+1,15);
  }
  for (const [i,r] of panel.entries()) {
    const label="Edition "+r.book+"  ·  Question "+r.item;
    el("option",$("case"),"",label).value=i;
  }
  $("budget").oninput=offers;
  $("reset").onclick=()=>choose(15);
  $("case").onchange=()=>load(Number($("case").value));
  $("next").onclick=()=>load(index+1);
  $("prev").onclick=()=>load(index-1);
  $("example").onclick=()=>reversal(index);

  for (let i=0;i<4;i++) {
    for (let j=i+1;j<4;j++) {
      const label=sources[i]+" horizontal · "+sources[j]+" vertical";
      el("option",$("axes"),"",label).value=i+","+j;
    }
    const label=el("label",$("sliders"),"row","Passage "+sources[i]);
    label.htmlFor="p"+i;
    el("output",label).id="v"+i;
    const r=el("input",$("sliders"));
    r.id="p"+i; r.type="range"; r.min=0; r.max=100; r.step=1;
    r.oninput=()=>{point[i]=Number(r.value)/100; solve();};
  }
  function sync() {
    Cube.point(selected).forEach((x,i)=>{point[i]=x;});
    solve();
  }
  const canvas=$("surface");
  const ctx=canvas.getContext("2d");
  const axes=()=>$("axes").value.split(",").map(Number);
  function frame() {
    const {width:w,height:h}=canvas.getBoundingClientRect();
    const s=Math.min(w-50,h-39);
    return {w,h,s,x:30+(w-40-s)/2,y:11};
  }
  function draw(z,n) {
    const {w,h,s,x,y}=frame();
    if (!(s>0)) return;
    const dpr=Math.min(window.devicePixelRatio || 1,3);
    const style=getComputedStyle(document.documentElement);
    const ink=style.getPropertyValue("--ink");
    const text=style.getPropertyValue("--muted");
    const [a,b]=axes();
    const view=Cube.slice(z,point,a,b);
    canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr);
    ctx.setTransform(dpr,0,0,dpr,0,0);
    const corners=[[0,0],[1,0],[0,1],[1,1]];
    const extent=Math.max(1e-10,...corners.map(([u,v])=>Math.abs(view.value(u,v))));
    const maxSlope=Math.max(1e-10,...corners.map(([u,v])=>Math.hypot(...view.slope(u,v))));
    show("low",signed(-extent)); show("high",signed(extent));
    const cold=[47,144,126], zero=[243,238,225], hot=[207,120,83];
    // Interpolate the bilinear surface directly so a coarser arrow grid does not change it.
    const fp=document.createElement("canvas");
    const width=Math.max(2,Math.round(s));
    fp.width=width; fp.height=width;
    const pc=fp.getContext("2d");
    const pixels=pc.createImageData(width,width);
    let at=0;
    for (let j=0;j<width;j++) for (let i=0;i<width;i++) {
      const t=view.value(i/(width-1),1-j/(width-1))/extent;
      const c=t>0?cold:hot;
      for(let d=0;d<3;d++) pixels.data[at++]=zero[d]+Math.abs(t)*(c[d]-zero[d]);
      pixels.data[at++]=255;
    }
    pc.putImageData(pixels,0,0);
    ctx.drawImage(fp,x,y,s,s);
    function path(coordinates) {
      ctx.beginPath();
      for (const [i,j] of coordinates) ctx.lineTo(i,j);
      ctx.stroke();
    }
    ctx.lineWidth=.8;
    ctx.strokeStyle="rgba(13,50,53,.17)";
    ctx.strokeRect(x,y,s,s);
    ctx.font="11px system-ui, sans-serif"; ctx.fillStyle=text; ctx.textBaseline="middle";
    for (let j=0;j<=4;j++) {
      const label=25*j+"%";
      const m=x+s*j/4, t=y+s*(1-j/4);
      if (j>0&&j<4) {
        path([[x,t],[x+s,t]]);
        path([[m,y],[m,y+s]]);
      }
      if (j%2===0) {
        ctx.textAlign="center"; ctx.fillText(label,m,y+s+17);
        ctx.textAlign="right"; ctx.fillText(label,x-6,t);
      }
    }
    ctx.fillStyle=ink; ctx.font="600 13px system-ui,sans-serif";
    ctx.textAlign="center"; ctx.fillText(sources[a],x+s*.74,y+s+17);
    ctx.fillText(sources[b],x-15,y+s*.26);
    ctx.strokeStyle="#112f32";ctx.fillStyle="#112f32";ctx.lineCap="round";
    const count=Math.max(3,Math.min(n+1,19,Math.floor(s/17)));
    const pitch=s/count;
    ctx.lineWidth=Math.max(1,Math.min(1.7,pitch/15));
    for (let i=0;i<count;i++) for (let j=0;j<count;j++) {
      const u=(i+.5)/count,v=(j+.5)/count;
      const [du,dv]=view.slope(u,v);
      const len=Math.hypot(du,dv);
      ctx.save();
      ctx.translate(x+s*u,y+s*(1-v));
      if (len<1e-9) {
        ctx.beginPath();ctx.arc(0,0,1.2,0,2*Math.PI);ctx.fill();
      } else {
        const half=Math.min(23,.37*pitch)*Math.sqrt(len/maxSlope);
        const head=Math.min(6,.71*half);
        ctx.rotate(Math.atan2(-dv,du));
        path([[-half,0],[half,0]]);
        path([[half-head,-head*.57],[half,0],[half-head,head*.57]]);
      }
      ctx.restore();
    }
    const cx=x+s*point[a], cy=y+s*(1-point[b]);
    ctx.beginPath();ctx.arc(cx,cy,6,0,2*Math.PI);
    ctx.fillStyle="#102d30"; ctx.fill(); ctx.strokeStyle="#fff"; ctx.lineWidth=2; ctx.stroke();
    const g=view.slope(point[a],point[b]);
    show("slope", "Local slopes in F1 points per unit probability • "+sources[a]+" "+signed(g[0],2)+
      "  ·  "+sources[b]+" "+signed(g[1],2)+". The plot shows "+count+" × "+count+" arrows at most.");
  }
  function solve() {
    for (let i=0;i<4;i++) {
      const amount=Math.round(100*point[i]);
      $("p"+i).value=amount;
      show("v"+i,amount+"%");
    }
    const rule=$("rule").value;
    const n=2**Number($("steps").value);
    const sim=rule==="simpson";
    $("steps").disabled=sim;
    show("nsteps",sim?"3 samples":number(n)+(n===1?" step":" steps"));
    const z=Cube.field(row,$("source").value,Number($("degree").value));
    const computed=Cube.integrate(z,point,n,rule), exact=Cube.value(z,point)-z[0];
    const measured=Cube.value(row.actual,point)-row.actual[0];
    show("computed",signed(computed,3));
    show("exact",signed(exact,3));
    show("measured",signed(measured,3));
    show("grid-error",error(computed-exact));
    show("field-error",error(exact-measured));
    const line=sim?"Three samples integrate this polynomial exactly.":
      Math.abs(computed-exact)<1e-12?"The integration is already exact here.":"Finer steps can reduce the integration error.";
    const comparison=Math.abs(exact-measured)<1e-12?"This field agrees with the measurements at this point.":
      "The remaining field error comes from prediction or omitted interactions. Finer steps cannot remove it.";
    show("meaning",line+" "+comparison+" All numbers are F1 points.");
    draw(z,sim?2:n);
  }
  for(const id of ["source","degree","axes","rule"]) $(id).onchange=solve;
  $("steps").oninput=solve;
  $("start").onclick=sync;
  let queued=false;
  function refresh() {
    if (queued) return;
    queued=true;
    requestAnimationFrame(()=>{queued=false;solve();});
  }
  function move(ev) {
    const [a,b]=axes(), {s,x,y}=frame(), rect=canvas.getBoundingClientRect();
    const percent=u=>Math.max(0,Math.min(1,Math.round(100*u)/100));
    point[a]=percent((ev.clientX-rect.left-x)/s);
    point[b]=percent(1-(ev.clientY-rect.top-y)/s);
    refresh();
  }
  canvas.onpointerdown=ev=>{canvas.setPointerCapture(ev.pointerId);move(ev);};
  canvas.onpointermove=ev=>{if(canvas.hasPointerCapture(ev.pointerId)) move(ev);};
  window.addEventListener("resize",refresh);
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change",refresh);
  function bar(id,label,value,suffix,color="var(--field)") {
    const box=el("div",$(id),"row");
    el("span",box,"",label);
    const swatch=el("b",el("div",box,"bar"));
    swatch.style.width=f1(value,5)+"%";
    swatch.style.backgroundColor=color;
    el("strong",box,"",f1(value)+suffix);
  }
  const tally=Cube.summarize(panel);
  const total=arcs.length*panel.length;
  const works=new Set(panel.map(r=>r.book));
  show("cohort",number(tally.calls)+" readings of "+number(panel.length)+" questions from "+
    plural(works.size,"edition")+". Each question contributes 32 comparisons, for "+number(total)+" changes in all.");
  bar("outcomes","F1 rose",tally.better/total,"%");
  bar("outcomes","No change",tally.tied/total,"%","var(--muted)");
  bar("outcomes","F1 fell",tally.worse/total,"%","var(--rust)");
  show("stable","Adding a passage never reduced F1 on "+tally.monotone+" of "+panel.length+
    " questions. All four together were strictly best on "+tally.sole+". The opening example is selected to show an error.");
  tally.mean.forEach((v,i)=>bar("averages",plural(i,"passage"),v,""));
  // Deliberately show the observed contrast of adding D to BC versus ABC.
  const first=panel.findIndex(r=>r.item===3500026);
  if (first<0) reversal(-1); else load(first);
})();
