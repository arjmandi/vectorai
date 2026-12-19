"use strict";
(() => {
  const id = name => document.getElementById(name);
  const all = sel => Array.from(document.querySelectorAll(sel));
  const set = (key,value) => { id(key).textContent=value; };
  const make = (name,kind="",text="") => {
    const node=document.createElement(name);
    if (kind) node.className=kind;
    node.textContent=text;
    return node;
  };
  const button = (text, fn, kind="") => {
    const node=make("button",kind,text);
    node.type="button";node.addEventListener("click",fn);
    return node;
  };
  const option = (parent, value, text) => parent.add(new Option(text,String(value)));
  const clear = el => el.replaceChildren();
  const num = n => n.toLocaleString("en-US");
  const percent = n => (n*100).toFixed(2)+"%";
  const api=globalThis.VectorReader;
  const data=JSON.parse(id("data").textContent);
  const cache=new Map();
  let lib, result, path=null, reading, query, tab="reader", limit=39, more=false, cap=1024, steps=8, showAll=false;
  const setTab = (next, scroll=false) => {
    tab=next;
    all("[data-tab]").forEach(b=>b.dataset.tab===next?b.setAttribute("aria-current","page"):b.removeAttribute("aria-current"));
    all(".view").forEach(s=>s.hidden=s.id!==next);
    if (tab==="field") draw();
    if (tab==="overview") overview();
    if (scroll) window.scrollTo(0,0);
  };
  all("[data-tab]").forEach(b=>b.addEventListener("click",()=>setTab(b.dataset.tab,true)));
  all("[data-go]").forEach(b=>b.addEventListener("click",()=>setTab(b.dataset.go,true)));
  for (const work of data.books) {
    for (const holder of all(".book-list")) option(holder,work.key,work.title);
    const p=make("p"), a=make("a","",work.title);
    a.href=work.url;
    p.append(a,document.createTextNode(" · "+work.author+" · "+work.sections.length+" chapters"));
    id("sources").append(p);
  }
  all(".book-list").forEach(menu=>menu.addEventListener("change",()=>selectBook(menu.value)));
  function selectBook(key) {
    const book=data.books.find(b=>b.key===key);
    if (!cache.has(key)) cache.set(key,api.load(book));
    lib=cache.get(key);
    all(".book-list").forEach(x=>x.value=key);
    set("work",book.title);set("author",book.author);
    set("archive","This edition has "+num(lib.words.length)+" words in "+lib.chapters.length+
      " chapters. The Python archive uses "+num(book.bytes)+" bytes, plus a "+num(book.index)+
      "-byte spelling and scale file. This page embeds expanded data for all four books and the reader. Edition SHA-256 "+book.edition+".");
    clear(id("examples"));
    for (const q of book.examples) id("examples").append(button(q,()=>run(q)));
    clear(id("focus"));
    option(id("focus"),-1,"Entire book");
    for (const c of lib.chapters) option(id("focus"),c.id,c.title);
    limit=39;
    run(book.examples[0]);
    if (tab==="overview") overview();
  }
  function chapterButton(text,value,ratio,active,fn) {
    const b=button("",fn,"chapter"),row=make("div","row"), track=make("div","track"),fill=make("i");
    row.append(make("span","",text),make("em","",value));
    fill.style.width=(ratio*100)+"%";track.append(fill);b.append(row,track);
    b.setAttribute("aria-pressed",active?"true":"false");
    return b;
  }
  function run(phrase) {
    query=phrase.trim();id("query").value=query;
    result=api.search(lib,query);
    more=false;
    const none=!result.matches.length;
    id("located").hidden=none;
    id("missing").hidden=!none;
    set("count",result.matches.length+" of "+lib.chapters.length);
    id("match-list").open=window.innerWidth>820;
    set("rank-note",none?"":(result.stable?
      "The lead is large enough to survive rounding the chapter scales. Scores measure a text match.":"The top chapter could change if the chapter scales were stored more precisely."));
    if (none) {
      path=null;
      clear(id("matches"));
    } else choose(result.matches[0].id);
  }
  function matches() {
    const box=id("matches");clear(box);
    const shown=more?result.matches:result.matches.slice(0,5);
    for (const c of shown) {
      box.append(chapterButton(c.title,c.score.toFixed(3),c.score/result.matches[0].score,c.id===path.ch.id,()=>choose(c.id)));
    }
    if (shown.length<result.matches.length || more) box.append(button(more?"Fewer chapters":"All "+result.matches.length+" chapters",()=>{more=!more;matches();},"text-btn"));
  }
  function choose(chapter) {
    path=api.grow(lib,result,chapter);
    set("chapter-title",path.ch.title);
    set("total","of "+num(path.ch.size));
    id("amount").max=String(path.ch.size);
    clear(id("quick"));
    for (const n of [21,39,119,256,path.ch.size]) {
      if (n>path.ch.size) continue;
      const b=button(n===path.ch.size?"Chapter":String(n),()=>display(n));
      b.dataset.n=n;
      id("quick").append(b);
    }
    matches();
    clear(id("block"));
    path.add.forEach((g,i)=>option(id("block"),i,"Group "+(i+1)+" · "+num(g.cost)+(g.cost===1?" word":" words")));
    display(limit);
  }
  function display(n) {
    if (!path) return;
    if (!Number.isFinite(n)) n=limit;
    limit=Math.max(1,Math.min(path.ch.size,Math.floor(n)));
    const v=api.open(lib,path,limit,!id("whole").checked);reading=v;
    id("amount").value=limit;
    id("extent").value=Math.round(1000*Math.log(limit)/Math.log(path.ch.size));
    id("extent").setAttribute("aria-valuetext",limit+(limit===1?" word":" words"));
    all("#quick button").forEach(b=>b.setAttribute("aria-pressed",+b.dataset.n===limit?"true":"false"));
    set("used",num(v.used)+(v.used===1?" word displayed":" words displayed"));
    set("offset",v.used?"Characters ["+num(v.start)+", "+num(v.end)+")":"Waiting for a full block");
    set("status","");
    const passage=id("passage");
    clear(passage);
    if (v.used) {
      const [a,b]=v.anchorSpan;
      const fences=Array.from(new Set([v.start,v.end,Math.max(a,v.start),Math.min(b,v.end)])).sort((a,b)=>a-b);
      for (let i=1;i<fences.length;++i) {
        const lo=fences[i-1],hi=fences[i];
        if (hi<=lo || lo<v.start || hi>v.end) continue;
        const span=make("span",lo>=a && hi<=b?"fixed":"");
        const t=lib.book.text.slice(lo,hi);
        let cursor=0;
        for (const m of t.matchAll(/[A-Za-z0-9]{2,}/g)) {
          if (!path.keys.has(lib.key(m[0].toLowerCase()))) continue;
          span.append(document.createTextNode(t.slice(cursor,m.index)),make("mark","",m[0]));
          cursor=m.index+m[0].length;
        }
        span.append(document.createTextNode(t.slice(cursor)));
        passage.append(span);
      }
    }
    const note=!v.used?"The anchor needs "+num(v.next)+" words. Increase the limit or allow partial blocks.":
      v.used===path.ch.size?"You have reached the complete chapter.":
      (v.complete?"This excerpt ends at a complete block. ":"A partial block can omit a qualification. ")+
      (v.next?"The next complete view needs "+num(v.next)+" words.":"");
    set("edge",note);id("edge").classList.toggle("warn",!v.complete);
    id("copy").disabled=!v.used;
    id("expand").disabled=!v.next;
    set("expand",v.next?"Expand to "+num(v.next)+" words":"Chapter complete");
    id("passage").classList.toggle("small-prose",v.used>340);
  }
  id("lookup").addEventListener("submit",e=>{e.preventDefault();run(id("query").value);});
  id("extent").addEventListener("input",e=>display(Math.round(path.ch.size**(+e.target.value/1000))));
  id("amount").addEventListener("change",e=>display(e.target.valueAsNumber));
  id("amount").addEventListener("keydown",e=>{if(e.key==="Enter")display(e.target.valueAsNumber);});
  id("whole").addEventListener("change",()=>display(limit));
  id("expand").addEventListener("click",()=>display(reading.next));
  id("copy").addEventListener("click",async()=>{
    try {
      await navigator.clipboard.writeText(reading.text);
      set("status","Copied exact source text.");
    } catch {
      const r=document.createRange(),selection=window.getSelection();
      r.selectNodeContents(id("passage"));selection.removeAllRanges();selection.addRange(r);
      set("status","Selected. Use the copy command.");
    }
  });
  function focus(index) {id("focus").value=index;overview();}
  function overview() {
    const b=+id("bcap").value, c=+id("ccap").value, focusId=+id("focus").value;
    const safe=id("protect").checked?c:null;
    const parent=api.overview(lib,b,-1,null,safe);
    const part=focusId<0?parent:api.overview(lib,c,focusId,b,safe);
    set("bval",num(b));set("cval",num(c));
    set("book-total",num(parent.spent)+" of "+num(b)+" book words");
    set("ov-title",focusId<0?lib.book.title:lib.chapters[focusId].title);
    set("focus-counts",focusId<0?
      part.values.length+" sentences across "+part.totals.filter(Boolean).length+" of "+lib.chapters.length+" chapters":
      num(part.spent)+" words · "+num(part.inherited)+" inherited from the book · "+num(part.overrun)+" over the chapter limit");
    const note=focusId<0?
      "The busiest chapter uses "+num(part.peak)+" words. "+(safe?"Each chapter has a "+num(safe)+"-word reservation limit.":"Chapter budgets are unprotected."):
      part.overrun?"The book already showed more than "+num(c)+" words here. Earlier passages remain visible. Try reserving room before zooming in.":
      "Shaded excerpts were already visible in the book view. The rest were admitted in this chapter.";
    set("focus-note",note);id("focus-note").classList.toggle("warn",!!part.overrun);
    id("return-book").disabled=focusId<0;
    id("busiest").disabled=parent.peak===0;
    const box=id("distribution");clear(box);
    const sorted=lib.chapters.filter(t=>parent.totals[t.id]).sort((a,b)=>parent.totals[b.id]-parent.totals[a.id]);
    for (const ch of sorted.slice(0,7)) {
      box.append(chapterButton(ch.title,num(parent.totals[ch.id]),parent.totals[ch.id]/parent.peak,ch.id===focusId,()=>focus(ch.id)));
    }
    id("busiest").onclick=()=>{if(sorted.length) focus(sorted[0].id);};
    const out=id("highlights");clear(out);
    if (!part.spent) out.append(make("p","note","There is no complete group at this limit. Try a larger budget."));
    for (const e of part.excerpts) {
      const s=make("section");
      if (focusId<0) s.append(button(lib.chapters[e.chapter].title+" ↗",()=>{focus(e.chapter);id("ov-title").scrollIntoView();},"text-btn"));
      s.append(make("div","prose"+(e.pinned?" pinned":""),e.text),
        make("p","note","Characters ["+num(e.start)+", "+num(e.end)+")"));
      out.append(s);
    }
  }
  for(const name of ["bcap","ccap","focus","protect"]) id(name).addEventListener("input",overview);
  id("return-book").addEventListener("click",()=>focus(-1));

  const svgNS="http://www.w3.org/2000/svg";
  function svgEl(parent,name,props,text) {
    const s=document.createElementNS(svgNS,name);
    for(const [k,v] of Object.entries(props)) s.setAttribute(k,v);
    if(text!==undefined) s.textContent=text;
    parent.append(s);
    return s;
  }
  function metric(label,value,extra,active=false) {
    const d=make("div");
    d.append(make("span","",label),make("strong","",value),make("em",active?"active":"",extra));
    return d;
  }
  function draw() {
    if(tab!=="field") return;
    const ready=!!path?.add.length;
    id("nopath").hidden=ready;
    id("withpath").hidden=!ready;
    if(!ready) return;
    set("which-query",query);
    set("which-chapter",path.ch.title);
    const i=+id("block").value, group=path.add[i];
    const a=lib.spans[group.a][0],b=lib.spans[group.b-1][1];
    set("field-cost",num(path.caps[i])+" → "+num(path.caps[i+1])+" visible words");
    set("field-rate","u = "+group.rate.toPrecision(5));
    const show=lib.book.text.slice(a,b);
    const preview=show.length>440 && !showAll;
    set("group-text",preview?show.slice(0,420).replace(/\s+\S*$/,"")+" …":show);
    set("group-note","Group "+(i+1)+" adds "+num(group.cost)+" words on the "+(group.b<=path.anchor?"left":"right")+
      ". Characters ["+num(a)+", "+num(b)+"). ");
    if (show.length>440) id("group-note").append(button(preview?"Show whole group":"Show less",()=>{showAll=!showAll;draw();},"text-btn"));
    const threshold=+id("threshold").value/1000;
    set("threshold-value",(100*threshold).toFixed(1)+"%");
    const dt=4/steps, points=[[0,0]];
    let y=0;
    for(let k=1;k<=steps;++k) {y+=dt*(1-y);points.push([k*dt,y]);}
    const exact=1-Math.exp(-4), same=(exact>threshold)===(y>threshold);
    const label=z=>z>threshold?"Revealed":"Hidden";
    id("calculation").replaceChildren(
      metric("Exact at t = 4",(exact*100).toFixed(3)+"%",label(exact),exact>threshold),
      metric("Euler at t = 4",(y*100).toFixed(3)+"%",label(y),y>threshold),
      metric("Absolute error",Math.abs((y-exact)*group.rate).toPrecision(3),same?"Same decision":"Decision changes",same)
    );
    all("#mesh button").forEach(el=>el.setAttribute("aria-pressed",+el.dataset.n===steps?"true":"false"));
    const chart=id("chart"), w=Math.max(205,Math.floor(chart.getBoundingClientRect().width)), h=w<390?244:312;
    clear(chart);
    const svg=svgEl(chart,"svg",{width:"100%",height:h,viewBox:"0 0 "+w+" "+h,"aria-hidden":"true"});
    const fx=x=>44+x*(w-58)/4, fy=y=>h-39-y*(h-70)/1.13;
    svgEl(svg,"text",{x:1,y:14},"State as a share of u");
    for(let k=0;k<=4;++k) {
      const t=k*.25;
      svgEl(svg,"line",{x1:fx(0),x2:fx(4),y1:fy(t),y2:fy(t),stroke:"var(--line)"});
      svgEl(svg,"text",{x:fx(0)-7,y:fy(t)+4,"text-anchor":"end"},(k*25)+"%");
      svgEl(svg,"text",{x:fx(k),y:h-21,"text-anchor":"middle"},k);
    }
    svgEl(svg,"text",{x:fx(2),y:h-3,"text-anchor":"middle"},"Time");
    const count=Math.max(5,Math.min(25,Math.round((w-58)/26)));
    for(let col=0;col<count;col++){
      for(let row=0;row<8;row++){
        const t=(col+.5)*4/count,z=(row+.5)*1.1/8;
        const degree=Math.atan2((fy(1)-fy(0))*(1-z),fx(1)-fx(0))*180/Math.PI;
        svgEl(svg,"path",{
          d:"M -6 0 H 6 M 2 -2 L 6 0 L 2 2",fill:"none",stroke:"var(--muted)",
          "stroke-width":1.1,opacity:.6,transform:"translate("+fx(t)+" "+fy(z)+") rotate("+degree+")"
        });
      }
    }
    svgEl(svg,"line",{x1:fx(0),x2:fx(4),y1:fy(threshold),y2:fy(threshold),stroke:"var(--muted)","stroke-width":1.8,"stroke-dasharray":"2 4"});
    const line=(list,c,dash)=>svgEl(svg,"polyline",{points:list.map(p=>fx(p[0])+","+fy(p[1])).join(" "),
      fill:"none",stroke:c,"stroke-width":2.7,"stroke-dasharray":dash,"stroke-linejoin":"round"});
    line(Array.from({length:201},(_,i)=>[i/50,1-Math.exp(-i/50)]),"var(--teal)","none");
    line(points,"var(--accent)","7 5");
    for(const [t,z] of points) if(steps<=16 || t===4) svgEl(svg,"circle",{cx:fx(t),cy:fy(z),r:3.4,fill:"var(--accent)"});
  }
  all("#mesh button").forEach(el=>el.addEventListener("click",()=>{steps=+el.dataset.n;draw();}));
  id("block").addEventListener("change",()=>{showAll=false;draw();});
  id("threshold").addEventListener("input",draw);
  window.addEventListener("resize",draw);
  function table(parent,columns,rows) {
    const wrap=make("div","table"), t=make("table"), head=t.createTHead().insertRow(), body=t.createTBody();
    for (const [label,cls] of columns) head.append(make("th",cls||"",label));
    rows.forEach((row,i)=>{
      const tr=body.insertRow();
      if(!i) tr.className="keyrow";
      row.forEach((v,j)=>{
        const cell=tr.insertCell();
        cell.className=columns[j][1]||"";
        if(typeof v==="object") {
          const line=make("div","bar"), track=make("div","track"),fill=make("i");
          fill.style.width=(v.ratio*100)+"%";track.append(fill);
          line.append(track,make("span","",v.text));cell.append(line);
        } else cell.textContent=v;
      });
    });
    wrap.append(t);
    id(parent).replaceChildren(wrap);
  }
  function novels() {
    for(const b of all("#word-caps button")) b.setAttribute("aria-pressed",+b.dataset.cap===cap?"true":"false");
    const rows=data.novels[cap], value=rows[0].full;
    table("novel-data",[["Ranking"],["All","plotcell"],["Any"],["Words"],["Shown","tab-hide"]],rows.map(r=>[
        r.title,{text:percent(r.full),ratio:r.full},percent(r.any),num(Math.round(r.words)),r.shown.toFixed(1)]));
    const delta=100*(value-rows[1].full);
    set("novel-note","At a "+num(cap)+"-word limit, the difference between the two lead rankings is "+
      (delta>=0?"+":"")+delta.toFixed(2)+" percentage points for complete evidence. “Shown” counts paragraphs. “Words” is the average actually visible. "+
      (cap===1024?"The paired 95% interval by book is +1.67 to +3.96 points. This test does not isolate a contribution from differential equations.":"This word limit is a secondary comparison."));
  }
  for(const n of Object.keys(data.novels).map(Number).sort((a,b)=>a-b)) {
    const b=button(num(n)+" words",()=>{cap=n;novels();});
    b.dataset.cap=n;id("word-caps").append(b);
  }
  function qa() {
    const base=data.timing[id("rival").value], current=data.timing["mixed_0.015"];
    const max=Math.max(base.seconds,current.seconds);
    table("qa-data",[["Policy"],["Seconds","plotcell"],["F1"],["Source"],["Reads","tab-hide"]],[current,base].map(r=>[
      r.title,{text:r.seconds.toFixed(2),ratio:r.seconds/max},(100*r.f1).toFixed(2),percent(r.hit),r.reads.toFixed(2)]));
    const c=base.interval;
    set("qa-note","Comparator time ÷ adaptive time is "+c.ratio.toFixed(3)+"×. The paired 95% interval spans "+
      c.lo.toFixed(3)+"× to "+c.hi.toFixed(3)+"×. "+
      (c.lo<=1&&c.hi>=1?"This run does not resolve a timing advantage.":c.lo>1?"The adaptive run was faster. Check answer and source scores as well.":"The comparator was faster. Check its answer and source scores as well."));
  }
  for(const [key,row] of Object.entries(data.timing)) if (key!=="mixed_0.015") option(id("rival"),key,row.title);
  id("rival").value="direct_0.015";id("rival").addEventListener("input",qa);
  const examples=[[12,47,38],[9,45,21],[17,32,28]], visible=[false,false,false];
  const names=["A","B","C"];
  function certify() {
    const intervals=examples.map(([lo,hi,z],i)=>visible[i]?[z,z]:[lo,hi]);
    const safe=[[],[]];
    const tags=items=>items.map(i=>names[i]).join(" + ");
    for(const items of [[0],[1],[2],[0,1],[0,2],[1,2]]){
      let worst=0;
      for(let mask=0;mask<8;++mask) {
        const d=intervals.map((v,i)=>v[(mask>>i)&1]), total=d[0]+d[1]+d[2];
        const best=[...d].sort((a,b)=>b-a).slice(0,items.length).reduce((a,b)=>a+b,0);
        const selected=items.reduce((s,i)=>s+d[i],0);
        worst=Math.max(worst,(best-selected)/total);
      }
      if(worst<=7/16) safe[items.length-1].push(items);
    }
    const pair=safe[0].flatMap(([a])=>safe[1].filter(items=>items.includes(a)).map(items=>[a,items.find(i=>i!==a)]))[0];
    const plan=pair?pair.map(i=>names[i]).join(" → "):"None";
    const first=safe[0][0],second=safe[1][0];
    id("gate").replaceChildren(metric("Safe first choices",safe[0].map(tags).join(", ")||"None","One passage"),
      metric("Safe pairs",safe[1].map(tags).join(", ")||"None","Two passages"),
      metric("One stable order",plan,pair?"Feasible":"Needs another check",!!pair));
    set("explanation",pair?"The first passage can stay visible when the view expands. All remaining unknown weights were included in the test.":
      first&&second?"The only safe pair excludes the safe first passage. Check one weight to shrink the uncertainty.":"A safe view is still unresolved.");
    intervals.forEach(([lo,hi],i)=>{
      const b=id("inspect-"+i);
      b.setAttribute("aria-pressed",String(visible[i]));
      b.replaceChildren(document.createTextNode(names[i]+" · "+(visible[i]?lo:lo+"–"+hi)),make("small","",visible[i]?"Hide weight":"Check weight"));
    });
  }
  examples.forEach((_,i)=>{
    const b=button("",()=>{visible[i]=!visible[i];certify();});
    b.id="inspect-"+i;id("checks").append(b);
  });
  id("restore").addEventListener("click",()=>{visible.fill(false);certify();});
  selectBook("alice");novels();qa();certify();
})();
