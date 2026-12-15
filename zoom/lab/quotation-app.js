"use strict";
(()=>{
  const $=id=>document.getElementById(id);
  const el=(name,s,cls)=>{
    const node=document.createElement(name);
    if(s!==undefined) node.textContent=s;
    if(cls) node.className=cls;
    return node;
  };
  const presets=[
    ["Two directors","The Amber Gate","The Amber Gate is a 1986 film directed by Mara Wells and Peter Green.","director"],
    ["Birthplace and date","Dana Carter","Dana Carter (born 12 June 1973 in London) is a British author and editor.","place of birth"],
    ["A coarse numerical error","Mira Stone","Mira Stone was born in Paris on 12 May 1978 and died in Rome in 2016.","place of death"],
    ["Three children and a split","Martin Lake","Martin Lake had three children, Frank, Jane and Rose.","child"],
    ["An absent fact","Briar Station","Briar Station is a railway station near a disused canal.","director"],
    ["A director credit","The Amber Gate","The Amber Gate was directed by Peter Green.","director"],
    ["A negated credit","The Amber Gate","The Amber Gate was not directed by Peter Green.","director"],
    ["Publisher and date","North Harbour","North Harbour was published in 2007 by Clover Books in Dublin.","publisher"]
  ];
  const steps=[1,2,4,8,16,64,256,4096,0];
  const wording={
    "award received":"Which award is mentioned for", "cause of death":"What was the cause of death of",
    child:"Who are the children of",country:"Which country is associated with",
    "country of citizenship":"Where does citizenship lie for","country of origin":"What is the country of origin of",
    creator:"Who created","date of birth":"When was","date of death":"When did",director:"Who directed",
    editor:"Who edited","educated at":"Where did",employer:"Who employs",father:"Who is the father of",
    inception:"When did",manufacturer:"Who manufactured",mother:"Who is the mother of",
    occupation:"What is the occupation of",performer:"Who performed","place of birth":"Where was",
    "place of burial":"Where was","place of death":"Where did","publication date":"When was",
    publisher:"Who published",spouse:"Who is the spouse of"
  };
  const ending={"date of birth":" born","date of death":" die","educated at":" study",inception:" begin",
                "place of birth":" born","place of burial":" buried","place of death":" die","publication date":" published"};
  const pretty=x=>x ? x[0].toUpperCase()+x.slice(1) : x;
  const number=(x,d=2)=>x===null?"Never":(x.toFixed(d).replace(/^-0\.0+$/,s=>s.slice(1)).replace("-","−"));
  const spanString=(input,pairs)=>Quotation.text(input,pairs).join(" · ")||"Withheld";
  const same=(a,b)=>a.length===b.length&&a.every(([x,y],i)=>b[i][0]===x&&b[i][1]===y);
  const note=(id,txt)=>{const a=$(id);a.textContent=txt||"";a.hidden=!txt;};
  let model,input,exact,fields,times,writes=0,token=0,calibrated=true,fee=0,bounds=[],levels=[],currentLevel=0;
  let current=()=>fields[$("role").selectedIndex];
  const conventional=q=>Quotation.calibrated(q,model.cut);
  function question(role){
    const who=input.title;
    if(role==="country of citizenship") return "Of which country is "+who+" a citizen?";
    return wording[role]+" "+who+(ending[role]||"")+"?";
  }

  function showSource(target,options,full){
    const {pairs,held}=options;
    const blocks=pairs.map(([start,end])=>({start,end,earlier:false}));
    if($("protect").checked){
      for(let j=0;j<held.length;j++) if(held[j]){
        let k=j+1;
        while(held[k]) k++;
        blocks.push({start:j,end:k,earlier:true});j=k-1;
      }
    }
    blocks.sort((a,b)=>a.start-b.start);
    const root=$(target);root.replaceChildren();
    let offset=0, prior=0;
    for(const {start,end,earlier} of blocks){
      const a=input.tokens[start].start, b=input.tokens[end-1].end;
      if(full||prior===start) root.append(input.source.slice(offset,a));
      else if(offset) root.append(el("span"," […] ","sep"));
      else if(start) root.append(el("span","[…] ","sep"));
      root.append(el("mark",input.source.slice(a,b),earlier ? "context" : "selected"));
      prior=end;offset=b;
    }
    if(full) root.append(input.source.slice(offset));
    else if(!blocks.length) root.append("No quotation at this setting.");
    else if(prior<input.tokens.length) root.append(el("span"," […]","sep"));
  }

  function chooseToken(i){
    token=i;
    const q=current(),t=input.tokens[i];
    for(const [j,node] of Array.from($("tape").children).entries())
      node.setAttribute("aria-pressed",j===token?"true":"false");
    $("numbers").replaceChildren(...[
      ["Token "+(i+1),input.source.slice(t.start,t.end)],
      ["Opening",number(q.rate[i*2],4)],
      ["Closing",number(q.rate[i*2+1],4)],
      ["First visible",number(q.retained[i],4)]
    ].map(([label,v])=>{
      const cell=el("div");cell.append(el("span",label,"muted"),el("strong",v));return cell;
    }));
  }

  function tape(active,held){
    const q=current(), root=$("tape");
    if(root.children.length!==input.tokens.length) root.replaceChildren();
    const refresh=!root.children.length;
    input.tokens.forEach((v,i)=>{
      const b=refresh?el("button"):root.children[i];
      const word=input.source.slice(v.start,v.end);
      if(refresh){
        b.type="button";b.addEventListener("click",()=>chooseToken(i));root.append(b);
      }
      const show=held[i]&&$("protect").checked;
      const price=number(q.retained[i]);
      b.replaceChildren(el("span",word),el("small",price));
      b.className=active[i]?"on":show?"held":"";
      b.setAttribute("aria-label",word+", token "+(i+1)+", first appearance "+price+
        (active[i]?", quoted now":show?", context only":""));
    });
    chooseToken(Math.min(token,input.tokens.length-1));
  }

  function resetBounds(q){
    levels=[...new Set(q.rate)].sort((a,b)=>b-a);
    const lo=Math.min(-2,Math.floor(levels.at(-1))-1),hi=Math.max(2,Math.ceil(q.maximum)+1);
    bounds=[hi,lo];
    $("price").min=String(-100*hi);$("price").max=String(-100*lo);
    $("high").textContent=number(hi,0)+" · Fewer";$("low").textContent="More · "+number(lo,0);
  }

  function display(){
    const q=current();
    $("question").textContent=question(q.name);
    const chosen=conventional(q);
    let view=Quotation.select(q,fee);
    const control=Quotation.reference(q.w,fee);
    if(calibrated&&!same(view.pairs,chosen)){
      // Only the calibrated rule can retain one subzero first span.
      const active=new Uint8Array(input.tokens.length);
      for(const [a,b] of chosen) active.fill(1,a,b);
      view={pairs:chosen,active,held:new Array(active.length).fill(false)};
    }
    const {pairs,active,held}=view;
    const directMatches=same(Quotation.select(q,fee).pairs,control.pairs);
    const shown=held.filter(Boolean).length;
    const text=Quotation.text(input,pairs);
    $("prediction").textContent=calibrated?"Calibrated model prediction":"Experimental selection";
    const answer=$("answer");answer.replaceChildren();
    text.forEach((value,i)=>{
      if(i) answer.append(el("span"," · ","sep"));
      answer.append(value);
    });
    if(!text.length) answer.append("Withheld");
    $("confidence").textContent="Best span score "+number(q.maximum,3)+"  /  refusal cut "+number(model.cut,3)+
      ". These scores are not probabilities.";
    let caution="";
    if(/\b(?:never|no|not|instead|except|denied|falsely|incorrect|wrong)\b|n['’]t\b/i.test(input.source))
      caution="A possible qualifier appears in the source. The model can select a name even when the text denies the relationship.";
    else if(!calibrated&&fee<0)
      caution="A negative price rewards adding fragments. This can produce unsupported answers.";
    else if(!pairs.length)
      caution="No answer at this setting. That does not establish absence.";
    note("quote-warning",caution);
    showSource("origin",view,true);showSource("excerpt",view,false);
    $("keepkey").hidden=!shown||!$("protect").checked;
    $("positions").textContent=pairs.length?"Character offsets [start, end)   "+pairs.map(([s,e])=>
      "["+input.tokens[s].start+", "+input.tokens[e-1].end+")").join("  "):"No returned position";
    const count=pairs.length;
    currentLevel=levels.filter(t=>t>fee).length;
    $("price").value=String(Math.round(-fee*100));
    $("price-value").textContent=calibrated?"0.00 with refusal check":number(fee,4);
    $("price").setAttribute("aria-valuetext",$("price-value").textContent);
    $("use-standard").disabled=calibrated;
    $("previous").disabled=currentLevel===0;
    $("next").disabled=currentLevel===levels.length;
    $("fee-caption").textContent=(calibrated?"Calibrated. ":"Uniform price. ")+count+(count===1?" quotation":" quotations")+
      " from "+input.tokens.length+" source tokens. "+(calibrated?
      "The reader may retain one phrase below zero or withhold the answer.":
      "This is level "+currentLevel+" of "+levels.length+" changes. The refusal check is off.");
    $("retained").textContent=shown ? shown+" earlier "+(shown===1?"token":"tokens")+
      ($("protect").checked?" still visible, outside the answer.":" hidden. Turn protection on to restore context."):
      "No earlier token needs protection here.";
    tape(active,held);
    $("verified").textContent=directMatches?
      "Checked. The thresholds and an independent exact calculation agree at this price."+
       (calibrated?" This check precedes the refusal rule.":""):
      "The independent calculation disagreed. Do not rely on this selection.";
  }

  function list(){
    let count=0;
    $("all").replaceChildren(...fields.map((q,j)=>{
      const spans=conventional(q), button=el("button");
      count+=Number(spans.length>0);
      button.type="button";button.setAttribute("aria-pressed",String(j===$("role").selectedIndex));
      button.append(el("span",pretty(q.name)),el("span",spanString(input,spans)));
      button.addEventListener("click",()=>{
        $("role").selectedIndex=j;changeProperty();$("role").focus({preventScroll:true});
        $("view").scrollIntoView({block:"start"});
      });
      return button;
    }));
    $("all-count").textContent="All 25 predictions · "+count+" answered, "+(25-count)+" withheld";
  }

  function comparison(){
    const i=$("role").selectedIndex, n=steps[Number($("steps").value)];
    const differences=fields.filter((v,k)=>!same(conventional(v),conventional(exact[k]))).length;
    let ss=0,d=0;
    fields.forEach((q,j)=>q.w.forEach((v,k)=>{ss+=(v-exact[j].w[k])**2;d++;}));
    const label=n===0?"Analytic":n===1?"1 implicit step":n.toLocaleString("en-US")+" implicit steps";
    $("steps-value").textContent=label;
    $("steps").setAttribute("aria-valuetext",label);
    $("delta").textContent=differences+" of 25 calibrated answers differ from the analytic update. "+
      "RMS score difference "+Math.sqrt(ss/d).toFixed(6)+".";
    $("numeric").textContent=spanString(input,conventional(fields[i]));
    $("exact").textContent=spanString(input,conventional(exact[i]));
  }

  function changeProperty(){
    calibrated=true;fee=0;
    token=conventional(current())[0]?.[0]??0;
    resetBounds(current());display();list();comparison();
  }

  function resolution(){
    const n=steps[Number($("steps").value)];
    if(!times.has(n)){
      times.set(n,Quotation.write(model,input,n));writes++;
    }
    fields=times.get(n);
    $("work").textContent="Local only · "+input.tokens.length+" text tokens · "+writes+" solver "+
      (writes===1?"run":"runs")+" for this input"+(input.unknowns?" · "+input.unknowns+" unknown tokens":"");
    resetBounds(current());fee=Math.min(bounds[0],Math.max(bounds[1],fee));
    display();list();comparison();
  }

  function setPrice(value){
    calibrated=false;fee=value;display();
  }
  function step(sign){
    const k=Math.max(0,Math.min(levels.length,currentLevel+sign));
    setPrice(k===0?bounds[0]:k===levels.length?bounds[1]:(levels[k-1]+levels[k])/2);
  }

  function read(){
    note("warning","");
    try{
      input=Quotation.pack($("subject").value,$("source").value,model.vocab);
      exact=Quotation.write(model,input,0);
      times=new Map([[0,exact]]);writes=1;fields=exact;
      $("steps").value="8";$("active").hidden=false;
      $("tape").replaceChildren();changeProperty();resolution();
    }catch(error){
      $("active").hidden=true;$("work").textContent="Waiting for a valid sentence.";
      note("warning",error.message);
    }
  }

  function sample(){
    const chosen=presets[Number($("sample").value)];
    if(!chosen) return;
    $("subject").value=chosen[1];$("source").value=chosen[2];$("role").value=chosen[3];
    $("protect").checked=true;
    read();
  }
  function draft(){
    $("sample").value="-1";$("active").hidden=true;
    $("work").textContent="Text changed. Read the sentence to update every property.";
    note("warning","");
  }
  try{
    model=Quotation.unpack(JSON.parse($("weights").textContent));
    const option=(tag,id)=>{const item=el("option",tag);item.value=String(id);return item;};
    $("sample").replaceChildren(...presets.map(([label],i)=>option(label,i)),option("Your own sentence",-1));
    $("role").replaceChildren(...model.roles.map(k=>option(pretty(k),k)));
    $("role").addEventListener("change",changeProperty);
    $("sample").addEventListener("change",()=>{
      if($("sample").value==="-1"){$("subject").focus();$("subject").select();}
      else sample();
    });
    for(const id of ["subject","source"]) $(id).addEventListener("input",draft);
    $("reader").addEventListener("submit",event=>{event.preventDefault();read();});
    $("steps").addEventListener("input",resolution);
    $("price").addEventListener("input",()=>setPrice(-Number($("price").value)/100));
    $("protect").addEventListener("change",display);
    $("previous").addEventListener("click",()=>step(-1));
    $("next").addEventListener("click",()=>step(1));
    $("free").addEventListener("click",()=>setPrice(0));
    $("use-standard").addEventListener("click",()=>{fee=0;calibrated=true;display();});
    sample();
  }catch(error){
    $("active").hidden=true;$("work").textContent="The model did not start.";
    note("warning",error.message);
  }
})();
