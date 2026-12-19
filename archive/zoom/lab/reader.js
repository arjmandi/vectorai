/* The offline reader. This file is also exercised under Node against the Python reader. */
(function (root) {
  "use strict";
  const terms = (word) => (word.match(/[A-Za-z0-9]{2,}/g) || []).map(x => x.toLowerCase());
  const count = list => {
    const out = new Map();
    for (const key of list) out.set(key, (out.get(key) || 0) + 1);
    return out;
  };
  const last = (arr, value) => {
    let a = 0, b = arr.length;
    while (a < b) {
      const m = (a+b) >>> 1;
      if (arr[m] <= value) a = m + 1;
      else b = m;
    }
    return a-1;
  };
  const ids = (a, b) => Array.from({length: b-a}, (_,i) => a+i);
  function load(book) {
    const alias = new Map();
    for (const group of book.aliases) for (const s of group) alias.set(s, group[0]);
    const key = s => alias.get(s) || s;
    const stop = new Set(book.stop);
    const words = Array.from(book.text.matchAll(/\S+/gu), m => [m.index, m.index+m[0].length]);
    const prefix = [0];
    for (const amount of book.cost) prefix.push(prefix.at(-1)+amount);
    if (prefix.at(-1)!==words.length) throw Error("The number of source words changed.");
    const spans = book.cost.map((_,i) => [words[prefix[i]][0], words[prefix[i+1]-1][1]]);
    const chapters = book.sections.map(([title,end],i) => {
      const start = i ? book.sections[i-1][1] : 0;
      return {id:i, title, start, end, size:prefix[end]-prefix[start]};
    });
    const owner = [], index = new Map();
    for (const chapter of chapters) {
      for (let i=chapter.start; i<chapter.end; ++i) {
        owner.push(chapter.id);
        const doc = book.text.slice(...spans[i]);
        for (const [k, hits] of count(terms(doc).map(key))) {
          if (!index.has(k)) index.set(k, {books:new Map()});
          const posting = index.get(k);
          if (!posting.books.has(chapter.id)) posting.books.set(chapter.id, {amount:0,loc:[]});
          const part = posting.books.get(chapter.id);
          part.amount += hits;
          part.loc.push([i,hits]);
        }
      }
    }
    for (const posting of index.values()) {
      posting.idf = 0.25 + Math.log((chapters.length+1)/(posting.books.size+1));
      for (const [i,p] of posting.books) p.weight = posting.idf*(1+Math.log(p.amount))*book.scale[i];
    }
    const ranks = new Map();
    book.ranks.forEach((v,i) => {
      if (!ranks.has(v)) ranks.set(v, []);
      ranks.get(v).push(i);
    });
    const blocks = Array.from(ranks.keys()).sort((a,b) => a-b).map(k => {
      const selected = ranks.get(k);
      return {items:selected, cost:selected.reduce((v,i) => v+book.cost[i],0), chapter:owner[selected[0]]};
    });
    return {book, words, prefix, spans, chapters, owner, key, index, stop, blocks};
  }
  function search(lib, query) {
    const known = terms(query).map(lib.key).filter(w => lib.index.has(w));
    const input = count(known), scores = lib.chapters.map(() => 0), content = new Set();
    for (const [w, q] of input) {
      for (const [cid,p] of lib.index.get(w).books) {
        scores[cid] += (1 + Math.log(q))*p.weight;
        if (!lib.stop.has(w)) content.add(cid);
      }
    }
    const matches = lib.chapters.filter(c => content.has(c.id)).map(c => ({...c,score:scores[c.id]}));
    matches.sort((a,b) => b.score-a.score || a.id-b.id);
    const stable = matches.length > 0 && (matches.length===1 ||
      Math.log(matches[0].score) - Math.log(matches[1].score) > lib.book.step + 1e-10);
    return {matches, stable, input};
  }
  function pool(lib, items, gain) {
    const result = [];
    for (const idx of items) {
      let block = {a:idx,b:idx+1,cost:lib.book.cost[idx],value:gain[idx]};
      while (result.length && result.at(-1).rate<=block.value/block.cost) {
        const old = result.pop();
        block = {a:Math.min(old.a,block.a),b:Math.max(old.b,block.b),
          cost:old.cost+block.cost, value:old.value+block.value};
      }
      result.push({...block,rate:block.value/block.cost});
    }
    return result;
  }
  function grow(lib, result, choice) {
    const ch = result.matches.find(v => v.id===choice);
    if (!ch) return null;
    const raw = new Map(), weights = new Map(), book = lib.book;
    for (const [w,n] of result.input) {
      const posting = lib.index.get(w), part = posting.books.get(ch.id);
      if (lib.stop.has(w) || !part) continue;
      const weight = (1+Math.log(n))*posting.idf*(0.5+Math.log((ch.end-ch.start+1)/(part.loc.length+1)));
      weights.set(w,weight);
      for (const [i,tf] of part.loc) raw.set(i,(raw.get(i)||0)+weight*(1+Math.log(tf)));
    }
    let peak = -1, anchor = -1;
    for (const [i,score] of raw) {
      const norm = score/Math.sqrt(10+book.cost[i]);
      if (norm>peak || (norm===peak && i<anchor)) {peak=norm;anchor=i;}
    }
    let offset = 0, win = -1;
    for (let i=lib.prefix[anchor]; i<lib.prefix[anchor+1]; ++i) {
      const s = book.text.slice(...lib.words[i]);
      const w = Math.max(0, ...terms(s).map(x => weights.get(lib.key(x))||0));
      if (w>win) {offset=i-lib.prefix[anchor];win=w;}
    }
    const maxRate = Math.max(...book.rates.slice(ch.start,ch.end)) || 1, gain = [];
    for (let i=ch.start; i<ch.end; ++i) {
      gain[i] = (raw.get(i)||0) + (.2+book.rates[i]/maxRate)/(1+Math.abs(i-anchor))**.35;
    }
    const left = pool(lib, ids(ch.start,anchor).reverse(), gain);
    const right = pool(lib, ids(anchor+1,ch.end), gain);
    const add = [...left, ...right].sort((a,b) => b.rate-a.rate);
    const steps = [{a:anchor,b:anchor+1,cost:book.cost[anchor],value:gain[anchor]}];
    for (const q of add) {
      const p=steps.at(-1);
      steps.push({a:Math.min(p.a,q.a),b:Math.max(p.b,q.b),cost:p.cost+q.cost,value:p.value+q.value});
    }
    return {ch,anchor,offset,steps,add,gain,keys:new Set(weights.keys()),caps:steps.map(s => s.cost)};
  }
  function open(lib, path, budget, precise=true) {
    const total = path.ch.size;
    const b = Math.min(total,Math.max(0,Math.floor(budget)));
    const k = last(path.caps,b), prev=path.steps[k], next=path.steps[k+1];
    const used = precise ? b : prev?.cost || 0;
    const result = {k,used,budget,total,next:next?.cost??null,complete:!!prev && prev.cost===used,
      anchor:path.anchor, anchorSpan:lib.spans[path.anchor],credit:0,upper:0,threshold:null};
    if (!used) return {...result,start:null,end:null,text:""};
    let start;
    if (k<0) {
      const pad=Math.min(Math.max(0,path.offset-Math.floor(used/2)),lib.book.cost[path.anchor]-used);
      start=lib.prefix[path.anchor]+pad;
    } else {
      start=lib.prefix[prev.a];
      if (next && next.a<prev.a) start-=used-prev.cost;
      result.threshold=path.add[k]?.rate||0;
      result.credit=prev.value;
      let extra=used-prev.cost;
      result.upper=prev.value+(b-prev.cost)*result.threshold;
      if (extra && next) {
        const indices=next.a<prev.a?ids(next.a,prev.a).reverse():ids(prev.b,next.b);
        for (const i of indices) {
          if (lib.book.cost[i]>extra) break;
          extra-=lib.book.cost[i];
          result.credit+=path.gain[i];
        }
      }
      result.upper=Math.max(result.upper,result.credit);
    }
    const a=lib.words[start][0],z=lib.words[start+used-1][1];
    return {...result,start:a,end:z,text:lib.book.text.slice(a,z)};
  }
  function overview(lib, budget, chapter=-1, parent=null, protect=null) {
    let spent=0, inherited=0, peak=0, next=null;
    const totals=lib.chapters.map(() => 0), values=[], pinned=new Set();
    const previous=parent!==null && chapter>=0 ? overview(lib,parent,-1,null,protect) : null;
    if (previous) for (const i of previous.values) if (lib.owner[i]===chapter) pinned.add(i);
    for (const block of lib.blocks) {
      if (chapter>=0 && block.chapter!==chapter) continue;
      const active=pinned.has(block.items[0]);
      const newPeak=Math.max(peak,totals[block.chapter]+block.cost);
      if (!active && (spent+block.cost>budget || (chapter<0 && protect!==null && newPeak>protect))) {
        next=spent+block.cost;
        break;
      }
      peak=newPeak;
      totals[block.chapter]+=block.cost;
      spent+=block.cost;
      values.push(...block.items);
      if (active) inherited+=block.cost;
    }
    values.sort((a,b) => a-b);
    const excerpts=[];
    for (const i of values) {
      const old=excerpts.at(-1);
      if (old && old.last+1===i && lib.owner[old.last]===lib.owner[i] && old.pinned===pinned.has(i)) old.last=i;
      else excerpts.push({first:i,last:i,chapter:lib.owner[i],pinned:pinned.has(i)});
    }
    for (const item of excerpts) {
      item.start=lib.spans[item.first][0]; item.end=lib.spans[item.last][1];
      item.text=lib.book.text.slice(item.start,item.end);
    }
    return {spent,values,excerpts,next,peak,inherited,pinned,totals,overrun:Math.max(0,spent-budget)};
  }
  root.VectorReader = Object.freeze({load,search,grow,open,overview,terms});
})(globalThis);
