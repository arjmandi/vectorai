/* Offline parity runs under Node. No packages, network or server. */
"use strict";
const fs=require("node:fs");
require("./reader.js");
const api=globalThis.VectorReader;
const cases=JSON.parse(fs.readFileSync(0,"utf8"));
let checks=0, intervals=0, views=0;
function check(ok,src,why) {
  ++checks;
  if (!ok) throw Error(src.book.key+" "+why);
}
function near(a,b) {return Math.abs(a-b)<1e-8;}
for (const data of cases) {
  const x = api.load(data.book);
  for (const [q,scores,stable,picks] of data.queries) {
    const s = api.search(x,q);
    check(s.matches.length===scores.length,x,"match count "+q);
    check(stable===s.stable,x,"rank bound "+q);
    for (let j=0;j<scores.length;++j) {
      check(s.matches[j].id===scores[j][0] && near(s.matches[j].score,scores[j][1]),x,"rank "+q);
    }
    for (const [chapter,anchor,offset,caps,plans] of picks) {
      const p=api.grow(x,s,chapter);
      check(p.anchor===anchor && p.offset===offset,x,"anchor "+q);
      check(p.caps.join()===caps.join(),x,"blocks "+q);
      for (const [b,precise,amount,a,z,credit,upper] of plans) {
        const ans=api.open(x,p,b,precise);
        ++intervals;
        check(ans.used===amount && ans.start===a && ans.end===z,x,"offsets "+q+" "+b);
        check(near(ans.credit,credit) && near(ans.upper,upper),x,"bounds "+q+" "+b);
        check(ans.text===x.book.text.slice(a,z),x,"text "+q);
      }
    }
  }
  for (const [budget,chapter,parent,protect,spent,inherit,ids] of data.overviews) {
    const v=api.overview(x,budget,chapter,parent,protect);
    ++views;
    check(v.spent===spent && v.inherited===inherit,x,"overview "+chapter+" "+budget);
    check(v.values.join()===ids.join(),x,"membership "+chapter+" "+budget);
    const all=v.excerpts.map(e => e.text).join(" ").trim().split(/\s+/).filter(Boolean);
    check(all.length===spent,x,"displayed words "+chapter);
  }
}
process.stdout.write(JSON.stringify({books:cases.length,checks,intervals,views}));
