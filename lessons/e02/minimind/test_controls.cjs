const fs=require("fs"), vm=require("vm"), assert=require("assert").strict;
const file=fs.readFileSync(process.argv[2],"utf8");
const script=file.match(/<script>([\s\S]*?)<\/script>/)[1];
const fake = (dataset={}) => ({dataset, classList:{toggle(){}}, setAttribute(k,v){this[k]=v}});
const elements={}, controls={};
for(const m of file.matchAll(/<[^>]* id="([^"]+)"[^>]*>/g)){
 const [raw,id]=m; elements[id]={...fake(),value:raw.match(/ value="([^"]+)"/)?.[1]};
}
for(const k of ["lang","s","mode","pair","case"]){
 let lst=Array.from(file.matchAll(new RegExp(' data-'+k+'="([^"]+)"','g')),m=>fake({[k]:m[1]}));
 controls['[data-'+k+']']=lst;controls['button[data-'+k+']']=lst;
}
elements.case.value='float16-64x1024-s1';
const doc={documentElement:{dataset:{}},getElementById:id=>elements[id],querySelectorAll:c=>controls[c],querySelector:()=>fake()};
const box={document:doc};vm.runInNewContext(script, box);
assert.equal(elements.pairValue.textContent,'AB · +1.764 µs');
controls['[data-lang]'][1].onclick();
assert.equal(doc.documentElement.lang,'en');
assert.equal(controls['[data-case]'].filter(c=>!c.hidden).length,1);
for(const c of controls['[data-case]']){
 elements.case.value=c.dataset.case; elements.case.onchange();
 assert(!c.hidden);assert.equal(controls['[data-case]'].filter(c=>!c.hidden).length,1);
}
let st=JSON.parse(fs.readFileSync(require('path').resolve(require('path').dirname(process.argv[2]),"results.json"))).minimind_native_vs_triton;
for (const i of [0,1]){
 controls['[data-s]'][i].onclick();const key=i?'512':'128';assert.equal(doc.documentElement.dataset.len,key);
 controls['[data-mode]'][1].onclick();assert.equal(elements.gain.textContent,i?'+0.4725%':'+0.3417%');
 controls['[data-mode]'][2].onclick();assert.equal(elements.gain.textContent,i?'+7.8150%':'+8.0218%');
 for(const a of [0,1,2,5,10,15,20]){
    elements.f.value=String(a);elements.f.oninput();
    const k=st[key].rmsnorm.speedup;
    assert.equal(elements.gain.textContent,'+'+(100*(1/(1-a/100+a/(100*k))-1)).toFixed(4)+'%');
 }
 for(const j of Array.from({length:30},(_,j)=>j)){
  controls['[data-pair]'][i*30+j].onclick();const d=st[key].prefill.delta[j];
  assert.equal(elements.pairValue.textContent,(j%2?'BA':'AB')+' · '+(d>0?'+':'')+d.toFixed(3)+' µs');
 }
}
elements.jump.onclick();assert.equal(elements.pairValue.textContent,"AB · -293.290 µs");
controls['[data-lang]'][0].onclick();assert.equal(doc.documentElement.lang,'zh-CN');
console.log('PASS · Local JavaScript unit test with stub elements. Two languages, both lengths, 60 paired values, 10 trace selectors, slider endpoints and presets.');
