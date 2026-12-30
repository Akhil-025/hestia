const vm = require('node:vm'), fs = require('node:fs'), assert = require('node:assert/strict');
const events = {}, removed = [], keys = [];
const ctx = {URL, location: {origin:'https://example.invalid'},
  self: {addEventListener:(k,f)=>events[k]=f,clients:{claim:async()=>{}}},
  caches:{keys:async()=>['another-app','hestia-shell-v12','hestia-shell-v13','hestia-data-v2','hestia-data-v1'],
          delete:async k=>removed.push(k),open:async()=>({put:k=>keys.push(k)})},
  fetch:async()=>({ok:true,redirected:false,clone:()=>({})})};
vm.runInNewContext(fs.readFileSync('static/sw.js','utf8'),ctx);
(async()=>{
  let pending;
  events.activate({waitUntil:p=>pending=p});
  await pending;
  assert.deepEqual(removed,['hestia-shell-v12','hestia-data-v1']);
  for(const query of ['refresh=1&limit=10','limit=10&refresh=2','refresh=a&limit=10&refresh=b']){
    events.fetch({request:{method:'GET',url:ctx.location.origin+'/api/history?'+query},respondWith:p=>pending=p});
    await pending;
  }
  assert.deepEqual(keys,Array(3).fill('/api/history?limit=10'));
  console.log('PASS',removed,keys);
})().catch(e=>{console.error(e);process.exitCode=1});
