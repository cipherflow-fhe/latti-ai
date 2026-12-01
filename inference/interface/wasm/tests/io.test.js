import test from 'node:test';
import assert from 'node:assert/strict';
import {cleanupAfter} from '../src/io.js';

test('cleanup drains every action while preserving the first operation error',async()=>{
  const original=Object.assign(new Error('write failed'),{code:'OPFS_QUOTA_EXCEEDED'}),visited=[];
  await cleanupAfter(original,[
    async()=>{visited.push(1);throw new Error('residual latti-jobs/job-a');},
    async()=>{visited.push(2);},
    async()=>{visited.push(3);throw new Error('residual external/job-a');},
  ]);
  assert.deepEqual(visited,[1,2,3]);
  assert.equal(original.code,'OPFS_QUOTA_EXCEEDED');
  assert.match(original.message,/^write failed; cleanup: .*latti-jobs\/job-a.*external\/job-a/);
  assert.equal(original.cleanupFailed,true);
});

test('cleanup failure after successful work is observable',async()=>{
  await assert.rejects(cleanupAfter(undefined,[async()=>{throw new Error('residual job-b');}]),
    error=>error.code==='OPFS_CLEANUP_FAILED'&&error.message.includes('residual job-b'));
});

test('native DOMException retains its identity and quota error when cleanup fails',async()=>{
  const original=new DOMException('disk full','QuotaExceededError');
  await cleanupAfter(original,[async()=>{throw new DOMException('directory locked','InvalidStateError');}]);
  assert.equal(original.name,'QuotaExceededError');
  assert.equal(original.code,22);
  assert.equal(original.cleanupFailed,true);
  assert.match(original.message,/^disk full; cleanup: directory locked$/);
});

test('a committed default output survives a subsequent client startup; incomplete jobs are removed',async()=>{
  const {cleanupOrphanJobs}=await import('../src/io.js');
  const original=globalThis.navigator,removed=[];
  const job=(name,state)=>({name,kind:'directory',getDirectoryHandle:async name=>{
    if(name!=='output')throw Object.assign(new Error('missing'),{name:'NotFoundError'});
    return {getFileHandle:async()=>({getFile:async()=>new File([JSON.stringify({state,schema:'latti-ai.browser-runner.v1'})],'manifest.json')})};
  }});
  Object.defineProperty(globalThis,'navigator',{configurable:true,value:{storage:{getDirectory:async()=>({getDirectoryHandle:async()=>({
    async *values(){yield job('runner-bundle','committed');yield job('interrupted','pending');},
    removeEntry:async name=>removed.push(name),
  })})}}});
  try{await cleanupOrphanJobs();assert.deepEqual(removed,['interrupted']);}
  finally{Object.defineProperty(globalThis,'navigator',{configurable:true,value:original});}
});

test('streaming pump writes directly to the selected target and retains its final SHA-256',async()=>{
  const {pump}=await import('../src/io.js');
  const events=[{type:'begin-output',outputId:'eval'},
    {type:'write-chunk',outputId:'eval',offset:'0',chunk:new Uint8Array([1,2,3])},
    {type:'end-output',outputId:'eval',bytes:'3',sha256:'a'.repeat(64)},{type:'done'}];
  let opened=0,closed=0;const writes=[];
  const handle={createWritable:async()=>{opened++;return {write:async bytes=>writes.push([...bytes]),close:async()=>closed++,abort:async()=>{}};},getFile:async()=>({size:3})};
  const core=operation=>({data:operation==='start'?'id':events.shift()});
  const outputs=await pump(core,'setup',[],{getFileHandle(){throw Error('Unexpected intermediate file');}},{},()=>{},()=>{},
    {target:async id=>{assert.equal(id,'eval');return handle;},requireSHA256:true});
  assert.equal(opened,1);assert.equal(closed,1);assert.deepEqual(writes,[[1,2,3]]);
  assert.equal(outputs.get('eval').sha256,'a'.repeat(64));assert.equal(outputs.get('eval').handle,handle);
});

test('streaming pump rejects a missing final digest before publishing output',async()=>{
  const {pump}=await import('../src/io.js');let aborted=false;
  const events=[{type:'begin-output',outputId:'eval'},{type:'end-output',outputId:'eval',bytes:'0'}, {type:'error'}];
  const core=operation=>({data:operation==='start'?'id':events.shift()});
  const handle={createWritable:async()=>({abort:async()=>{aborted=true;},close:async()=>{throw Error('Published invalid output');}})};
  await assert.rejects(pump(core,'setup',[],{}, {},()=>{},()=>{},{target:async()=>handle,requireSHA256:true}),/Missing streaming output/);
  assert.equal(aborted,true);
});

test('sync abort returning void preserves the original write failure',async()=>{
  const {pump}=await import('../src/io.js');let closed=false;
  const handle={async createSyncAccessHandle(){return {truncate(){},write(){throw new Error('injected sync write');},close(){closed=true;}};}};
  const events=[{type:'begin-output',outputId:'eval'},{type:'write-chunk',outputId:'eval',offset:'0',chunk:new Uint8Array([1])},{type:'error'}];
  const core=operation=>({data:operation==='start'?'id':events.shift()});
  await assert.rejects(pump(core,'setup',[],{}, {},()=>{},()=>{},{target:async()=>handle,ioMode:'auto'}),/injected sync write/);
  assert.equal(closed,true);
});

test('sync streaming yields to cancellation messages before consuming the next chunk',async()=>{
  const {pump}=await import('../src/io.js');let cancelled=false,aborted=false,pulls=0;
  const handle={async createSyncAccessHandle(){return {
    truncate(){},write(bytes){const until=performance.now()+35;while(performance.now()<until){}return bytes.length;},
    close(){aborted=true;},
  };}};
  const events=[{type:'begin-output',outputId:'ciphertext'},
    {type:'write-chunk',outputId:'ciphertext',offset:'0',chunk:new Uint8Array([1])}];
  const core=operation=>{
    if(operation==='start')return {data:'id'};
    if(operation==='cancel')return {data:{type:'cancelled'}};
    pulls++;if(!events.length)throw Error('Read past cancellation');return {data:events.shift()};
  };
  await assert.rejects(pump(core,'encrypt',[],{}, {},()=>{if(cancelled)throw Error('cancelled');},
    ()=>setTimeout(()=>{cancelled=true;},0),{target:async()=>handle,ioMode:'auto'}),/cancelled/);
  assert.equal(pulls,2);assert.equal(aborted,true);
});
