import test from 'node:test';
import assert from 'node:assert/strict';
import {openSetupKeyPool} from '../src/setup-key-pool.js';

test('bootstrap lanes preserve ordered chunks and bound keys in flight',async()=>{
 const Native=globalThis.Worker;let stopped=0;const calls=[];
 class FakeWorker{
  postMessage(message){calls.push(message.type);let result;
   if(message.type==='init')result={profileId:message.profileId};
   if(message.type==='generate'){this.element=message.element;this.next=2;result={element:this.element,chunk:new Uint8Array([Number(this.element),1])};}
   if(message.type==='next'){result=this.next++===2?{element:this.element,chunk:new Uint8Array([2,3])}:{element:this.element,done:true,timings:{generationMs:2}};}
   queueMicrotask(()=>this.onmessage({data:{id:message.id,result}}));
  }
  terminate(){stopped++;}
 }
 globalThis.Worker=FakeWorker;let pool;
 try{
  pool=await openSetupKeyPool({workers:2,parameters:'test',profileId:'p',secret:new Uint8Array([1]),elements:['1','2','3','4'],keyBytes:'4',signal:new AbortController().signal});
  for(let i=0;i<4;i++){const a=await pool.read(i,0n,3n),b=await pool.read(i,3n,1n);assert.deepEqual([...a,...b],[i+1,1,2,3]);}
  assert.deepEqual(pool.metrics.completed,[2,2]);assert.equal(pool.metrics.peakKeys,2);assert.equal(pool.metrics.crypto.generationMs,8);assert.equal(pool.metrics.peakChunkBytes,2);
  assert.deepEqual(pool.metrics.phases.bootstrap.lanes.map(lane=>lane.generationMs),[4,4]);
  assert.ok(pool.metrics.phases.bootstrap.wallMs>0);
 }finally{pool?.close();globalThis.Worker=Native;}
 assert.equal(stopped,2);
});

test('bootstrap cancellation rejects pending chunks and terminates all lanes',async()=>{
 const Native=globalThis.Worker,controller=new AbortController();let stopped=0;
 class FakeWorker {postMessage(message){if(message.type==='init')queueMicrotask(()=>this.onmessage({data:{id:message.id,result:{}}}));}terminate(){stopped++;}}
 globalThis.Worker=FakeWorker;let pool;
 try{
  pool=await openSetupKeyPool({workers:4,parameters:'test',profileId:'p',secret:new Uint8Array([1]),elements:['1','2','3','4'],keyBytes:'4',signal:controller.signal});
  const read=pool.read(0,0n,4n);controller.abort();await assert.rejects(read,/closed|cancelled/i);assert.equal(stopped,4);
 }finally{pool?.close();globalThis.Worker=Native;}
});

test('residual and bootstrap reuse the same lanes and account for both phases',async()=>{
 const Native=globalThis.Worker;let created=0;const roles=[];
 class FakeWorker{
  constructor(){created++;}
  postMessage(message){let result={};
   if(message.type==='init')roles.push(message.role);
   if(message.type==='generate'){this.element=message.element;result={element:this.element,chunk:new Uint8Array([Number(this.element)])};}
   if(message.type==='next')result={element:this.element,done:true,timings:{generationMs:1}};
   queueMicrotask(()=>this.onmessage({data:{id:message.id,result}}));
  }
  terminate(){}
 }
 globalThis.Worker=FakeWorker;let pool;
 try{
  pool=await openSetupKeyPool({workers:2,parameters:'p',profileId:'p',role:'residual',secret:new Uint8Array([1]),elements:['1','2','3'],keyBytes:'1',signal:new AbortController().signal});
  await assert.rejects(pool.initialize({role:'bootstrap'}),/pending keys/);
  for(let i=0;i<3;i++)assert.deepEqual([...await pool.read(i,0n,1n)],[i+1]);
  await pool.initialize({role:'bootstrap',secret:new Uint8Array([2]),elements:['4','5'],keyBytes:'1'});
  for(let i=0;i<2;i++)assert.deepEqual([...await pool.read(i,0n,1n)],[i+4]);
  assert.equal(created,2);assert.deepEqual(roles,['residual','residual','bootstrap','bootstrap']);
  assert.deepEqual(pool.metrics.phases.residual.completed,[2,1]);assert.deepEqual(pool.metrics.phases.bootstrap.completed,[1,1]);assert.deepEqual(pool.metrics.completed,[3,2]);
  assert.deepEqual(pool.metrics.phases.residual.lanes.map(lane=>lane.generationMs),[2,1]);
  assert.deepEqual(pool.metrics.phases.bootstrap.lanes.map(lane=>lane.generationMs),[1,1]);
 }finally{pool?.close();globalThis.Worker=Native;}
});

test('bootstrap pool streams an RLK body before GLKs with their distinct lengths',async()=>{
 const Native=globalThis.Worker;
 class FakeWorker{
  postMessage(message){let result={};
   if(message.type==='generate'){this.element=message.element;result={element:this.element,chunk:new Uint8Array(Number(message.keyBytes)).fill(7)};}
   if(message.type==='next')result={element:this.element,done:true,timings:{generationMs:1}};
   queueMicrotask(()=>this.onmessage({data:{id:message.id,result}}));
  }
  terminate(){}
 }
 globalThis.Worker=FakeWorker;let pool;
 try{
  pool=await openSetupKeyPool({workers:2,parameters:'p',profileId:'p',secret:new Uint8Array([1]),elements:['rlk','1','2'],keyBytes:'12',signal:new AbortController().signal});
  assert.equal(pool.keySize(0),'4');assert.equal(pool.keySize(1),'12');
  assert.equal((await pool.read(0,0n,4n)).byteLength,4);
  for(let i=1;i<3;i++)assert.equal((await pool.read(i,0n,12n)).byteLength,12);
  assert.deepEqual(pool.metrics.completed,[2,1]);assert.equal(pool.metrics.peakKeys,2);
 }finally{pool?.close();globalThis.Worker=Native;}
});
