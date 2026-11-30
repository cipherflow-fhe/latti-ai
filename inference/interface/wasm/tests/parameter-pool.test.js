import test from 'node:test';
import assert from 'node:assert/strict';
import {openParameterPool} from '../src/parameter-pool.js';

for(const workers of [2,4,8])test(`${workers} crypto lanes preserve requests and bound materialization/results`,async()=>{
 const Native=globalThis.Worker;let instances=0,stopped=0,activeReads=0,maxReads=0,activeCrypto=0,maxCrypto=0;
 class FakeWorker {
  constructor(){this.ordinal=instances++;}
  postMessage(message){
   if(message.type==='init'){queueMicrotask(()=>this.onmessage({data:{id:message.id,result:{keyIdentity:'same'}}}));return;}
   activeCrypto++;maxCrypto=Math.max(maxCrypto,activeCrypto);
   setTimeout(()=>{activeCrypto--;this.onmessage({data:{id:message.id,result:{bytes:new Uint8Array([message.bytes[0],this.ordinal]),timings:{encryptMs:1}}}});},15);
  }
  terminate(){stopped++;}
 }
 globalThis.Worker=FakeWorker;
 const producer={async value(_,flat){activeReads++;maxReads=Math.max(maxReads,activeReads);await new Promise(resolve=>setTimeout(resolve,2));activeReads--;return new Uint8Array([flat,0,0,0,0,0,0,0]);}};
 let pool;
 try {
  pool=await openParameterPool({plan:[{id:'weight',count:workers*2,slots:1,level:0,scale:1}],workers,producer,key:{},signal:new AbortController().signal});
  const values=[];for(let i=0;i<workers*2;i++)values.push([...await pool.value(0,i)]);
  assert.deepEqual(values,Array.from({length:workers*2},(_,i)=>[i,i%workers]));assert.equal(maxReads,1);assert.ok(maxCrypto>1&&maxCrypto<=workers);
  assert.equal(pool.metrics.peakOutstanding,workers);assert.deepEqual(pool.metrics.completed,Array(workers).fill(2));assert.equal(pool.metrics.crypto.encryptMs,workers*2);
 }finally{pool?.close();globalThis.Worker=Native;}
 assert.equal(stopped,workers);
});

test('default pool uses four Workers and cancellation terminates all of them',async()=>{
 const Native=globalThis.Worker,controller=new AbortController();let stopped=0;
 class FakeWorker{postMessage(message){if(message.type==='init')queueMicrotask(()=>this.onmessage({data:{id:message.id,result:{}}}));}terminate(){stopped++;}}
 globalThis.Worker=FakeWorker;let pool;
 try{
  pool=await openParameterPool({plan:[{id:'weight',count:4,slots:1,level:0,scale:1}],producer:{value:async()=>new Uint8Array(8)},key:{},signal:controller.signal});
  const first=pool.value(0,0);assert.equal(pool.metrics.workers,4);controller.abort();await assert.rejects(first,/closed|cancelled/i);assert.equal(stopped,4);
 }finally{pool?.close();globalThis.Worker=Native;}
});
