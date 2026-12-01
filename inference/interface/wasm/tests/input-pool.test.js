import test from 'node:test';
import assert from 'node:assert/strict';

test('ordered input window overlaps jobs but retains at most one unconsumed result per lane',async()=>{
 const {orderedInputs}=await import('../src/input-pool.js');
 let active=0,peak=0,produced=0,consumed=0;
 const metrics={peakOutstanding:0};
 async function* source(){for(let i=0;i<9;i++){produced++;yield i;}}
 const values=[];
 for await(const {task,result}of orderedInputs(source(),async(i,lane)=>{
  active++;peak=Math.max(peak,active);await new Promise(r=>setTimeout(r,i===0?20:2));active--;
  return {value:i*3,lane};
 },4,metrics)){
  assert.ok(produced-consumed<=4);values.push([task,result.value]);consumed++;
  await new Promise(r=>setTimeout(r,2));
 }
 assert.deepEqual(values,[[0,0],[1,3],[2,6],[3,9],[4,12],[5,15],[6,18],[7,21],[8,24]]);
 assert.ok(peak>1&&peak<=4);assert.equal(metrics.peakOutstanding,4);
});

test('ordered input window propagates a failed job and closes its source',async()=>{
 const {orderedInputs}=await import('../src/input-pool.js');let released=false,seen=0;
 async function* source(){try{for(let i=0;i<10;i++)yield i;}finally{released=true;}}
 await assert.rejects(async()=>{
  for await(const value of orderedInputs(source(),async i=>{if(i===1)throw Error('input failed');return i;},2,{peakOutstanding:0}))seen++;
 },/input failed/);
 assert.equal(seen,1);assert.equal(released,true);
});
