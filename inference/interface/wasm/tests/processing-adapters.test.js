import test from 'node:test';
import assert from 'node:assert/strict';
import {processing as retina} from '../src/tasks/retina/raw-postprocess.js';
import {processing as cifar} from '../src/tasks/cifar10/postprocess.js';
import {processing as images} from '../src/tasks/cifar10/preprocess.js';

function directory(entries={}) {
 const files=new Map(Object.entries(entries));
 const handle=name=>({kind:'file',name,getFile:async()=>new File([files.get(name)],name),createWritable:async()=>{
  const chunks=[];return {write:async chunk=>{chunks.push(chunk);},close:async()=>files.set(name,new Blob(chunks)),abort:async()=>{}};
 }});
 return {async *values(){for(const name of files.keys())yield handle(name);},async getFileHandle(name,{create=false}={}){
  if(!files.has(name)){if(!create)throw new DOMException('Not found','NotFoundError');files.set(name,'');}return handle(name);
 }};
}
async function run(adapter,options){
 const {processingIO}=await import('../src/processing-io.js'),io=processingIO(directory());
 const {jobs,context,state}=await adapter.prepareBatch(options,io),results=[];
 for(const job of jobs)results.push(await adapter.processSample(job,context,io));
 return adapter.finishBatch(results,state,io);
}
test('Retina lifecycle preserves tied AUC, filename ordering and finite logits checks',async()=>{
 const options={inputDirectory:directory({'d.csv':'2,0','b.csv':'0,0','c.csv':'0,2','a.csv':'0,0'}),
  labelFile:new File(['filename,label\nd.jpg,1\nc.jpg,1\nb.jpg,0\na.jpg,0\n'],'labels')};
 const result=await run(retina,options);
 assert.equal(result.total,4);assert.equal(result.correct,3);assert.equal(result.auc,0.5);assert.equal(result.sensitivity,0.5);
 assert.equal(await(await result.predictionsFile.getFile()).text(),'filename,label,prediction,correct\na.jpg,0,0,1\nb.jpg,0,0,1\nc.jpg,1,1,1\nd.jpg,1,0,0\n');
 await assert.rejects(run(retina,{...options,inputDirectory:directory({'d.csv':'2,0','b.csv':'NaN,0','c.csv':'0,2','a.csv':'0,0'})}),/finite logits/);
});
test('classification lifecycle validates binary descriptors and keeps first-index tie semantics',async()=>{
 const bytes=new Uint8Array(80),view=new DataView(bytes.buffer);view.setFloat64(8,4,true);view.setFloat64(16,4,true);
 const entry={case_id:'a',path:'a.bin',role:'plaintext',format:'raw',dtype:'float64',shape:[1,10],byte_order:'little',order:'C',bytes:'80'};
 const input=record=>directory({'a.bin':bytes,'manifest.json':JSON.stringify({state:'committed',count:'1',entries:'entries.jsonl'}),'entries.jsonl':JSON.stringify(record)+'\n'});
 const options={inputDirectory:input(entry),labelFile:new File(['{"case_id":"a","label":1}\n'],'labels')};
 const result=await run(cifar,options);assert.equal(result.correct,1);assert.equal(result.accuracy,1);
 const row=JSON.parse((await(await result.report.getFile()).text()).trim());assert.equal(row.prediction,1);assert.equal(row.logits[2],4);
 await assert.rejects(run(cifar,{...options,inputDirectory:input({...entry,sha256:'0'.repeat(64)})}),/SHA-256/);
 await assert.rejects(run(cifar,{...options,inputDirectory:input({...entry,bytes:'79'})}),/size mismatch/);
});
test('image batch preflight rejects duplicate basenames before decoding',async()=>{
 const io={check:()=>{}};
 await assert.rejects(images.prepareBatch({inputDirectory:directory({'a.png':'','a.jpg':''})},io),/Duplicate/);
 await assert.rejects(images.prepareBatch({inputDirectory:directory()},io),/Empty/);
 const {jobs}=await images.prepareBatch({inputDirectory:directory({'z.png':'','a.jpg':''})},io);
 assert.deepEqual(jobs.map(j=>j.name),['a.bin','z.bin']);
});
