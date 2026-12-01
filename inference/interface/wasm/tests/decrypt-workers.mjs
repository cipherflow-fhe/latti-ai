// Feed the same accepted native ciphertext archive to fresh browser sessions.
// Only decryption varies; this test never substitutes plaintext for ciphertext.
import {mkdir,readFile,writeFile,rename,symlink} from 'node:fs/promises';
import {spawn} from 'node:child_process';
import {createWriteStream} from 'node:fs';
import path from 'node:path';
import {browserHarness} from './browser-harness.mjs';

const source=path.resolve(process.env.LATTI_DECRYPT_SOURCE||'/tmp/latti-retina-crypto-default4-20261201');
const base=path.resolve(process.env.LATTI_DECRYPT_ROOT||'/tmp/latti-retina-decrypt-workers-20261201');
const repo=path.resolve(import.meta.dirname,'../../../..'),python=process.env.PYTHON||'python3';
const accepted=JSON.parse(await readFile(source+'/summary.json','utf8')),keys=JSON.parse(await readFile(source+'/keys.json','utf8'));
if(accepted.status!=='passed'||accepted.ratio!=='0.9'||accepted.comparison.max_abs_error>=0.1)throw Error('A passed split=0.9 native acceptance is required');
const task=JSON.parse(await readFile(source+'/task/artifact-manifest.json','utf8'));
await mkdir(base,{recursive:true});
for(const decryptWorkers of [1,2,4]){
 const root=base+'/workers-'+decryptWorkers;await mkdir(root,{recursive:true});await symlink(source+'/prepared',root+'/prepared');
 const save=(name,value)=>writeFile(root+'/'+name,JSON.stringify(value,null,2)+'\n');
 const summary={status:'running',ratio:'0.9',decryptWorkers,source,scope:'WASM decryption of the same accepted native GPU runtime_lazy archive',stages:[],startedAt:new Date().toISOString()};
 const h=await browserHarness(root,{'/source/':source,'/raw/':accepted.raw});const wasm={};
 try{
  await h.page.exposeFunction('stage',async name=>{
   summary.stages.push({name,at:Date.now()});await h.beginPhase(name);console.log(decryptWorkers,name);
  });
  await h.page.exposeFunction('metric',save);
  await h.page.exposeFunction('wasmMetric',p=>{const stage=summary.stages.at(-1)?.name||'startup',entry=wasm[stage]??={coordinator:0,pool:0};entry.coordinator=Math.max(entry.coordinator,p.wasmBytes||0);entry.pool=Math.max(entry.pool,p.decryptPool?.wasmBytes||0);});
  await h.page.exposeFunction('upload',async entries=>{
   const dir=root+'/results';await mkdir(dir,{recursive:true});
   for(const [name,id]of entries){if(path.basename(name)!==name)throw Error('Unsafe result name');await rename(root+'/'+id,dir+'/'+name);}
  });
  const result=await h.page.evaluate(async({decryptWorkers,keys,taskEntry})=>{
   const {openBrowserClient}=await import('/dist/index.js'),root=await navigator.storage.getDirectory();
   const at=async(dir,name)=>{const p=name.split('/');for(const n of p.slice(0,-1))dir=await dir.getDirectoryHandle(n,{create:true});return dir.getFileHandle(p.at(-1),{create:true});};
   const download=async(dir,name,url)=>{const r=await fetch(url);if(!r.ok)throw Error(url);const f=await at(dir,name);await r.body.pipeTo(await f.createWritable());return f;};
   const read=async f=>JSON.parse(await(await f.getFile()).text());
   const task=await root.getDirectoryHandle('task',{create:true});
   for(const name of ['task_config.json','ckks_parameter.json','task_manifest.json','task_signature.json','key_requirements.json','input_contract.json'])await download(task,name,'/source/task/'+taskEntry+'/provisioner/'+name);
   const keyDirectory=await root.getDirectoryHandle('keys',{create:true}),profile=await keyDirectory.getDirectoryHandle(keys.profileId,{create:true});
   for(const name of ['manifest.json','secret/full_context.bin','public/manifest.json'])await download(profile,name,'/source/keys/'+keys.profileId+'/'+name);
   const output=await download(root,'output.zip','/source/output.zip'),batch=await root.getDirectoryHandle('input-batch',{create:true});
   const inputMeta=await(await fetch('/source/input-batch.json')).json(),cases=(await(await fetch('/source/prepared/inputs.json')).json()).samples;
   const manifest=await download(batch,'manifest.json','/source/input-batch.json'),entries=await at(batch,inputMeta.entries),w=await entries.createWritable();
   for(const sample of cases)await w.write(JSON.stringify({case_id:sample.case_id})+'\n');await w.close();
   const client=await openBrowserClient({clientDirectory:task,keyDirectory,onProgress:wasmMetric});
   try{
    await stage('restore');const restored=await client.restore();if(restored.keyIdentity!==keys.keyIdentity)throw Error('Restored identity differs');
    const config=await read(await task.getFileHandle('task_config.json')),rounds=[];let results;
    for(let round=1;round<=2;round++){
     await stage('decrypt-round'+round);const start=performance.now();
     // Omit the option for four Workers so this path verifies the API default.
     results=await client.decryptBatch({mode:'server',outputName:config.task_output_id[0],inputFile:output,inputBatch:{directory:batch,manifest},...(decryptWorkers===4?{}:{decryptWorkers})});
     rounds.push({round,apiWallMs:performance.now()-start,timings:results.timings});
     if(results.count!=='10'||results.timings.decryptWorkers!==decryptWorkers||decryptWorkers>1&&(results.timings.pool.workers!==decryptWorkers||results.timings.pool.peakOutstanding>decryptWorkers))throw Error('Decrypt count/window/default differs');
     await metric('timings-round'+round+'.json',rounds.at(-1));
     if(round===1)for await(const file of results.directory.values())await results.directory.removeEntry(file.name,{recursive:file.kind==='directory'});
    }
    await stage('export-results');const transfers=[];
    for await(const file of results.directory.values())if(file.kind==='file'){
     const id=crypto.randomUUID()+'.bin',r=await fetch('/artifact/'+id,{method:'POST',body:await file.getFile()});if(!r.ok)throw Error('Transfer failed');transfers.push([file.name,id]);
    }
    await upload(transfers);return {count:10,rounds,keyIdentity:restored.keyIdentity};
   }finally{await client.close();}
  },{decryptWorkers,keys,taskEntry:task.entry});
  await save('workflow.json',result);
  const stream=createWriteStream(root+'/compare.log'),child=spawn(python,[repo+'/inference/interface/wasm/tests/raw-batch-native.py','compare','--root',root,'--model',accepted.model],{env:{...process.env,OMP_NUM_THREADS:'8',OPENBLAS_NUM_THREADS:'8'}});
  child.stdout.pipe(stream,{end:false});child.stderr.pipe(stream,{end:false});
  try{await new Promise((resolve,reject)=>{child.once('error',reject);child.once('close',code=>code===0?resolve():reject(Error('Independent output comparison failed')));});}finally{await new Promise(resolve=>stream.end(resolve));}
  summary.workflow=result;summary.comparison=JSON.parse(await readFile(root+'/comparison.json','utf8'));summary.status='passed';
 }catch(error){summary.status='failed';summary.error=error.message;process.exitCode=1;console.error(error);}
 finally{await h.close();summary.finishedAt=new Date().toISOString();await save('summary.json',summary);await save('memory.json',{rss:h.rss,phases:h.phaseMetrics});await save('wasm-peaks.json',wasm);}
 if(summary.status!=='passed')break;
}
