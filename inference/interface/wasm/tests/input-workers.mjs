// Compare fresh browser sessions; reuse accepted model/keys/parameters, but
// generate new input ciphertexts and execute all native outputs for each count.
import {mkdir,readFile,writeFile,symlink,rename} from 'node:fs/promises';
import {createWriteStream} from 'node:fs';
import {spawn,execFile} from 'node:child_process';
import path from 'node:path';
import {browserHarness} from './browser-harness.mjs';

const source=path.resolve(process.env.LATTI_INPUT_SOURCE||'/tmp/latti-retina-input-pool-20261201');
const base=path.resolve(process.env.LATTI_INPUT_ROOT||'/tmp/latti-retina-input-workers-20261201');
const repo=path.resolve(import.meta.dirname,'../../../..'),python=process.env.PYTHON||'python3';
const accepted=JSON.parse(await readFile(source+'/summary.json','utf8'));
if(accepted.status!=='passed'||accepted.ratio!=='0.9'||accepted.comparison.max_abs_error>=0.1)throw Error('A passed Retina split=0.9 source is required');
const keys=JSON.parse(await readFile(source+'/keys.json','utf8'));
const task=JSON.parse(await readFile(source+'/task/artifact-manifest.json','utf8'));
const counts=JSON.parse(process.env.LATTI_INPUT_WORKERS||'[1,2,4]');
if(!Array.isArray(counts)||counts.some(n=>![1,2,4].includes(n)))throw Error('Expected Worker counts 1, 2 or 4');
await mkdir(base,{recursive:true});
for(const inputWorkers of counts){
 const root=base+'/workers-'+inputWorkers;await mkdir(root,{recursive:true});
 for(const name of ['prepared','keys','bundle'])await symlink(source+'/'+name,root+'/'+name);
 await writeFile(root+'/keys.json',JSON.stringify(keys,null,2)+'\n');
 const summary={status:'running',ratio:'0.9',inputMode:'client_ciphertext',parameterMode:'encrypted_offline',loadingMode:'runtime_lazy',backend:'native GPU',inputWorkers,logicalSamples:10,physicalSamples:10,keyGenerationCount:0,keyRestoreCount:1,source,keys,raw:accepted.raw,model:accepted.model,stages:[],startedAt:new Date().toISOString()};
 const save=(name,data)=>writeFile(root+'/'+name,JSON.stringify(data,null,2)+'\n');
 const run=async(command,args,log)=>{
  const output=createWriteStream(root+'/'+log),child=spawn(command,args,{cwd:root,env:{...process.env,OMP_NUM_THREADS:'8',OPENBLAS_NUM_THREADS:'8'}});
  child.stdout.pipe(output,{end:false});child.stderr.pipe(output,{end:false});
  try{await new Promise((resolve,reject)=>{child.once('error',reject);child.once('close',code=>code===0?resolve():reject(Error(command+' failed: '+code)));});}
  finally{await new Promise(resolve=>output.end(resolve));}
 };
 const helper=operation=>run(python,[repo+'/inference/interface/wasm/tests/raw-batch-native.py',operation,'--root',root],operation+'.log');
 const h=await browserHarness(root,{'/source/':source,'/raw/':accepted.raw});const wasm={};let sampler,querying=false,gpuPeak=0;
 try{
  await h.page.exposeFunction('stage',async name=>{
   const last=summary.stages.at(-1);if(last)last.durationMs=Date.now()-last.startedMs;
   summary.stages.push({name,startedMs:Date.now()});await h.beginPhase(name);await save('summary.json',summary);console.log(inputWorkers,name);
  });
  await h.page.exposeFunction('metric',save);
  await h.page.exposeFunction('upload',async(name,transfers)=>{
   const dir=root+'/'+name;await mkdir(dir,{recursive:true});
   for(const [file,url]of transfers){const target=path.resolve(dir,file);if(!target.startsWith(dir+'/'))throw Error('Unsafe upload');await mkdir(path.dirname(target),{recursive:true});await rename(root+'/'+url,target);}
  });
  await h.page.exposeFunction('wasmMetric',p=>{
   const name=summary.stages.at(-1)?.name||'startup',entry=wasm[name]??={coordinatorWasmBytes:0,inputPoolWasmBytes:0};
   entry.coordinatorWasmBytes=Math.max(entry.coordinatorWasmBytes,p.wasmBytes||0);entry.inputPoolWasmBytes=Math.max(entry.inputPoolWasmBytes,p.inputPool?.wasmBytes||0);
  });
  await h.page.exposeFunction('native',async()=>{
   await rename(root+'/incoming/input.zip',root+'/input.zip');
   await helper('prepare-runner');
   sampler=setInterval(()=>{
    if(querying)return;querying=true;
    execFile('nvidia-smi',['--query-compute-apps=used_gpu_memory','--format=csv,noheader,nounits'],{encoding:'utf8',timeout:2000},(error,text)=>{
     querying=false;if(!error)gpuPeak=Math.max(gpuPeak,...text.trim().split('\n').map(Number).filter(Number.isFinite));
    });
   },250);
   try{await run('/usr/bin/time',['-v','-o',root+'/native-memory.txt',repo+'/build/tools/evaluate_browser_task',
    '--mode','server_provisioned_runner','--task-dir',root+'/bundle','--batch-manifest',root+'/native-inputs/batch.json',
    '--output-dir',root+'/ciphertexts','--evaluation-directory',root+'/keys/'+keys.profileId+'/public','--gpu','--go-memory-limit-mib','16384'],'native.log');}
   finally{clearInterval(sampler);}
   await save('native-gpu.json',{peakMiB:gpuPeak,samplingIntervalMs:250});await helper('zip-results');
  });
  const workflow=await h.page.evaluate(async({inputWorkers,keys,taskEntry})=>{
   const {openBrowserClient}=await import('/dist/index.js'),{postprocess_batch}=await import('/dist/tasks/retina/raw-postprocess.js');
   const root=await navigator.storage.getDirectory();
   const at=async(dir,name)=>{const parts=name.split('/');for(const p of parts.slice(0,-1))dir=await dir.getDirectoryHandle(p,{create:true});return dir.getFileHandle(parts.at(-1),{create:true});};
   const put=async(dir,name,data)=>{const f=await at(dir,name),w=await f.createWritable();await w.write(data);await w.close();return f;};
   const download=async(dir,name,url)=>{const r=await fetch(url);if(!r.ok)throw Error(url);const f=await at(dir,name);await r.body.pipeTo(await f.createWritable());return f;};
   const read=async f=>JSON.parse(await(await f.getFile()).text());
   const metadata=await root.getDirectoryHandle('public-task',{create:true});
   for(const n of ['task_config.json','ckks_parameter.json','input_contract.json','task_manifest.json','task_signature.json','key_requirements.json'])await download(metadata,n,'/source/task/'+taskEntry+'/provisioner/'+n);
   const keyDir=await root.getDirectoryHandle('owner-keys',{create:true}),profile=await keyDir.getDirectoryHandle(keys.profileId,{create:true});
   for(const n of ['manifest.json','secret/full_context.bin','public/manifest.json'])await download(profile,n,'/source/keys/'+keys.profileId+'/'+n);
   const pub=await download(root,'public_context.bin','/source/keys/public_context.bin');
   const runMeta=await(await fetch('/source/prefix-run/artifact-manifest.json')).json(),runDir=await root.getDirectoryHandle('prefix-run',{create:true});
   for(const n of Object.keys(runMeta.files))await download(runDir,n,'/source/prefix-run/'+n);
   const prefixRun={directory:runDir,manifest:await put(runDir,'artifact-manifest.json',JSON.stringify(runMeta))};
   const owner=await openBrowserClient({clientDirectory:metadata,keyDirectory:keyDir,onProgress:wasmMetric});
   let provider;
   const transfer=async handle=>{const id=crypto.randomUUID()+'.bin',f=await handle.getFile();for(let at=0;at<f.size;at+=64*1024*1024){const r=await fetch('/artifact/'+id,{method:'POST',headers:{'X-Latti-Append':at?'1':'0'},body:f.slice(at,at+64*1024*1024)});if(!r.ok)throw Error('Transfer failed');}return id;};
   const exportTree=async directory=>{const entries=[];for await(const e of directory.values())if(e.kind==='file')entries.push([e.name,await transfer(e)]);return entries;};
   try{
    await stage('restore');const restored=await owner.restore();if(restored.keyIdentity!==keys.keyIdentity)throw Error('Key identity differs');
    await metric('restore-timings.json',restored.timings);
    provider=await openBrowserClient({clientDirectory:metadata,keyDirectory:await root.getDirectoryHandle('public-only',{create:true}),onProgress:wasmMetric});
    await provider.importPublicContext({inputFile:pub});let inputBatch;const rounds=[];
    for(let round=1;round<=2;round++){
     await stage('encrypt-input-batch-round'+round);const start=performance.now();
     inputBatch=await provider.encryptBatch({mode:'server',run:prefixRun,inputWorkers});
     rounds.push({round,apiWallMs:performance.now()-start,timings:inputBatch.timings});
     await metric('input-timings-round'+round+'.json',rounds.at(-1));
     if(inputBatch.count!=='20'||inputBatch.timings.binding.sampleManifestsRead!==10||inputBatch.timings.binding.runManifestsRead!==1)throw Error('Input coverage/index reuse differs');
     if(inputWorkers>1&&inputBatch.timings.pool.peakOutstanding>inputWorkers)throw Error('Unbounded input window');
     if(round===1)for await(const e of inputBatch.directory.values())await inputBatch.directory.removeEntry(e.name,{recursive:e.kind==='directory'});
    }
    await stage('input-transport');await upload('incoming', [['input.zip',await transfer(inputBatch.archive.file)]]);
    await metric('input-batch.json',await read(inputBatch.manifest));await provider.close();provider=undefined;
    await stage('native-runner');await native();const output=await download(root,'output.zip','/artifact/output.zip');
    const config=await read(await metadata.getFileHandle('task_config.json'));
    await stage('decrypt-batch');const results=await owner.decryptBatch({mode:'server',outputName:config.task_output_id[0],inputFile:output,inputBatch});
    await metric('decrypt-timings.json',results.timings);await upload('results',await exportTree(results.directory));
    await stage('postprocess');const post=await root.getDirectoryHandle('post',{create:true}),labelFile=await download(root,'label.csv','/raw/label.csv');
    const {predictionsFile,...statistics}=await postprocess_batch({inputDirectory:results.directory,labelFile,outputDirectory:post});
    return {count:10,rounds,statistics,keyIdentity:restored.keyIdentity};
   }finally{await provider?.close();await owner.close();}
  },{inputWorkers,keys,taskEntry:task.entry});
  await save('workflow.json',workflow);
  await run(python,[repo+'/inference/interface/wasm/tests/raw-batch-native.py','compare','--root',root,'--model',accepted.model,'--raw',accepted.raw,'--workflow',root+'/workflow.json'],'compare.log');
  summary.workflow=workflow;summary.comparison=JSON.parse(await readFile(root+'/comparison.json','utf8'));summary.status='passed';
 }catch(error){summary.status='failed';summary.error=error.message;process.exitCode=1;console.error(error);}
 finally{
  clearInterval(sampler);const last=summary.stages.at(-1);if(last)last.durationMs=Date.now()-last.startedMs;
  await h.close();summary.finishedAt=new Date().toISOString();await save('summary.json',summary);await save('wasm-peaks.json',wasm);await save('memory.json',{rss:h.rss,phases:h.phaseMetrics});
 }
 if(summary.status!=='passed')break;
}
