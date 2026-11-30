// Reuse an accepted compiled task, key deployment and input ciphertext batch;
// regenerate parameters in WASM, execute native GPU, and decrypt in WASM.
import {mkdir,readFile,writeFile,readdir,link,rename} from 'node:fs/promises';
import {createWriteStream} from 'node:fs';
import {spawn,execFileSync} from 'node:child_process';
import path from 'node:path';
import {browserHarness} from './browser-harness.mjs';

const source=path.resolve(process.env.LATTI_PARAMETER_SOURCE||'/tmp/latti-retina-parameter-parallel-20261130');
const root=path.resolve(process.env.LATTI_PARAMETER_ROOT||'/tmp/latti-retina-parameter-public-only-20261130');
const repo=path.resolve(import.meta.dirname,'../../../..'),python=process.env.PYTHON||'python3';
const parameterWorkers=Number(process.env.LATTI_PARAMETER_WORKERS||4);
if(![1,2,4,8].includes(parameterWorkers))throw new Error('LATTI_PARAMETER_WORKERS must be 1, 2, 4 or 8');
const previous=JSON.parse(await readFile(path.join(source,'summary.json'),'utf8'));
if(previous.status!=='passed'||previous.ratio!=='0.9')throw new Error('An accepted split=0.9 source is required');
await mkdir(root,{recursive:true});
async function reuse(name){
 const walk=async(from,to)=>{await mkdir(to,{recursive:true});for(const entry of await readdir(from,{withFileTypes:true})){const a=path.join(from,entry.name),b=path.join(to,entry.name);if(entry.isDirectory())await walk(a,b);else await link(a,b);}};
 await walk(path.join(source,name),path.join(root,name));
}
for(const name of ['keys','prepared','native-inputs'])await reuse(name);
const keys=JSON.parse(await readFile(path.join(source,'keys.json'),'utf8'));
await writeFile(path.join(root,'keys.json'),JSON.stringify(keys,null,2)+'\n');
const summary={status:'running',ratio:'0.9',inputMode:'client_ciphertext',parameterMode:'encrypted_offline',backend:'native GPU',loadingMode:'runtime_lazy',source,parameterWorkers,keyGenerationCount:0,reused:['compiled split task','keys','raw preprocessing','prefix outputs','input ciphertexts'],stages:[],startedAt:new Date().toISOString(),keys};
const save=(name,data)=>writeFile(path.join(root,name),JSON.stringify(data,null,2)+'\n');
const run=async(command,args,log)=>{
 const stream=createWriteStream(path.join(root,log)),child=spawn(command,args,{cwd:root,env:{...process.env,OMP_NUM_THREADS:'8',OPENBLAS_NUM_THREADS:'8'}});
 child.stdout.pipe(stream,{end:false});child.stderr.pipe(stream,{end:false});
 try{await new Promise((resolve,reject)=>{child.once('error',reject);child.once('close',code=>code===0?resolve():reject(new Error(command+' failed: '+code+'; see '+log)));});}
 finally{await new Promise(resolve=>stream.end(resolve));}
};
const helper=operation=>run(python,[path.join(import.meta.dirname,'raw-batch-native.py'),operation,'--root',root],operation+'.log');
const taskManifest=JSON.parse(await readFile(path.join(source,'task/artifact-manifest.json'),'utf8'));
const harness=await browserHarness(root,{'/accepted/':source,'/raw/':previous.raw});let sampler,peak=0;
try{
 await harness.page.exposeFunction('stage',async name=>{
  const last=summary.stages.at(-1);if(last)last.durationMs=Date.now()-last.startedMs;
  summary.stages.push({name,startedMs:Date.now()});await harness.beginPhase(name);await save('summary.json',summary);console.log('[refresh]',name);
 });
 await harness.page.exposeFunction('metric',(name,value)=>save(name+'.json',value));
 await harness.page.exposeFunction('publish',async(name,transfers)=>{
  const target=path.join(root,name);await mkdir(target,{recursive:true});
  for(const [file,upload]of transfers){const destination=path.resolve(target,file);if(!destination.startsWith(target+path.sep))throw new Error('Unsafe transfer');await mkdir(path.dirname(destination),{recursive:true});await rename(path.join(root,upload),destination);}
 });
 await harness.page.exposeFunction('native',async()=>{
  sampler=setInterval(()=>{try{const usage=execFileSync('nvidia-smi',['--query-compute-apps=used_gpu_memory','--format=csv,noheader,nounits'],{encoding:'utf8',timeout:2000});peak=Math.max(peak,...usage.trim().split('\n').map(Number).filter(Number.isFinite));}catch{}},250);
  try{await run('/usr/bin/time',['-v','-o',path.join(root,'native-memory.txt'),path.join(repo,'build/tools/evaluate_browser_task'),
   '--mode','server_provisioned_runner','--task-dir',path.join(root,'bundle'),'--batch-manifest',path.join(root,'native-inputs/batch.json'),
   '--output-dir',path.join(root,'ciphertexts'),'--evaluation-directory',path.join(root,'keys',keys.profileId,'public'),'--gpu'],'native.log');}
  finally{clearInterval(sampler);sampler=undefined;}
  await save('native-gpu.json',{peakMiB:peak,samplingIntervalMs:250});await helper('zip-results');
 });
 const workflow=await harness.page.evaluate(async({keys,manifest,parameterWorkers})=>{
  const {openBrowserClient}=await import('/dist/index.js');
  const {postprocess_batch}=await import('/dist/tasks/retina/raw-postprocess.js');
  const root=await navigator.storage.getDirectory();
  const at=async(directory,name)=>{const parts=name.split('/');for(const part of parts.slice(0,-1))directory=await directory.getDirectoryHandle(part,{create:true});return directory.getFileHandle(parts.at(-1),{create:true});};
  const put=async(dir,name,data)=>{const file=await at(dir,name),writer=await file.createWritable();await writer.write(data);await writer.close();return file;};
  const download=async(dir,name,url)=>{const response=await fetch(url);if(!response.ok)throw new Error('Missing '+url);const file=await at(dir,name);await response.body.pipeTo(await file.createWritable());return file;};
  const readJSON=async file=>JSON.parse(await(await file.getFile()).text());
  const taskDir=await root.getDirectoryHandle('task',{create:true});
  for(const name of Object.keys(manifest.files))await download(taskDir,name,'/accepted/task/'+name);
  const task={directory:taskDir,manifest:await put(taskDir,'artifact-manifest.json',JSON.stringify(manifest))};
  let parameters=taskDir;for(const part of (manifest.entry+'/provisioner').split('/'))parameters=await parameters.getDirectoryHandle(part);
  const keyDirectory=await root.getDirectoryHandle('keys',{create:true}),profile=await keyDirectory.getDirectoryHandle(keys.profileId,{create:true});
  await download(profile,'manifest.json','/accepted/keys/'+keys.profileId+'/manifest.json');
  await download(profile,'secret/full_context.bin','/accepted/keys/'+keys.profileId+'/secret/full_context.bin');
  const client=await openBrowserClient({clientDirectory:parameters,keyDirectory});
  const transfer=async file=>{const name=crypto.randomUUID()+'.bin',snapshot=await file.getFile();for(let offset=0;offset<snapshot.size;offset+=64*1024*1024){const response=await fetch('/artifact/'+name,{method:'POST',headers:{'X-Latti-Append':offset?'1':'0'},body:snapshot.slice(offset,offset+64*1024*1024)});if(!response.ok)throw new Error('Transfer failed');}return name;};
  const exportTree=async directory=>{const result=[];const walk=async(dir,base='')=>{for await(const item of dir.values()){if(item.kind==='directory')await walk(item,base+item.name+'/');else result.push([base+item.name,await transfer(item)]);}};await walk(directory);return result;};
  try{
   await stage('key-restore');const restored=await client.restore();if(restored.keyIdentity!==keys.keyIdentity)throw new Error('Restored key differs');await metric('restore-timings',restored);
   await stage('provision-parameters');const bundle=await client.provisionRunner({task,parameterDirectory:parameters,parameterWorkers});await metric('provision-timings',bundle.timings);
   await stage('export-runner');
   await publish('bundle',await exportTree(bundle.directory));for await(const item of bundle.directory.values())await bundle.directory.removeEntry(item.name,{recursive:item.kind==='directory'});
   const inputDirectory=await root.getDirectoryHandle('input-batch',{create:true});
   const inputManifest=await(await fetch('/accepted/input-batch.json')).json(),batch=await(await fetch('/accepted/native-inputs/batch.json')).json();
   await put(inputDirectory,inputManifest.entries,batch.samples.flatMap(sample=>Object.entries(sample.inputs).map(([inputName,path])=>JSON.stringify({case_id:sample.case_id,inputName,path})+'\n')).join(''));
   const inputBatch={directory:inputDirectory,manifest:await put(inputDirectory,'manifest.json',JSON.stringify(inputManifest))};
   await stage('native-runner');await native();const output=await download(root,'output.zip','/artifact/output.zip');
   const config=await readJSON(await parameters.getFileHandle('task_config.json')),names=Object.keys(config.task_output_param);if(names.length!==1)throw new Error('One output required');
   await stage('decrypt-batch');const results=await client.decryptBatch({mode:'server',outputName:names[0],inputFile:output,inputBatch});await publish('results',await exportTree(results.directory));
   await stage('postprocess');const post=await root.getDirectoryHandle('post',{create:true}),labelFile=await download(root,'label.csv','/raw/label.csv');
   const {predictionsFile,...statistics}=await postprocess_batch({inputDirectory:results.directory,labelFile,outputDirectory:post});
   return {statistics,count:batch.samples.length,keyIdentity:restored.keyIdentity};
  }finally{await client.close();}
 },{keys,manifest:taskManifest,parameterWorkers});
 await save('workflow.json',workflow);
 await run(python,[path.join(import.meta.dirname,'raw-batch-native.py'),'compare','--root',root,'--raw',previous.raw,'--model',previous.model,'--workflow',path.join(root,'workflow.json')],'compare.log');
 summary.status='passed';summary.workflow=workflow;summary.comparison=JSON.parse(await readFile(path.join(root,'comparison.json'),'utf8'));
}catch(error){summary.status='failed';summary.error=error.message;process.exitCode=1;console.error(error);}
finally{clearInterval(sampler);const last=summary.stages.at(-1);if(last)last.durationMs=Date.now()-last.startedMs;await harness.close();summary.finishedAt=new Date().toISOString();await save('summary.json',summary);await save('memory.json',{rss:harness.rss,phases:harness.phaseMetrics});console.log(JSON.stringify({status:summary.status,error:summary.error,root,maxAbsError:summary.comparison?.max_abs_error}));}
