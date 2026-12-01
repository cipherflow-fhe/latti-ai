import './wasm_exec.js';
import {openParameterPool} from './parameter-pool.js';
import {openInputPool,openDecryptPool,orderedInputs} from './input-pool.js';
import {openSetupKeyPool} from './setup-key-pool.js';
import {BUILD_INFO} from './build-info.js';
import {runnerOutputs} from './runner-output.js';
import {csvChunks} from './csv.js';
import {openParameterModel} from './parameter-model.js';
import {stageCSV} from './csv.js';
import {decryptTensor} from './decrypt.js';
import {rawTensorSource,exportTensorCSV} from './tensor.js';
import {writeZip,openZip,checkedZipName} from './zip.js';
import {fileOf,fileSource,safeName,setErrorMessage,writeFile,copyFile,pump,jobDirectory,cleanupOrphanJobs,cleanupAfter,artifact,commit} from './io.js';

const {protocolVersion:PROTOCOL_VERSION,runtimeVersion:RUNTIME_VERSION,build:BUILD_ID}=BUILD_INFO;
const sessionJobId=crypto.randomUUID();
const send=(type,requestId=0,jobId=sessionJobId,fields={})=>postMessage({...fields,protocolVersion:PROTOCOL_VERSION,requestId,jobId,type});
let go;
let runtimeFailure, runtimeInitialized=false;
const runtimeFailed=error=>{
  runtimeFailure=error;
  if(runtimeInitialized) send('error',0,sessionJobId,{code:'RUNTIME_EXITED',phase:'runtime',message:error.message,retryable:false});
};
const wasmReady = (async () => {
  go = new Go();
  const response = await fetch(new URL('./latti_client.wasm', import.meta.url));
  if (!response.ok) throw new Error(`WASM_FETCH_FAILED_${response.status}`);
  const fallback=response.clone();
  let instance;
  try {
    ({instance} = await WebAssembly.instantiateStreaming(response, go.importObject));
  } catch (error) {
    ({instance} = await WebAssembly.instantiate(await fallback.arrayBuffer(), go.importObject));
  }
  const run = go.run(instance);
  run.then(()=>runtimeFailed(new Error('WASM runtime exited unexpectedly')),runtimeFailed);
  const deadline = performance.now() + 30000;
  while (typeof globalThis.lattiCore !== 'function') {
    if (runtimeFailure) throw runtimeFailure;
    if (performance.now() > deadline) throw new Error('WASM_RUNTIME_TIMEOUT');
    await new Promise(resolve => setTimeout(resolve, 0));
  }
})();
const runtimeReady=wasmReady.then(async () => {
  if (!navigator.storage?.getDirectory || !navigator.locks?.request) throw new Error('OPFS and Web Locks are required');
  const opfs=await navigator.storage.getDirectory();
  const probeName=`probe-${sessionJobId}`;
  try {
    const file=await opfs.getFileHandle(probeName,{create:true});
    const writer=await file.createWritable();
    try {await writer.write(new Uint8Array([1]));await writer.close();} catch(error) {await writer.abort().catch(()=>{});throw error;}
    if((await file.getFile()).size!==1) throw new Error('OPFS probe failed');
  } finally {await opfs.removeEntry(probeName).catch(()=>{});}
  const actual=core('info').data;
  if(actual.runtimeVersion!==RUNTIME_VERSION || actual.protocolVersion!==PROTOCOL_VERSION || actual.build!==BUILD_ID) throw new Error('WASM_BUILD_MISMATCH');
  let rawDeflate=false;try {new DecompressionStream('deflate-raw');rawDeflate=true;} catch {}
  await navigator.locks.request('latti-shared-export',{mode:'exclusive'},cleanupOrphanJobs);
  runtimeInitialized=true;
  send('ready',0,sessionJobId,{...actual,capabilities:{protocolVersion:PROTOCOL_VERSION,opfs:true,zip64:true,rawDeflate}});
});
runtimeReady.catch(error => {
  runtimeFailure=error;
  send('error',0,sessionJobId,{code:'RUNTIME_INIT_FAILED',phase:'initialization',message:error.message,retryable:false});
});
const core = (operation,...args) => {
  if(runtimeFailure) throw runtimeFailure;
  const result = globalThis.lattiCore(operation,...args);
  if (result.error) throw new Error(result.error);
  return result;
};

let state='initializing',keyReady=false,privateContext,task,profile,keyDirectory,taskDirectory,initialParameters,keyIdentity,inputContract;
let active,queue=Promise.resolve(),closing=false,lastProgress=0;
const cancelled=()=>Object.assign(new Error('Operation cancelled'),{code:'CANCELLED'});
const check=()=>{if(active?.controller.signal.aborted) throw cancelled();};
const read=async(directory,name,maxBytes=64*1024*1024)=>{
  const file=await(await directory.getFileHandle(name)).getFile();
  if(file.size>maxBytes) throw Object.assign(new Error(name+': METADATA_BUDGET_EXCEEDED'),{code:'METADATA_BUDGET_EXCEEDED'});
  return file.text();
};
const progress=(phase,bytes,result={},final=false)=>{
  active.progress={phase,bytes:String(bytes),elapsedMs:performance.now()-active.start,wasmBytes:go.mem.buffer.byteLength,heapBytes:result.heapBytes||0,chunkBytes:result.data?.chunk?.byteLength||0,inFlightChunks:result.data?.chunk?1:0,...(result.inputPool?{inputPool:result.inputPool}:{}),...(result.decryptPool?{decryptPool:result.decryptPool}:{}),...(active.entry?{entry:active.entry}:{}),...(result.completedEntries?{completedEntries:result.completedEntries}:{}),final};
  const now=performance.now();if(!final&&now-lastProgress<100) return;lastProgress=now;
  send('progress',active.requestId,active.jobId,{progress:active.progress});
};
const assertAbsent=async(directory,name)=>{
  try {await directory.getFileHandle(name);} catch(error) {if(error.name==='NotFoundError') return;throw error;}
  throw new Error(name+' exists; restore it or select a new directory');
};
const bindTask=async directory=>{
  const [config,parameters]=await Promise.all([read(directory,'task_config.json'),read(directory,'ckks_parameter.json')]);
  if(!config.trim()) throw new Error('Task configuration is required');
  const parsed=JSON.parse(config);
  let ownerManifest;
  try{ownerManifest=JSON.parse(await read(directory,'task_manifest.json'));}
  catch(error){if(error.name!=='NotFoundError'||parsed.task_manifest_required)throw error;}
  if(ownerManifest) {
    const manifest=ownerManifest;
    if(manifest.schema!=='latti-ai.browser-client-task.v1'||manifest.deployment_mode!==parsed.deployment_mode)throw new Error('Task manifest mode differs');
    for(const name of ['task_config.json','ckks_parameter.json','task_signature.json','key_requirements.json'])
      if(!manifest.files?.[name])throw new Error('Task manifest omits '+name);
    for(const [name,entry]of Object.entries(manifest.files)) {
      const file=await(await directory.getFileHandle(safeName(name))).getFile();
      const bytes=await file.arrayBuffer(),sha256=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
      if(file.size!==entry.bytes||sha256!==entry.sha256)throw new Error('Task file hash mismatch: '+name);
    }
  }
  let contract;
  try {contract=JSON.parse(await read(directory,'input_contract.json'));}
  catch(error){if(error.name!=='NotFoundError')throw error;}
  if(contract) {
    if((parsed.deployment_mode||'client_encrypted_input')!==contract.deployment_mode||
      JSON.stringify(parsed.task_output_param)!==JSON.stringify(contract.outputs))throw new Error('Task mode/output contract differs');
    const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(parameters))),b=>b.toString(16).padStart(2,'0')).join('');
    if(digest!==contract.ckks_sha256)throw new Error('Task CKKS contract hash differs');
  }
  if(ownerManifest) {
    const signature=JSON.parse(await read(directory,'task_signature.json'));
    const outputs=signature.online.filter(arg=>arg.phase==='out');
    if(outputs.length!==Object.keys(parsed.task_output_param).length||new Set(outputs.map(arg=>arg.id)).size!==outputs.length)
      throw new Error('Task output signature IDs differ');
    for(const arg of outputs) {
      const packing=parsed.task_output_param[arg.id];
      if(!packing||arg.type!=='ct'||arg.level!==packing.level||!Array.isArray(arg.size)||arg.size.length!==1||!Number.isSafeInteger(arg.size[0])||arg.size[0]<=0)
        throw new Error('Task output signature differs: '+arg.id);
      if(packing.data_type!=='feature_mat') {
        let count=Math.ceil(packing.channel/packing.pack_num);
        if(packing.dim===2)count*=packing.shape.reduce((n,dim,i)=>n*Math.ceil(dim/parsed.block_shape[i]),1);
        if(arg.size[0]!==count)throw new Error('Task output signature packing differs: '+arg.id);
      }
    }
  }
  core('bind-task',config,parameters);task=parsed;taskDirectory=directory;inputContract=contract;
  return {profileId:profile.profileId};
};
const inputNames=()=>{
  const names=task.task_input_id||Object.keys(task.task_input_param);
  if(!Array.isArray(names)||names.some(name=>typeof name!=='string'||!Object.hasOwn(task.task_input_param,name))||new Set(names).size!==names.length) throw new Error('Invalid task input IDs');
  return [...names].sort();
};
const requireFeature=(name,encrypting)=>{
  safeName(name);
  const table=encrypting?task?.task_input_param:task?.task_output_param;
  if(!table||!Object.hasOwn(table,name)) throw new Error('Unknown task feature: '+name);
};
const files=async(directory,pattern)=>{
  const result=[],names=new Set();
  for await(const file of directory.values()) {
    check();if(file.kind!=='file'||!pattern.test(file.name)) continue;
    safeName(file.name);const key=file.name.normalize('NFC').toLowerCase();
    if(names.has(key)) throw new Error('Duplicate input name: '+file.name);names.add(key);result.push(file);
    if(result.length>100000) throw new Error('METADATA_BUDGET_EXCEEDED');
  }
  return result.sort((a,b)=>a.name<b.name?-1:a.name>b.name?1:0);
};
const caseId=file=>{const name=safeName(file.name.replace(/\.csv$/i,''));checkedZipName(name);if(name.includes('__')) throw new Error('Case ID contains reserved separator');return name;};

async function hashFile(file,directory,name) {
  const work=await directory.getDirectoryHandle(name,{create:true}),snapshot=await fileOf(file);
  const result=await pump(core,'sha256',['',String(snapshot.size)],work,{bytes:fileSource(snapshot)},check,progress);
  return (await(await result.get('sha256').handle.getFile()).text()).trim();
}

async function keyManifest() {
  const manifest=JSON.parse(await read(keyDirectory,'manifest.json',1024*1024));
  if(manifest.state!=='committed'||manifest.profile?.profileId!==profile.profileId||JSON.stringify(manifest.profile)!==JSON.stringify(profile))throw new Error('Key manifest profile mismatch');
  if(keyReady&&manifest.keyIdentity!==keyIdentity)throw new Error('Key manifest identity differs from active keys');
  return manifest;
}

function evaluationReference(manifest) {
  const ref=manifest.artifacts.find(item=>item.role==='public-eval');
  if(ref?.path!=='public/eval_context.bin'||!/^[a-f0-9]{64}$/.test(ref.sha256||'')||!/^\d+$/.test(ref.bytes||''))throw new Error('Invalid evaluation context reference');
  return {schema:'latti-ai.evaluation-context.v1',state:'committed',profileId:manifest.profile.profileId,keyIdentity:manifest.keyIdentity,
    file:'eval_context.bin',bytes:ref.bytes,sha256:ref.sha256};
}

async function evaluationFile(manifest) {
  const ref=evaluationReference(manifest);
  const file=await(await(await keyDirectory.getDirectoryHandle('public')).getFileHandle('eval_context.bin')).getFile();
  if(String(file.size)!==ref.bytes)throw new Error('Public evaluation context length differs');
  return {file,ref};
}

async function validateEvaluationContext() {
  const start=performance.now(),manifest=await keyManifest();
  const {file,ref}=await evaluationFile(manifest),job=await jobDirectory(active.jobId+'-evaluation');let failure;
  try {
    if(await hashFile(file,job.directory,'hash-eval')!==ref.sha256)throw new Error('Public evaluation context hash mismatch');
    return {keyIdentity:manifest.keyIdentity,bytes:ref.bytes,sha256:ref.sha256,durationMs:performance.now()-start};
  }catch(error){failure=error;throw error;}finally{await cleanupAfter(failure,[()=>job.cleanup()]);}
}

async function copyHashed(source,target,directory,expected) {
  const file=await fileOf(source);
  if(expected&&String(file.size)!==expected.bytes)throw new Error('Source file length differs');
  const outputs=await pump(core,'copy',['',String(file.size)],directory,{bytes:fileSource(file)},check,progress,
    {target:async id=>{if(id!=='copy')throw new Error('Unexpected copy output');return target;},requireSHA256:true});
  const result=outputs.get('copy');
  if(expected&&result.sha256!==expected.sha256)throw new Error('Public evaluation context hash mismatch');
  return {bytes:String(result.bytes),sha256:result.sha256};
}

function performanceOptions(options) {
 const chunkBytes=options.chunkBytes??1024*1024,ioMode=options.ioMode??'auto';
 if(![65536,1048576].includes(chunkBytes)||!['auto','async'].includes(ioMode))throw new Error('Invalid streaming performance options');
 return {chunkBytes,ioMode};
}
async function setup(options={}) {
  const streaming=performanceOptions(options),start=performance.now(),setupWorkers=options.setupWorkers??4;
  if(![1,2,4].includes(setupWorkers))throw new Error('setupWorkers must be 1, 2 or 4');
  const publicDir=await keyDirectory.getDirectoryHandle('public',{create:true});
  const privateDir=await keyDirectory.getDirectoryHandle('secret',{create:true});
  await assertAbsent(keyDirectory,'manifest.json');
  await assertAbsent(publicDir,'manifest.json');
  for(const [dir,name] of [[publicDir,'eval_context.bin'],[privateDir,'full_context.bin']])await assertAbsent(dir,name);
  const job=await jobDirectory(active.jobId),created=[];let failure,pool,committed=false;
  keyReady=false;privateContext=undefined;
  try {
    const pending=await keyDirectory.getFileHandle('pending.json',{create:true});created.push([keyDirectory,'pending.json']);
    await writeFile(pending,JSON.stringify({profileId:profile.profileId,jobId:active.jobId}));
    const destinations={eval:[publicDir,'eval_context.bin','public-eval'],full:[privateDir,'full_context.bin','private-full']};
    const generationStart=performance.now();
    const preparationMs=generationStart-start;
    const sources=new Proxy({}, {get(_,id){
      const match=typeof id==='string'&&/^(?:bootstrap|residual)-key:(\d+)$/.exec(id);if(!match||!pool)return undefined;
      return {size:BigInt(pool.keySize(Number(match[1]))),readAt:(offset,length)=>pool.read(Number(match[1]),offset,length)};
    }});
    const outputs=await pump(core,setupWorkers>1?'setup-parallel':'setup',[],job.directory,sources,check,progress,{...streaming,requireSHA256:true,
    onEvent:async event=>{
      if(!['bootstrap-init','residual-init'].includes(event.type))return false;
      if(setupWorkers===1)throw new Error('Unexpected setup pool initialization');
      const plan={role:event.type.split('-')[0],secret:event.chunk,elements:event.elements,keyBytes:event.keyBytes};
      try{
       if(pool)await pool.initialize(plan);
       else pool=await openSetupKeyPool({workers:setupWorkers,parameters:initialParameters,profileId:profile.profileId,bootstrap:profile.keyPlan.bootstrapping,signal:active.controller.signal,...plan});
      }finally{event.chunk.fill(0);}return true;
    },target:async id=>{
      const destination=destinations[id];if(!destination)throw new Error('Unexpected setup output');
      const [dir,name]=destination;const file=await dir.getFileHandle(name,{create:true});created.push([dir,name]);return file;
    }});
    const generationWriteHashMs=performance.now()-generationStart,refs=[];
    const finalizationStart=performance.now();
    const poolMetrics=pool?.metrics;if(pool){pool.close();pool=undefined;}
    for(const [id,[dir,name,role]]of Object.entries(destinations)) {
      const output=outputs.get(id),ref=await artifact(dir,name,role,output.handle,profile.profileId);
      if(ref.bytes!==String(output.bytes))throw new Error('Export size mismatch');
      ref.sha256=output.sha256;refs.push(ref);
    }
    check();
    keyIdentity=core('key-identity').data;
    const metadata={state:'committed',runtimeVersion:RUNTIME_VERSION,protocolVersion:PROTOCOL_VERSION,profile,keyIdentity,artifacts:refs.map(ref=>({artifactId:ref.artifactId,role:ref.role,path:(ref.role==='private-full'?'secret/':'public/')+ref.file.name,bytes:ref.bytes,sha256:ref.sha256}))};
    const publicManifest=await publicDir.getFileHandle('manifest.json',{create:true});created.push([publicDir,'manifest.json']);
    await writeFile(publicManifest,JSON.stringify(evaluationReference(metadata))+'\n');
    const manifest=await keyDirectory.getFileHandle('manifest.json',{create:true});created.push([keyDirectory,'manifest.json']);
    await writeFile(manifest,JSON.stringify(metadata)+'\n');
    committed=true;
    await keyDirectory.removeEntry('pending.json');keyReady=true;
    return {evalContext:refs[0],fullContext:refs[1],evaluationContext:{directory:publicDir,manifest:publicManifest},manifest,profileId:profile.profileId,keyIdentity,
      timings:{preparationMs,generationWriteHashMs,finalizationMs:performance.now()-finalizationStart,detail:{...outputs.timings,...(poolMetrics?{pool:poolMetrics}:{})},setupWorkers,chunkBytes:streaming.chunkBytes,ioMode:streaming.ioMode,totalMs:performance.now()-start}};
  }catch(error){
    failure=error;
    await cleanupAfter(error,(committed?[]:[...created].reverse()).map(([dir,name])=>async()=>{
      // Keep the recovery marker if a directly written key could not be removed.
      if(name==='pending.json'&&error.cleanupFailed)return;
      try{await dir.removeEntry(name);}catch(e){error.cleanupFailed=true;throw setErrorMessage(e,e.message+'; residual key directory/'+name);}
    }));
    try{core('close');core('init-keys',initialParameters,profile.keyPlan.bootstrapping);}
    catch(resetError){setErrorMessage(error,error.message+'; client reset: '+resetError.message);runtimeFailure=resetError;}
    task=undefined;throw error;
  }finally{await cleanupAfter(failure,[...pool?[()=>pool.close()]:[],()=>job.cleanup()]);}
}

async function openRunIndex(run,contract,metrics={}) {
  const started=performance.now();
  Object.assign(metrics,{runManifestsRead:0,sampleManifestsRead:0,runIndexMs:0,sampleManifestMs:0,crossingHashMs:0});
  const manifestFile=await run.manifest.getFile();
  if(manifestFile.size>1024*1024)throw new Error('Run manifest exceeds metadata budget');
  const manifest=JSON.parse(await manifestFile.text());
  if(manifest.kind!=='run'||manifest.schema!=='latti-ai.browser-model-artifact.v1')throw new Error('A runPrefix artifact is required');
  const get=async(name,expectedHash)=>{
    if(typeof name!=='string'||!name||/[\\\0:]/.test(name)||name.split('/').some(p=>!p||p==='.'||p==='..'))throw new Error('Invalid run artifact path');
    let directory=run.directory;const parts=name.split('/');
    for(const part of parts.slice(0,-1))directory=await directory.getDirectoryHandle(part);
    const file=await(await directory.getFileHandle(parts.at(-1))).getFile(),expected=manifest.files[name];
    if(!expected||expectedHash&&expected.sha256!==expectedHash||file.size!==expected.bytes||file.size>128*1024*1024)throw new Error('Run artifact size/hash binding differs');
    const mark=performance.now(),sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await file.arrayBuffer())),b=>b.toString(16).padStart(2,'0')).join('');
    if(expectedHash)metrics.crossingHashMs+=performance.now()-mark;
    if(sha!==expected.sha256)throw new Error('Run artifact hash mismatch');
    return file;
  };
  const binding=JSON.parse(await(await get(manifest.entry)).text());
  metrics.runManifestsRead++;
  if(binding.split_manifest_sha256!==contract.manifest_sha256)throw new Error('Run is bound to a different split');
  const samples=new Map();
  for(const item of binding.samples||[]){
    if(samples.has(item.case_id))throw new Error('Duplicate run sample');
    samples.set(item.case_id,item);
  }
  metrics.runIndexMs=performance.now()-started;
  return {cases:[...samples.keys()],async sample(caseId){
    const started=performance.now();
    const selected=caseId===undefined?{manifest:binding.sample_manifest,manifest_sha256:binding.sample_manifest_sha256}:samples.get(caseId);
    if(!selected?.manifest)throw new Error('Run sample is missing');
    const samplePath=manifest.entry.slice(0,manifest.entry.lastIndexOf('/')+1)+selected.manifest;
    if(manifest.files[samplePath]?.sha256!==selected.manifest_sha256)throw new Error('Run sample manifest binding differs');
    const sample=JSON.parse(await(await get(samplePath)).text());
    if(caseId!==undefined&&sample.case_id!==caseId)throw new Error('Run sample identity differs');
    metrics.sampleManifestsRead++;metrics.sampleManifestMs+=performance.now()-started;
    return {sample,samplePath,get};
  }};
}
async function openRun(run,contract,caseId) {
  return (await openRunIndex(run,contract)).sample(caseId);
}

async function bindInput(options,source,{boundSample,boundSourceVerified=false}={}) {
  let tensor=options.inputTensor;
  if(inputContract) {
    const entry=inputContract.inputs.find(input=>input.feature_id===options.inputName);
    if(!entry)throw new Error('Input feature is absent from split contract');
    let expected=entry.sha256;
    if(options.run) {
      const {sample}=boundSample||await openRun(options.run,inputContract,options.caseId);
      const actual=sample.inputs.find(input=>input.name===entry.name);
      if(!actual||JSON.stringify(actual.shape)!==JSON.stringify(entry.shape)||JSON.stringify(actual.axes)!==JSON.stringify(entry.axes)||actual.dtype!==entry.dtype||actual.representation!==entry.representation)throw new Error('Run crossing interface differs');
      expected=actual.sha256;
      tensor=actual.format==='raw'?actual:undefined;
    }
    if(!boundSourceVerified){
      const job=await jobDirectory(active.jobId+'-binding');let failure;
      try {if(await hashFile(source,job.directory,'input')!==expected)throw new Error('Crossing content differs from bound sample');}
      catch(error){failure=error;throw error;}finally{await cleanupAfter(failure,[()=>job.cleanup()]);}
    }
  }
  return tensor;
}

async function transform(encrypting,options,work,{prepared}={}) {
  const started=performance.now(),timings={};
  requireFeature(encrypting?options.inputName:options.outputName,encrypting);check();
  const source=await fileOf(encrypting?options.inputFile:options.ciphertextFile);
  const tensor=encrypting?(prepared?prepared.tensor:await bindInput(options,source)):undefined;
  timings.bindingMs=performance.now()-started;
  const outputFormat=options.outputFormat??'bin';
  if(!encrypting&&!['bin','csv'].includes(outputFormat))throw new Error('Invalid plaintext output format');
  const name=safeName(source.name.replace(encrypting?/\.(csv|bin)$/i:/\.ct\.bin$/i,'')+(encrypting?'.ct.bin':outputFormat==='bin'?'.bin':'.csv'));
  const numeric=await work.getFileHandle('numeric.tmp',{create:true});
  if(encrypting) {
    let mark=performance.now();
    let values;
    if(tensor){values=rawTensorSource(source,tensor);timings.binaryPrepareMs=performance.now()-mark;}
    else{await stageCSV(source,numeric,check);values=fileSource(numeric);timings.csvStageMs=performance.now()-mark;}
    const bytes=await values.size;mark=performance.now();
    const outputs=await pump(core,'encrypt',[options.inputName,String(bytes)],work,{values},check,progress,{chunkBytes:1048576,ioMode:'auto'});
    timings.cryptoMs=performance.now()-mark;timings.cryptoDetail=outputs.timings;timings.totalMs=performance.now()-started;
    return {name,file:outputs.get('ciphertext').handle,role:'ciphertext',timings};
  }
  const result=await decryptTensor({core,source,work,target:options.plaintextTarget,outputName:options.outputName,
    packing:task.task_output_param[options.outputName],outputFormat,check,progress});
  return {...result,name,timings:{...result.timings,bindingMs:timings.bindingMs,totalMs:performance.now()-started}};
}

async function single(encrypting,options) {
  const job=await jobDirectory(active.jobId);let retained=false,destination,failure;
  try {
    const work=await job.directory.getDirectoryHandle('work',{create:true});
    const converted=await transform(encrypting,options,work);
    destination=options.outputDirectory?await options.outputDirectory.getDirectoryHandle(active.jobId,{create:true}):await job.directory.getDirectoryHandle('output',{create:true});
    const file=await destination.getFileHandle(converted.name,{create:true});
    await copyFile(converted.file,file,check);check();
    const ref=await artifact(destination,converted.name,converted.role,file,profile.profileId);
    const manifest=await commit(destination,[ref],profile.profileId,converted.tensor?{tensor:{...converted.tensor,file:converted.name}}:{});
    retained=true;return {...ref,manifest,...(converted.tensor?{tensor:converted.tensor}:{})};
  } catch(error) {failure=error;throw error;} finally {
    const actions=[];
    if(!retained&&options.outputDirectory&&destination) actions.push(()=>options.outputDirectory.removeEntry(active.jobId,{recursive:true}));
    actions.push(()=>!retained||options.outputDirectory?job.cleanup():job.directory.removeEntry('work',{recursive:true}));
    await cleanupAfter(failure,actions);
  }
}

async function decryptOutputs(options) {
  const manifest=JSON.parse(await(await options.task.manifest.getFile()).text());
  if(manifest.schema!=='latti-ai.browser-model-artifact.v1'||manifest.kind!=='task')throw new Error('Compiled task artifact required');
  const get=async name=>{
    if(typeof name!=='string'||!name||/[\\\0:]/.test(name)||name.split('/').some(part=>!part||part==='.'||part==='..'))throw new Error('Invalid artifact path');
    let directory=options.task.directory;const parts=name.split('/');
    for(const part of parts.slice(0,-1))directory=await directory.getDirectoryHandle(part);
    const file=await(await directory.getFileHandle(parts.at(-1))).getFile(),metadata=manifest.files[name];
    if(!metadata||file.size!==metadata.bytes)throw new Error('Missing output artifact binding');
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await file.arrayBuffer())),b=>b.toString(16).padStart(2,'0')).join('');
    if(hash!==metadata.sha256)throw new Error('Output artifact hash mismatch');
    return file;
  };
  const contract=JSON.parse(await(await get(manifest.entry+'/input_contract.json')).text());
  const prefix=manifest.virtualRoot+'/';
  if(!contract.manifest.startsWith(prefix))throw new Error('Split reference escapes artifact');
  const splitPath=contract.manifest.slice(prefix.length);
  const run=options.run?await openRun(options.run,contract):null;
  const split=run?run.sample:JSON.parse(await(await get(splitPath)).text());
  const outputs=await runnerOutputs(options.outputFile,Object.keys(contract.output_map));
  if(JSON.stringify(task.task_output_param)!==JSON.stringify(contract.outputs)||
    (task.deployment_mode||'client_encrypted_input')!==contract.deployment_mode)throw new Error('Bound output task differs from contract');
  const job=await jobDirectory(active.jobId);let destination,retained=false,failure;
  try {
    destination=options.outputDirectory?await options.outputDirectory.getDirectoryHandle(active.jobId,{create:true}):await job.directory.getDirectoryHandle('output',{create:true});
    const entries=[];
    for(const [index,route]of split.output_routes.entries()) {
      check();
      const expected=route.shape.reduce((a,b)=>a*b,1),name=`output-${index}.csv`;
      const file=await destination.getFileHandle(name,{create:true});
      if(route.route==='suffix') {
        const ids=Object.keys(contract.output_map).filter(id=>contract.output_map[id]===route.name);
        if(ids.length!==1)throw new Error('Ambiguous output route');
        const work=await job.directory.getDirectoryHandle('work-'+index,{create:true});
        const converted=await transform(false,{outputName:ids[0],ciphertextFile:new File([outputs.get(ids[0])],ids[0]+'.ct.bin'),outputFormat:'csv'},work);
        await copyFile(converted.file,file,check);
        await job.directory.removeEntry('work-'+index,{recursive:true});
      } else {
        const reference=route.plaintext;
        if(!reference)throw new Error('Split lacks portable plaintext output routes; prepare it again');
        const referencePath=run?run.samplePath:splitPath;
        const source=await(run?run.get:get)(referencePath.slice(0,referencePath.lastIndexOf('/')+1)+(reference.file||reference.csv));
        if(reference.format==='raw')await exportTensorCSV({inputFile:source,tensor:{...reference,axes:route.shape.map((_,i)=>'D'+i)},outputFile:file,check});
        else await copyFile(source,file,check);
      }
      let count=0;
      for await(const values of csvChunks(await file.getFile())){check();count+=values.length;}
      if(count!==expected)throw new Error('Output count differs from original shape');
      entries.push({name:route.name,shape:route.shape,dtype:route.dtype,count,file:name,
        numericDtype:route.route==='suffix'?'float64':route.dtype,route:route.route});
    }
    const outputManifest=await commit(destination,[],profile.profileId,{outputs:entries,
      deploymentMode:contract.deployment_mode,sourceManifest:contract.manifest_sha256});
    retained=true;return {directory:destination,manifest:outputManifest};
  }catch(error){failure=error;throw error;}finally {
    const actions=[];
    if(!retained&&destination&&options.outputDirectory)actions.push(()=>options.outputDirectory.removeEntry(active.jobId,{recursive:true}));
    if(!retained||options.outputDirectory)actions.push(()=>job.cleanup());
    await cleanupAfter(failure,actions);
  }
}

async function provisionRunner(options) {
  const start=performance.now(),timings={},streaming=performanceOptions(options),parameterWorkers=options.parameterWorkers??4;
  if(![1,2,4,8].includes(parameterWorkers))throw new Error('parameterWorkers must be 1, 2, 4 or 8');
  const job=await jobDirectory(active.jobId);let producer,pool,destination,retained=false,failure;
  try {
    producer=await openParameterModel(options.task,options.parameterDirectory,active.controller.signal,
      event=>progress('parameters-'+event.phase,0));
    timings.modelPreparationMs=performance.now()-start;check();
    const {metadata}=producer,plan=JSON.parse(metadata.plan);
    core('bind-task',metadata.config,metadata.parameters);task=JSON.parse(metadata.config);
    destination=options.outputDirectory?await options.outputDirectory.getDirectoryHandle(active.jobId,{create:true}):await job.directory.getDirectoryHandle('output',{create:true});
    const work=await job.directory.getDirectoryHandle('work',{create:true});
    let materializationMs=0;
    if(parameterWorkers>1){
      const exported=await pump(core,'export-public',[],work,{},check,progress,{...streaming,requireSHA256:true});
      const output=exported.get('public'),file=await output.handle.getFile();
      const reference={bytes:String(output.bytes),sha256:output.sha256};
      pool=await openParameterPool({plan,producer,workers:parameterWorkers,signal:active.controller.signal,key:{file,reference,parameters:initialParameters,bootstrap:profile.keyPlan.bootstrapping,profileId:profile.profileId,keyIdentity}});
    }
    const sourceCache=new Map();
    const sources=new Proxy({}, {get(_,id) {
      if(sourceCache.has(id))return sourceCache.get(id);
      const match=typeof id==='string'&&/^(?:parameter|ciphertext):(\d+):(\d+)$/.exec(id);
      if(!match)return undefined;
      const item=plan[Number(match[1])],index=Number(match[2]);
      if(!item||!Number.isSafeInteger(index)||index<0||index>=item.count)throw new Error('Invalid parameter request');
      if(pool){let result;const source={get size(){return Promise.resolve(result).then(bytes=>BigInt(bytes.byteLength));},async readAt(offset,length){
        check();if(!result){if(offset!==0n)throw new Error('Invalid ciphertext offset');result=await pool.value(Number(match[1]),index);}check();
        const at=Number(offset),n=Number(length);if(at+n>result.byteLength)throw new Error('Parallel ciphertext length differs');
        if(at+n===result.byteLength)sourceCache.delete(id);return result.subarray(at,at+n);
      }};sourceCache.set(id,source);return source;}
      return {size:BigInt(item.slots*8),async readAt(offset,length) {
        check();
        if(offset!==0n||length!==BigInt(item.slots*8))throw new Error('Parameter source must request one full slot vector');
        const mark=performance.now();const bytes=await producer.value(item.id,index);materializationMs+=performance.now()-mark;check();
        if(!(bytes instanceof Uint8Array)||bytes.byteLength!==item.slots*8)throw new Error('Invalid parameter materialization length');
        return bytes;
      }};
    }});
    const encrypted=await destination.getDirectoryHandle('encrypted_model_parameters',{create:true});
    let mark=performance.now();
    const evaluation=evaluationReference(await keyManifest());
    const reference=await destination.getFileHandle('evaluation_context.json',{create:true});
    const referenceHash=await copyHashed(new File([JSON.stringify(evaluation)+'\n'],'evaluation_context.json'),reference,work);
    timings.evaluationContextReferenceMs=performance.now()-mark;
    timings.evaluationContextCopyValidationMs=0;mark=performance.now();
    const outputs=await pump(core,pool?'provision-parallel':'provision',[metadata.plan],work,sources,check,progress,{...streaming,requireSHA256:true,target:async id=>{
      if(id==='parameter-manifest')return encrypted.getFileHandle('manifest.json',{create:true});
      const match=/^parameter-(\d+)$/.exec(id);
      if(!match||Number(match[1])>=plan.length)throw new Error('Unexpected parameter output');
      return encrypted.getFileHandle(id+'.bin',{create:true});
    }});
    timings.parameterEncryptionWriteHashMs=performance.now()-mark;
    timings.detail={...outputs.timings,materializationMs:pool?pool.metrics.materializationMs:materializationMs,parameterWorkers,chunkBytes:streaming.chunkBytes,ioMode:streaming.ioMode,...(pool?{pool:pool.metrics}:{})};
    if(pool){pool.close();pool=undefined;}
    await producer.close();producer=undefined;
    const publicFiles=[['evaluation_context.json',reference]],streamHashes=new Map([['evaluation_context.json',referenceHash.sha256]]);
    for(const [name,bytes]of Object.entries(metadata.files)) {
      const file=await destination.getFileHandle(safeName(name),{create:true});
      const copied=await copyHashed(bytes,file,work);streamHashes.set(name,copied.sha256);publicFiles.push([name,file]);
    }
    const graph=await destination.getFileHandle('nn_layers_ct_0.json',{create:true});
    const graphHash=await copyHashed(new File([metadata.publicGraph],'nn_layers_ct_0.json'),graph,work);
    streamHashes.set('nn_layers_ct_0.json',graphHash.sha256);publicFiles.push(['nn_layers_ct_0.json',graph]);
    for(let index=0;index<plan.length;index++) {
      const name=`parameter-${index}.bin`;
      const output=outputs.get('parameter-'+index);publicFiles.push(['encrypted_model_parameters/'+name,output.handle]);
      streamHashes.set('encrypted_model_parameters/'+name,output.sha256);
    }
    const storeManifest=outputs.get('parameter-manifest');
    publicFiles.push(['encrypted_model_parameters/manifest.json',storeManifest.handle]);
    streamHashes.set('encrypted_model_parameters/manifest.json',storeManifest.sha256);
    const manifest=await destination.getFileHandle('manifest.json',{create:true});
    const writer=await manifest.createWritable();let index=0;
    try {
      const header=JSON.stringify({schema:'latti-ai.browser-runner.v1',state:'committed',
        deploymentMode:'server_provisioned_runner',parameterLoadingMode:'runtime_lazy',profileId:profile.profileId,keyIdentity,
        runtimeMetrics:metadata.runtimeMetrics});
      await writer.write(header.slice(0,-1)+',"files":{');
      for(const [name,file]of publicFiles) {
        const snapshot=await file.getFile();
        const digest=streamHashes.get(name);
        if(!digest)throw new Error('Missing generated file digest');
        const entry={bytes:String(snapshot.size),sha256:digest};
        await writer.write((index++?',':'')+JSON.stringify(name)+':'+JSON.stringify(entry));
      }
      await writer.write('}}\n');check();await writer.close();
    }catch(error){await writer.abort().catch(()=>{});throw error;}
    retained=true;timings.totalMs=performance.now()-start;return {directory:destination,manifest,evaluationContext:evaluation,timings};
  }catch(error){failure=error;throw error;}finally {
    const actions=[];
    if(pool)actions.push(()=>pool.close());
    if(producer)actions.push(()=>producer.close());
    if(!retained&&destination&&options.outputDirectory)actions.push(()=>options.outputDirectory.removeEntry(active.jobId,{recursive:true}));
    if(!retained||options.outputDirectory)actions.push(()=>job.cleanup());
    else actions.push(()=>job.directory.removeEntry('work',{recursive:true}));
    await cleanupAfter(failure,actions);
  }
}

async function preflightServer(options,runIndex) {
  const expected=inputNames(),provided=Object.keys(options.inputDirectories||{}).sort();
  if(JSON.stringify(expected)!==JSON.stringify(provided)) throw new Error('Input directories must match the exact task input IDs');
  const maps=new Map();let cases;
  for(const name of expected) {
    const list=await files(options.inputDirectories[name],/\.csv$/i),byCase=new Map();
    if(!list.length) throw new Error(name+': empty CSV directory');
    for(const file of list) {const id=caseId(file),key=id.normalize('NFC').toLowerCase();if(byCase.has(key)) throw new Error('Duplicate case: '+id);byCase.set(key,{id,file});}
    if(cases&&(cases.size!==byCase.size||[...cases.keys()].some(key=>byCase.get(key)?.id!==cases.get(key).id))) throw new Error('Input directories contain different case IDs');
    cases??=byCase;maps.set(name,byCase);
  }
  const ids=[...cases.values()].map(value=>value.id).sort();
  if(runIndex) {
    const bound=[...runIndex.cases].sort();
    if(JSON.stringify(bound)!==JSON.stringify(ids))throw new Error('Run and encryption batch case sets differ');
  }
  return {names:expected,maps,cases:ids};
}

async function expectedCases(batch) {
  if(!batch?.directory||!batch?.manifest) throw new Error('Server results require the input BatchResult');
  const metadata=await batch.manifest.getFile();
  if(metadata.size>1024*1024) throw new Error('METADATA_BUDGET_EXCEEDED');
  const manifest=JSON.parse(await metadata.text());
  if(manifest.state!=='committed'||manifest.profileId!==profile.profileId||manifest.keyIdentity!==keyIdentity) throw new Error('Invalid input batch manifest');
  const cases=new Set(),file=await(await batch.directory.getFileHandle(safeName(manifest.entries))).getFile();
  const reader=file.stream().pipeThrough(new TextDecoderStream('utf-8',{fatal:true})).getReader();let partial='',bytes=0;
  try {
    for(;;) {
      check();const {value,done}=await reader.read();if(done) break;
      bytes+=value.length*2;if(bytes>64*1024*1024) throw new Error('METADATA_BUDGET_EXCEEDED');
      partial+=value;let end;
      while((end=partial.indexOf('\n'))>=0) {
        const line=partial.slice(0,end);partial=partial.slice(end+1);
        const record=JSON.parse(line);cases.add(safeName(record.case_id));
        if(cases.size>100000) throw new Error('METADATA_BUDGET_EXCEEDED');
      }
      if(partial.length>128*1024) throw new Error('Invalid case manifest line');
    }
    if(partial||!cases.size) throw new Error('Incomplete or empty case manifest');
    return cases;
  } finally {await reader.cancel().catch(()=>{});reader.releaseLock();}
}

async function batch(encrypting,options) {
  const started=performance.now(),timings={transforms:{},completedEntries:0};
  const inputWorkers=encrypting?(options.inputWorkers??(options.mode==='server'?4:1)):1;
  const decryptWorkers=encrypting?1:(options.decryptWorkers??4);
  if(![1,2,4].includes(inputWorkers)||inputWorkers>1&&options.mode!=='server')throw Error('inputWorkers supports 1, 2 or 4 in server mode');
  if(![1,2,4].includes(decryptWorkers))throw Error('decryptWorkers must be 1, 2 or 4');
  if(!encrypting&&!privateContext)throw Error('Model-side private keys are required for decryption');
  if(encrypting)timings.inputWorkers=inputWorkers;
  else timings.decryptWorkers=decryptWorkers;
  const addTimings=(target,source)=>{for(const [name,value]of Object.entries(source||{})){
    if(typeof value==='number')target[name]=(target[name]||0)+value;
    else if(value&&typeof value==='object')addTimings(target[name]??={},value);
  }};
  const completed=converted=>{addTimings(timings.transforms,converted.timings);timings.completedEntries++;
    progress('batch-entry-completed',0,{completedEntries:timings.completedEntries});};
  const server=options.mode==='server';
  if(server&&!encrypting) {
    requireFeature(options.outputName,false);
    if(Object.keys(task.task_output_param).length!==1) throw new Error('Server naming requires one selected task output');
  }
  const binding={runManifestsRead:0,sampleManifestsRead:0,runIndexMs:0,sampleManifestMs:0,crossingHashMs:0,sourceBindingMs:0,totalMs:0};
  const runIndex=server&&encrypting&&options.run&&inputContract?await openRunIndex(options.run,inputContract,binding):undefined;
  if(server&&encrypting)timings.binding=binding;
  const directRun=server&&encrypting&&options.run&&!options.inputDirectories;
  let preflight;
  if(directRun){
    if(!runIndex)throw Error('A bound prefix run is required for tensor encryption');
    const cases=runIndex.cases,seen=new Set();
    for(const id of cases){safeName(id);checkedZipName(id);const key=id.normalize('NFC').toLowerCase();if(id.includes('__')||seen.has(key))throw Error('Invalid or duplicate run case ID');seen.add(key);}
    if(!cases.length||cases.length>100000)throw Error('Invalid run case count');
    preflight={names:inputNames(),cases:[...cases].sort()};
  }else preflight=server&&encrypting?await preflightServer(options,runIndex):undefined;
  const list=!server?await files(options.inputDirectory,encrypting?/\.csv$/i:/\.ct\.bin$/i):undefined;
  if(list&&!list.length) throw new Error('Empty input directory');
  if(!server) requireFeature(encrypting?options.inputName:options.outputName,encrypting);
  const job=await jobDirectory(active.jobId);let retained=false,writer,failure,pool,count=0n;
  try {
    const output=options.outputDirectory?await options.outputDirectory.getDirectoryHandle(active.jobId,{create:true}):await job.directory.getDirectoryHandle('output',{create:true});
    const work=await job.directory.getDirectoryHandle('work',{create:true});
    const entries=await output.getFileHandle('entries.jsonl',{create:true});writer=await entries.createWritable();
    let archive;
    const decryptEntries=async function*(tasks){
      if(decryptWorkers>1){
        pool=await openDecryptPool({workers:decryptWorkers,config:JSON.stringify(task),directory:work,signal:active.controller.signal,
          key:{...privateContext,parameters:initialParameters,bootstrap:profile.keyPlan.bootstrapping,profileId:profile.profileId,keyIdentity},
          onProgress:(lane,p,metrics)=>progress('decrypt-worker-'+lane,p.bytes,{decryptPool:{worker:lane,wasmBytes:metrics.workerWasmPeakBytes.reduce((a,b)=>a+b,0)}})});
        timings.pool=pool.metrics;
      }
      const started=performance.now(),metrics=pool?.metrics||{peakOutstanding:0};
      for await(const {task:entry,result}of orderedInputs(tasks,(entry,lane)=>pool?pool.decrypt(entry,lane):
        transform(false,{outputName:entry.outputName,ciphertextFile:entry.source,plaintextTarget:entry.target,outputFormat:entry.outputFormat},work),decryptWorkers,metrics)){
        check();active.entry=entry.name;
        yield {entry,result};
      }
      timings.decryptionPipelineMs=performance.now()-started;
    };
    const record=async(case_id,converted,name=converted.name)=>{
      check();safeName(name);const file=await output.getFileHandle(name,{create:true});
      if(!converted.direct)await copyFile(converted.file,file,check);
      const ref=await artifact(output,name,converted.role,file,profile.profileId);
      await writer.write(JSON.stringify({case_id,artifactId:ref.artifactId,role:ref.role,path:name,bytes:ref.bytes,...converted.tensor})+'\n');count++;
      completed(converted);
      return ref;
    };
    if(server&&encrypting) {
      const archiveFile=await output.getFileHandle('input.zip',{create:true}),spoolHandle=await work.getFileHandle('central.tmp',{create:true});
      if(inputWorkers>1){
        let mark=performance.now();
        const exported=await pump(core,'export-public',[],work,{},check,progress,{chunkBytes:1048576,ioMode:'auto',requireSHA256:true});
        const publicKey=exported.get('public'),file=await publicKey.handle.getFile();
        timings.publicContextExportMs=performance.now()-mark;
        pool=await openInputPool({workers:inputWorkers,config:JSON.stringify(task),directory:work,signal:active.controller.signal,
          key:{file,reference:{bytes:String(publicKey.bytes),sha256:publicKey.sha256},parameters:initialParameters,bootstrap:profile.keyPlan.bootstrapping,profileId:profile.profileId,keyIdentity},
          onProgress:(lane,p,metrics)=>progress('input-worker-'+lane,p.bytes,{inputPool:{worker:lane,wasmBytes:metrics.workerWasmPeakBytes.reduce((a,b)=>a+b,0)}})});
        timings.pool=pool.metrics;
      }
      async function* tasks() {
        for(const id of preflight.cases){
          const boundSample=runIndex?await runIndex.sample(id):undefined;
          for(const inputName of preflight.names) {
          active.entry=id+' / '+inputName;
          check();const mark=performance.now();let source;
          if(directRun){
            const {sample,samplePath,get}=boundSample,entries=sample.inputs.filter(v=>v.feature_id===inputName);
            if(entries.length!==1||sample.inputs.length!==preflight.names.length)throw Error('Run crossing feature set differs');
            const entry=entries[0];source=await get(samplePath.slice(0,samplePath.lastIndexOf('/')+1)+(entry.file||entry.csv),entry.sha256);
          }else source=await fileOf(preflight.maps.get(inputName).get(id.normalize('NFC').toLowerCase()).file);
          const tensor=await bindInput({inputName,run:options.run,caseId:id},source,{boundSample,boundSourceVerified:directRun});
          binding.sourceBindingMs+=performance.now()-mark;
          yield {id,inputName,source,tensor};
        }}
      }
      async function* zipEntries() {
        const metrics=pool?.metrics||{peakOutstanding:0};
        for await(const {task:entry,result:converted}of orderedInputs(tasks(),(entry,lane)=>pool?pool.encrypt(entry,lane):
          transform(true,{inputName:entry.inputName,inputFile:entry.source},work,{prepared:entry}),inputWorkers,metrics)){
          const {id,inputName}=entry;active.entry=id+' / '+inputName;check();
          const name=preflight.names.length===1?id+'.ct':id+'__'+inputName+'.ct';
          yield {name,source:fileSource(converted.file)};
          await writer.write(JSON.stringify({case_id:id,inputName,path:name})+'\n');count++;
          completed(converted);
        }
      }
      const zipStarted=performance.now();
      await writeZip(archiveFile,zipEntries(),{spoolHandle,forceZip64:!!options.forceZip64,check});
      timings.encryptionZipPipelineMs=performance.now()-zipStarted;
      binding.totalMs=binding.runIndexMs+binding.sampleManifestMs+binding.sourceBindingMs;
      archive=await artifact(output,'input.zip','ciphertext',archiveFile,profile.profileId);
    } else if(server) {
      const cases=await expectedCases(options.inputBatch);
      const zip=await openZip(fileSource(await fileOf(options.inputFile))),seen=new Set();
      // Validate the complete case set before decrypting any result.
      for await(const entry of zip.entries()) {
        active.entry=entry.name;
        if(!entry.name.endsWith('.result.bin')) throw new Error('Invalid server result entry: '+entry.name);
        const id=entry.name.slice(0,-'.result.bin'.length);safeName(id);
        if(!cases.has(id)||seen.has(id)) throw new Error('Unexpected or duplicate server result: '+id);seen.add(id);
      }
      if(seen.size!==cases.size) throw new Error('Server result archive is missing cases');
      async function* decryptTasks(){
        let index=0;
        for await(const entry of zip.entries()) {
          check();const id=entry.name.slice(0,-'.result.bin'.length),temporary='result-'+(index++)+'.ct.bin',file=await work.getFileHandle(temporary,{create:true});
          await zip.readEntry(entry,file);
          const name=id+(options.outputFormat==='csv'?'.csv':'.bin'),target=await output.getFileHandle(name,{create:true});
          yield {id,name,source:await file.getFile(),target,outputName:options.outputName,outputFormat:options.outputFormat,temporary};
        }
      }
      for await(const {entry,result}of decryptEntries(decryptTasks())){
        await record(entry.id,result,entry.name);await work.removeEntry(entry.temporary);
      }
    } else {
      const names=new Set();
      for(const file of list) {
        const name=safeName(file.name.replace(encrypting?/\.csv$/i:/\.ct\.bin$/i,'')+(encrypting?'.ct.bin':options.outputFormat==='csv'?'.csv':'.bin')),key=name.normalize('NFC').toLowerCase();
        if(names.has(key)) throw new Error('Duplicate output name: '+name);names.add(key);
      }
      if(encrypting)for(const file of list) {
        active.entry=file.name;
        try {await record(file.name.replace(/\.csv$/i,''),await transform(true,{...options,inputFile:file},work));}
        catch(error) {throw setErrorMessage(error,file.name+': '+error.message);}
      }else{
        async function* decryptTasks(){for(const file of list){
          const id=file.name.replace(/\.ct\.bin$/i,''),name=id+(options.outputFormat==='csv'?'.csv':'.bin');
          yield {id,name,source:await fileOf(file),target:await output.getFileHandle(name,{create:true}),outputName:options.outputName,outputFormat:options.outputFormat};
        }}
        for await(const {entry,result}of decryptEntries(decryptTasks()))await record(entry.id,result,entry.name);
      }
    }
    await writer.close();writer=null;check();
    const manifest=await commit(output,archive?[archive]:[],profile.profileId,{entries:'entries.jsonl',count:String(count),keyIdentity,...(!encrypting?{format:options.outputFormat==='csv'?'csv':'raw'}:{})});
    retained=true;
    timings.totalMs=performance.now()-started;
    return {directory:output,manifest,count:String(count),timings,...(archive?{archive}:{})};
  } catch(error) {failure=error;throw error;} finally {
    const actions=[];
    if(pool)actions.push(()=>pool.close());
    if(writer) actions.push(()=>writer.abort());
    if(!retained) {
      if(options.outputDirectory) actions.push(()=>options.outputDirectory.removeEntry(active.jobId,{recursive:true}));
      actions.push(()=>job.cleanup());
    } else if(options.outputDirectory) actions.push(()=>job.cleanup());
    else actions.push(()=>job.directory.removeEntry('work',{recursive:true}));
    await cleanupAfter(failure,actions);
  }
}

async function operate(type,options) {
  if(type==='open') {
    taskDirectory=options.clientDirectory;
    let initial=options.profile;
    if(!initial&&!taskDirectory) {
      const response=await fetch(new URL('./default-profile.json',import.meta.url));if(!response.ok) throw new Error('Default profile unavailable');initial=await response.json();
    }
    if(initial) {initialParameters=initial.parameters;core('init-keys',initialParameters,!!initial.bootstrap);}
    else {
      const [config,parameters]=await Promise.all([read(taskDirectory,'task_config.json'),read(taskDirectory,'ckks_parameter.json')]);
      initialParameters=parameters;core('init',config,parameters);task=JSON.parse(config);
    }
    profile=core('profile').data;
    const parent=options.keyDirectory||taskDirectory;
    keyDirectory=await parent.getDirectoryHandle(profile.profileId,{create:true});
    let pending;
    try {pending=JSON.parse(await read(keyDirectory,'pending.json',1024*1024));}
    catch(error){if(error.name!=='NotFoundError')throw error;}
    if(pending) {
      if(pending.profileId!==profile.profileId)throw new Error('Interrupted setup profile differs');
      let published=false;
      try {published=JSON.parse(await read(keyDirectory,'manifest.json',1024*1024)).state==='committed';}
      catch(error){if(error.name!=='NotFoundError'&&!(error instanceof SyntaxError))throw error;}
      if(!published) {
        for(const [sub,name]of [['public','manifest.json'],['public','eval_context.bin'],['secret','full_context.bin']]) {
          try {await(await keyDirectory.getDirectoryHandle(sub)).removeEntry(name);}
          catch(error){if(error.name!=='NotFoundError')throw error;}
        }
        try {await keyDirectory.removeEntry('manifest.json');}catch(error){if(error.name!=='NotFoundError')throw error;}
      }
      await keyDirectory.removeEntry('pending.json');
    }
    if(taskDirectory) await bindTask(taskDirectory);
    return {profileId:profile.profileId};
  }
  if(type==='bindTask') return bindTask(options.clientDirectory);
  if(type==='setup') {
    const result=await setup(options),ref=result.fullContext;
    privateContext={file:await ref.file.getFile(),reference:{bytes:ref.bytes,sha256:ref.sha256}};
    return result;
  }
  if(type==='restore') {
    if(options.evaluationContext!==undefined&&!['defer','verify'].includes(options.evaluationContext))throw new Error('Unknown evaluation context validation mode');
    keyReady=false;keyIdentity=undefined;privateContext=undefined;
    const start=performance.now(),timings={};
    let mark=performance.now();const manifest=await keyManifest();timings.manifestMs=performance.now()-mark;
    const full=manifest.artifacts.find(ref=>ref.role==='private-full');
    if(full?.path!=='secret/full_context.bin'||!/^[a-f0-9]{64}$/.test(full.sha256||''))throw new Error('Invalid full context reference');
    const file=await(await(await keyDirectory.getDirectoryHandle('secret')).getFileHandle('full_context.bin')).getFile();
    if(String(file.size)!==full.bytes||file.size>64*1024*1024)throw new Error('Full context size exceeds profile bound');
    const job=await jobDirectory(active.jobId);let failure;
    try {
      mark=performance.now();
      if(await hashFile(file,job.directory,'hash-full')!==full.sha256)throw new Error('Full key context hash mismatch');
      timings.fullContextHashMs=performance.now()-mark;mark=performance.now();
      await pump(core,'restore',['',String(file.size)],job.directory,{full:fileSource(file)},check,progress);
      timings.restoreKeysMs=performance.now()-mark;mark=performance.now();
      keyIdentity=core('key-identity').data;
      if(manifest.keyIdentity!==keyIdentity)throw new Error('Restored key identity differs');
      timings.keyIdentityMs=performance.now()-mark;mark=performance.now();
      timings.evaluationContextValidationMs=0;
      if(options.evaluationContext==='verify'){await validateEvaluationContext();timings.evaluationContextValidationMs=performance.now()-mark;}
      timings.totalMs=performance.now()-start;
    }catch(error){failure=error;keyIdentity=undefined;throw error;}
    finally{await cleanupAfter(failure,[()=>job.cleanup()]);}
    keyReady=true;privateContext={file,reference:{bytes:full.bytes,sha256:full.sha256}};
    return {profileId:profile.profileId,keyIdentity,timings,evaluationContextValidation:options.evaluationContext==='verify'?'verified':'deferred'};
  }
  if(type==='validateEvaluationContext') {
    if(!keyReady)throw new Error('Restore keys before evaluation context validation');
    return validateEvaluationContext();
  }
  if(type==='exportPublicContext'||type==='importPublicContext') {
    const importing=type==='importPublicContext';
    if(!importing&&!keyReady)throw new Error('Public key required');
    const job=await jobDirectory(active.jobId);let failure,retained=false;
    try {
      if(importing) {
        keyReady=false;keyIdentity=undefined;privateContext=undefined;
        const file=await fileOf(options.inputFile);
        if(file.size>64*1024*1024)throw new Error('Public context exceeds profile bound');
        await pump(core,'import-public',['',String(file.size)],job.directory,{public:fileSource(file)},check,progress);
        keyIdentity=core('key-identity').data;keyReady=true;
        return {profileId:profile.profileId,keyIdentity};
      }
      const outputs=await pump(core,'export-public',[],job.directory,{},check,progress);
      const directory=options.outputDirectory?await options.outputDirectory.getDirectoryHandle(active.jobId,{create:true}):await job.directory.getDirectoryHandle('output',{create:true});
      const file=await directory.getFileHandle('public_context.bin',{create:true});
      await copyFile(outputs.get('public').handle,file,check);
      const ref=await artifact(directory,file.name,'public-encryption',file,profile.profileId);
      ref.sha256=await hashFile(file,job.directory,'hash-public');
      const manifest=await commit(directory,[ref],profile.profileId,{keyIdentity});
      retained=true;return {...ref,manifest};
    } catch(error){failure=error;throw error;} finally {
      await cleanupAfter(failure,retained&&!options.outputDirectory?['public.part','hash-public'].map(name=>()=>job.directory.removeEntry(name,{recursive:true})): [()=>job.cleanup()]);
    }
  }
  if(type==='close') {core('close');keyReady=false;privateContext=undefined;task=undefined;return;}
  if(type==='provisionRunner') {
    if(!keyReady)throw new Error('Client keys must be setup or restored');
    return provisionRunner(options);
  }
  if(!keyReady||!task) throw new Error('Client keys and a bound task are required');
  if(type==='encrypt'||type==='decrypt') return single(type==='encrypt',options);
  if(type==='decryptOutputs') return decryptOutputs(options);
  if(type==='encryptBatch'||type==='decryptBatch') return batch(type==='encryptBatch',options);
  throw new Error('Unknown command');
}

const commands=new Set(['open','bindTask','setup','restore','validateEvaluationContext','exportPublicContext','importPublicContext','encrypt','decrypt','decryptOutputs','provisionRunner','encryptBatch','decryptBatch','close']);
onmessage=({data})=>{
  if(!data||data.protocolVersion!==PROTOCOL_VERSION||!Number.isSafeInteger(data.requestId)||data.requestId<=0||typeof data.jobId!=='string'||typeof data.type!=='string') {
    send('error',data?.requestId||0,data?.jobId||sessionJobId,{code:'PROTOCOL_ERROR',phase:'protocol',message:'Invalid protocol v2 envelope',retryable:false});return;
  }
  if(data.type==='cancel') {
    const accepted=active?.requestId===data.targetRequestId;
    if(accepted) active.controller.abort();
    send('result',data.requestId,data.jobId,{result:{accepted}});return;
  }
  if(!commands.has(data.type)) {send('error',data.requestId,data.jobId,{code:'PROTOCOL_ERROR',phase:'protocol',message:'Unknown command',retryable:false});return;}
  if(data.type==='close') {closing=true;active?.controller.abort();}
  queue=queue.then(async()=>{
    if((closing&&data.type!=='close')||state==='closed'||state==='failed') {
      send('error',data.requestId,data.jobId,{code:'SESSION_CLOSED',phase:'session',message:'Browser client is closed',retryable:false});return;
    }
    active={requestId:data.requestId,jobId:data.jobId,start:performance.now(),controller:new AbortController()};state='busy';
    try {
      await runtimeReady;
      const result=await navigator.locks.request('latti-shared-export',{mode:'exclusive',signal:active.controller.signal},()=>operate(data.type,data));
      state=data.type==='close'?'closed':'idle';
      progress(data.type,active.progress?.bytes||'0',{},true);
      if(data.type==='setup') for(const artifact of [result.evalContext,result.fullContext]) send('artifact',data.requestId,data.jobId,{artifact});
      if(data.type==='encrypt'||data.type==='decrypt') send('artifact',data.requestId,data.jobId,{artifact:result});
      send('result',data.requestId,data.jobId,{result});
    } catch(error) {
      state=runtimeFailure?'failed':'idle';
      if((error.code==='CANCELLED'||error.name==='AbortError')&&!error.cleanupFailed) send('cancelled',data.requestId,data.jobId,{reason:'Operation stopped; uncommitted files removed'});
      else send('error',data.requestId,data.jobId,{code:error.cleanupFailed&&(error.code==='CANCELLED'||error.name==='AbortError')?'OPFS_CLEANUP_FAILED':typeof error.code==='string'?error.code:({QuotaExceededError:'OPFS_QUOTA_EXCEEDED',NotAllowedError:'PERMISSION_DENIED',NotFoundError:'FILE_NOT_FOUND'}[error.name]||'WORKER_OPERATION_FAILED'),phase:active.progress?.phase||data.type,...(active.entry?{entry:active.entry}:{}),message:error.message||String(error),retryable:false});
    } finally {active=undefined;}
  });
};
