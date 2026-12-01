import './wasm_exec.js';
import {BUILD_INFO} from './build-info.js';
import {pump,fileSource} from './io.js';
import {rawTensorSource} from './tensor.js';
import {stageCSV} from './csv.js';
import {decryptTensor} from './decrypt.js';
let go,clientReady=false,runtimeFailure,inputDirectory,inputCancelled=false,privateClient=false,task;
const core=(...args)=>{if(runtimeFailure)throw runtimeFailure;const result=lattiCore(...args);if(result.error)throw new Error(result.error);return result;};
const runtime=(async()=>{
  go=new Go();const response=await fetch(new URL('./latti_client.wasm',import.meta.url));
  if(!response.ok)throw new Error('Parameter WASM fetch failed');
  const {instance}=await WebAssembly.instantiate(await response.arrayBuffer(),go.importObject);
  go.run(instance).then(()=>{runtimeFailure=new Error('Parameter WASM exited');},error=>{runtimeFailure=error;});
  const deadline=performance.now()+30000;
  while(typeof globalThis.lattiCore!=='function'){if(runtimeFailure)throw runtimeFailure;if(performance.now()>deadline)throw new Error('Parameter WASM startup timed out');await new Promise(resolve=>setTimeout(resolve,0));}
  const info=core('info').data;if(info.build!==BUILD_INFO.build||info.protocolVersion!==BUILD_INFO.protocolVersion)throw new Error('Parameter WASM build differs');
})();
runtime.catch(()=>{});
let queue=Promise.resolve();
onmessage=({data})=>{
 if(data.type==='stop-input')inputCancelled=true;
 queue=queue.then(async()=>{
  try {
    if(data.build!==BUILD_INFO.build||!Number.isSafeInteger(data.id))throw new Error('Invalid parameter Worker envelope');
    await runtime;let result;
    if(data.type==='stop-input'){
      core('close');clientReady=false;privateClient=false;result={stopped:true};
    }else if(data.type==='init'){
      const {file,reference,parameters,bootstrap,profileId,keyIdentity}=data;
      if(file.size>64*1024*1024||String(file.size)!==reference.bytes)throw new Error('Parameter public key size differs');
      const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await file.arrayBuffer())),b=>b.toString(16).padStart(2,'0')).join('');
      if(hash!==reference.sha256)throw new Error('Parameter public key hash differs');
      clientReady=false;
      if(data.config){core('init',data.config,parameters);task=JSON.parse(data.config);}else core('init-keys',parameters,bootstrap);
      if(core('profile').data.profileId!==profileId)throw new Error('Parameter key profile differs');
      privateClient=data.keyRole==='private-full';
      await pump(core,privateClient?'restore':'import-public',['',String(file.size)],{},privateClient?{full:fileSource(file)}:{public:fileSource(file)},()=>{},()=>{});
      if(core('key-identity').data!==keyIdentity)throw new Error('Parameter key identity differs');
      inputDirectory=data.directory;clientReady=true;result={keyIdentity};
    }else if(data.type==='encrypt'&&clientReady){
      result=core('parameter-encrypt',String(data.level),String(data.scale),data.bytes).data;
    }else if(data.type==='encrypt-input'&&clientReady&&inputDirectory){
      const check=()=>{if(inputCancelled)throw Object.assign(new Error('Input worker cancelled'),{code:'CANCELLED'});};check();
      const started=performance.now(),timings={};let mark=started,source;
      if(data.tensor){source=rawTensorSource(data.file,data.tensor);timings.binaryPrepareMs=performance.now()-mark;}
      else{const numeric=await inputDirectory.getFileHandle('numeric.tmp',{create:true});await stageCSV(data.file,numeric,check);source=fileSource(numeric);timings.csvStageMs=performance.now()-mark;}
      mark=performance.now();
      const progress=(phase,bytes,event={})=>postMessage({id:data.id,progress:{phase,bytes:String(bytes),wasmBytes:go.mem.buffer.byteLength,heapBytes:event.heapBytes||0}});
      const output=await pump(core,'encrypt',[data.inputName,String(await source.size)],inputDirectory,{values:source},check,progress,{chunkBytes:1048576,ioMode:'auto'});
      timings.cryptoMs=performance.now()-mark;timings.cryptoDetail=output.timings;timings.totalMs=performance.now()-started;
      result={file:output.get('ciphertext').handle,timings};
    }else if(data.type==='decrypt-output'&&clientReady&&privateClient&&inputDirectory){
      const check=()=>{if(inputCancelled)throw Object.assign(new Error('Decrypt worker cancelled'),{code:'CANCELLED'});};check();
      const progress=(phase,bytes,event={})=>postMessage({id:data.id,progress:{phase,bytes:String(bytes),wasmBytes:go.mem.buffer.byteLength,heapBytes:event.heapBytes||0}});
      const packing=task.task_output_param[data.outputName];if(!packing)throw Error('Unknown decrypt output');
      result=await decryptTensor({core,source:data.file,work:inputDirectory,target:data.target,outputName:data.outputName,packing,outputFormat:data.outputFormat,check,progress});
    }else throw new Error('Parameter Worker not initialized');
    postMessage({id:data.id,result},result.bytes?[result.bytes.buffer]:[]);
  }catch(error){postMessage({id:data.id,error:error.message||String(error)});}
});};
