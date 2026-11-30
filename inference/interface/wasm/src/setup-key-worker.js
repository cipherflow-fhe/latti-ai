import './wasm_exec.js';
import {BUILD_INFO} from './build-info.js';
let go,runtimeFailure,operation,element,role,produced=0,expected=0;
const core=(...args)=>{if(runtimeFailure)throw runtimeFailure;const result=lattiCore(...args);if(result.error)throw new Error(result.error);return result;};
const runtime=(async()=>{
 go=new Go();const response=await fetch(new URL('./latti_client.wasm',import.meta.url));if(!response.ok)throw new Error('Setup WASM fetch failed');
 const {instance}=await WebAssembly.instantiate(await response.arrayBuffer(),go.importObject);
 go.run(instance).then(()=>{runtimeFailure=new Error('Setup WASM exited');},error=>{runtimeFailure=error;});
 const deadline=performance.now()+30000;
 while(typeof globalThis.lattiCore!=='function'){if(runtimeFailure)throw runtimeFailure;if(performance.now()>deadline)throw new Error('Setup WASM startup timed out');await new Promise(resolve=>setTimeout(resolve,0));}
 if(core('info').data.build!==BUILD_INFO.build)throw new Error('Setup Worker build differs');
})();
runtime.catch(()=>{});
function nextChunk(){
 for(;;){
  const event=core('next',operation).data;
  if(event.type==='write-chunk'){
   if(event.outputId!==role+'-key'||Number(event.offset)!==produced||event.chunk.byteLength>1048576)throw new Error('Invalid setup key chunk');
   produced+=event.chunk.byteLength;if(produced>expected)throw new Error('Setup key length exceeds plan');
   return {element,chunk:event.chunk};
  }
  if(event.type==='begin-output')continue;
  if(event.type==='end-output'){if(Number(event.bytes)!==expected||produced!==expected)throw new Error('Setup key length differs');continue;}
  if(event.type==='done'){operation=undefined;return {element,done:true,timings:event.timings};}
  throw new Error(event.message||'Setup key generation failed');
 }
}
let queue=Promise.resolve();
onmessage=({data})=>{queue=queue.then(async()=>{
 try{
  if(data.build!==BUILD_INFO.build||!Number.isSafeInteger(data.id))throw new Error('Invalid setup Worker envelope');
  await runtime;let result;
  if(data.type==='init'){
   if(!(data.secret instanceof Uint8Array)||data.secret.byteLength>32*1024*1024)throw new Error('Invalid shared setup secret');
   const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data.secret)),b=>b.toString(16).padStart(2,'0')).join('');
   if(digest!==data.secretSHA256)throw new Error('Shared setup secret differs');
   if(!['residual','bootstrap'].includes(data.role))throw new Error('Invalid setup phase');
   role=data.role;core('close');core('init-keys',data.parameters,!!data.bootstrap);if(core('profile').data.profileId!==data.profileId)throw new Error('Setup profile differs');
   try{core(role+'-secret',data.secret);}finally{data.secret.fill(0);}
   result={profileId:data.profileId};
  }else if(data.type==='generate'){
   if(operation)throw new Error('Setup Worker already generating a key');
   element=data.element;expected=Number(data.keyBytes);produced=0;
   if(!Number.isSafeInteger(expected)||expected<=0)throw new Error('Invalid setup key plan size');
   operation=core('start',role+(element==='rlk'?'-relinearization':'-galois'),element,'','1048576').data;result=nextChunk();
  }else if(data.type==='next'){
   if(!operation||element!==data.element)throw new Error('Setup key request differs');result=nextChunk();
  }else throw new Error('Unknown setup Worker request');
  postMessage({id:data.id,result},result.chunk?[result.chunk.buffer]:[]);
 }catch(error){if(data.secret instanceof Uint8Array)data.secret.fill(0);postMessage({id:data.id,error:error.message||String(error)});}
});};
