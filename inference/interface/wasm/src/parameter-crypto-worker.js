import './wasm_exec.js';
import {BUILD_INFO} from './build-info.js';
import {pump,fileSource} from './io.js';
let go,clientReady=false,runtimeFailure;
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
onmessage=({data})=>{queue=queue.then(async()=>{
  try {
    if(data.build!==BUILD_INFO.build||!Number.isSafeInteger(data.id))throw new Error('Invalid parameter Worker envelope');
    await runtime;let result;
    if(data.type==='init'){
      const {file,reference,parameters,bootstrap,profileId,keyIdentity}=data;
      if(file.size>64*1024*1024||String(file.size)!==reference.bytes)throw new Error('Parameter public key size differs');
      const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await file.arrayBuffer())),b=>b.toString(16).padStart(2,'0')).join('');
      if(hash!==reference.sha256)throw new Error('Parameter public key hash differs');
      core('init-keys',parameters,bootstrap);
      if(core('profile').data.profileId!==profileId)throw new Error('Parameter key profile differs');
      await pump(core,'import-public',['',String(file.size)],{}, {public:fileSource(file)},()=>{},()=>{});
      if(core('key-identity').data!==keyIdentity)throw new Error('Parameter key identity differs');
      clientReady=true;result={keyIdentity};
    }else if(data.type==='encrypt'&&clientReady){
      result=core('parameter-encrypt',String(data.level),String(data.scale),data.bytes).data;
    }else throw new Error('Parameter Worker not initialized');
    postMessage({id:data.id,result},result.bytes?[result.bytes.buffer]:[]);
  }catch(error){postMessage({id:data.id,error:error.message||String(error)});}
});};
