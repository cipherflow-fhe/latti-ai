import {BUILD_INFO} from './build-info.js';
import {processingIO} from './processing-io.js';
let adapter,context,io,cancelled=false,queue=Promise.resolve(),initialized=false;
const check=()=>{if(cancelled)throw Object.assign(Error('Processing cancelled'),{code:'CANCELLED'});};
self.onmessage=({data})=>{
  if(data.type==='stop'){
    cancelled=true;
    queue=queue.catch(()=>{}).then(async()=>{
      try{if(initialized)await adapter.dispose?.(context,processingIO(io.directory,()=>{},io.lane));self.postMessage({id:data.id,build:BUILD_INFO.build,result:{metrics:io?.metrics}});}
      catch(error){self.postMessage({id:data.id,build:BUILD_INFO.build,error:error.message});}
    });return;
  }
  queue=queue.then(async()=>{
    try{
      if(data.build!==BUILD_INFO.build)throw Error('WASM_PROTOCOL_VERSION_MISMATCH');
      check();
      if(data.type==='init'){
        adapter=(await import(data.moduleURL)).processing;
        io=processingIO(data.directory,check,data.lane);
        context=adapter.initialize?await adapter.initialize(data.context,io):data.context;
        initialized=true;
        self.postMessage({id:data.id,build:BUILD_INFO.build,result:{}});
      }else if(data.type==='sample'){
        const result=await adapter.processSample(data.job,context,io);check();
        self.postMessage({id:data.id,build:BUILD_INFO.build,result:{value:result,metrics:{...io.metrics}}});
      }else throw Error('Unknown processing operation');
    }catch(error){self.postMessage({id:data.id,build:BUILD_INFO.build,error:error.message,code:error.code});}
  });
};
