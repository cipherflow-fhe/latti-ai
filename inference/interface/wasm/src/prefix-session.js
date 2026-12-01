// One bounded prefix session per operation, reused across serial samples.
export async function openPrefixSession({loadORT,model,externalData,executionProvider='auto',hasFloat64=false}) {
 if(!['auto','wasm','webgpu'].includes(executionProvider))throw new Error('Invalid prefix executionProvider');
 const metrics={requested:executionProvider,backend:'wasm',sessionCreations:0,runs:0,initializationMs:0,inferenceMs:0,fallbackReason:null,adapter:null};
 let session,ort,deviceLost=false,closed=false;
 externalData=externalData.slice();
 const build=async backend=>{
  await session?.release();session=undefined;
  const start=performance.now();ort=await loadORT(backend);
  session=await ort.InferenceSession.create(model,{executionProviders:backend==='webgpu'?['webgpu','wasm']:['wasm'],externalData,
   ...(hasFloat64?{graphOptimizationLevel:'basic'}:{})});
  metrics.initializationMs+=performance.now()-start;metrics.sessionCreations++;metrics.backend=backend;
  if(backend==='webgpu')ort.env.webgpu.device?.lost.then(()=>{deviceLost=true;});
  else {model=null;externalData=[];}
 };
 let backend='wasm';
 if(executionProvider!=='wasm'&&!hasFloat64){
  try{
   const adapter=await globalThis.navigator?.gpu?.requestAdapter({powerPreference:'high-performance'});
   if(adapter){
    ort=await loadORT('webgpu');ort.env.webgpu.adapter=adapter;
    const info=adapter.info;metrics.adapter=info?{vendor:info.vendor,architecture:info.architecture,device:info.device,description:info.description}:null;
    backend='webgpu';
   }else metrics.fallbackReason='No WebGPU adapter';
  }catch(error){metrics.fallbackReason='WebGPU adapter unavailable: '+error.message;}
 }else if(hasFloat64&&executionProvider!=='wasm')metrics.fallbackReason='float64 requires CPU';
 try{await build(backend);}catch(error){
  if(backend==='wasm')throw error;
  metrics.fallbackReason='WebGPU initialization: '+error.message;await build('wasm');
 }
 return {metrics,get runtime(){return ort;},async run(feeds,outputs){
  if(closed)throw new Error('Prefix session closed');
  const start=performance.now();
  try{
   let result;
   try{
    if(deviceLost&&metrics.backend==='webgpu')throw new Error('WebGPU device lost');
    result=await session.run(feeds,outputs);
    if(deviceLost&&metrics.backend==='webgpu'){for(const tensor of Object.values(result))tensor.dispose();throw new Error('WebGPU device lost');}
   }catch(error){
    if(metrics.backend!=='webgpu')throw error;
    metrics.fallbackReason='WebGPU execution: '+error.message;
    await build('wasm');
    // ORT entry modules may have distinct Tensor constructors. Rewrap the same
    // current-sample CPU arrays when switching modules, without reloading inputs.
    const cpuFeeds={};
    try{
     for(const [name,tensor]of Object.entries(feeds))cpuFeeds[name]=new ort.Tensor(tensor.type,tensor.data,tensor.dims);
     result=await session.run(cpuFeeds,outputs);
    }finally{for(const tensor of Object.values(cpuFeeds))tensor.dispose();}
   }
   metrics.runs++;return result;
  }finally{metrics.inferenceMs+=performance.now()-start;}
 },async close(){if(closed)return;closed=true;await session?.release();session=undefined;model=null;externalData=[];}};
}
