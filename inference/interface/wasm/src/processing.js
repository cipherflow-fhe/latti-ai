import {BUILD_INFO} from './build-info.js';
import {processingIO} from './processing-io.js';
import {orderedInputs} from './input-pool.js';
import {cleanupAfter} from './io.js';

// Trusted task modules implement processing.{prepareBatch,initialize?,
// processSample,finishBatch,dispose?}. Only small immutable context is cloned
// once per lane; jobs carry File/Directory handles, never the entire batch.
export async function runProcessingBatch({moduleURL,options={},outputDirectory,workers=4,signal,onProgress=()=>{}}) {
  if(![1,2,4].includes(workers))throw Error('Processing workers must be 1, 2 or 4');
  const check=()=>{if(signal?.aborted)throw Object.assign(Error('Processing cancelled'),{code:'CANCELLED'});};
  check();moduleURL=new URL(moduleURL,import.meta.url).href;
  const start=performance.now(),adapter=(await import(moduleURL)).processing;
  if(!adapter?.prepareBatch||!adapter.processSample||!adapter.finishBatch)throw Error('Task module does not implement the processing lifecycle');
  const name='processing-'+crypto.randomUUID();
  const directory=await outputDirectory.getDirectoryHandle(name,{create:true}),io=processingIO(directory,check);
  const timings={workers,prepareMs:0,initializationMs:0,samplesMs:0,finalizeMs:0,cleanupMs:0,totalMs:0,peakOutstanding:0,completed:0,lanes:[]};
  const lanes=[],pending=new Map();let nextID=0,failed,closed=false;
  const fail=error=>{failed??=error;for(const p of pending.values())if(!p.stopping)p.reject(error);};
  const abort=()=>fail(Object.assign(Error('Processing cancelled'),{code:'CANCELLED'}));
  const request=(lane,type,fields={},stopping=false)=>new Promise((resolve,reject)=>{
    if(!stopping){if(failed){reject(failed);return;}try{check();}catch(error){reject(error);return;}}
    const id=++nextID,timer=setTimeout(()=>{const error=Error('Processing Worker timed out');if(stopping)finish(reject,error);else fail(error);},stopping?5000:120000);
    const finish=(action,value)=>{clearTimeout(timer);pending.delete(id);action(value);};
    pending.set(id,{lane,stopping,resolve:v=>finish(resolve,v),reject:e=>finish(reject,e)});
    try{lanes[lane].postMessage({id,type,build:BUILD_INFO.build,...fields});}catch(error){pending.get(id).reject(error);}
  });
  const close=async()=>{
    if(closed)return;closed=true;
    const stopped=await Promise.allSettled(lanes.map((_,i)=>request(i,'stop',{},true)));
    for(const worker of lanes)worker.terminate();
    for(const p of pending.values())p.reject(Error('Processing Worker closed'));
    signal?.removeEventListener('abort',abort);
    const errors=stopped.filter(r=>r.status==='rejected');if(errors.length)throw new AggregateError(errors.map(r=>r.reason),'Processing Worker cleanup failed');
  };
  try{
    let began=performance.now();
    const {jobs,context,state}=await adapter.prepareBatch(options,io);check();
    if(!Array.isArray(jobs)||!jobs.length||jobs.length>100000)throw Error('Expected 1..100000 processing jobs');
    timings.prepareMs=performance.now()-began;
    signal?.addEventListener('abort',abort,{once:true});check();began=performance.now();
    for(let i=0;i<Math.min(workers,jobs.length);i++){
      const worker=new Worker(new URL('./processing-worker.js',import.meta.url),{type:'module'});lanes.push(worker);
      worker.onmessage=({data})=>{
        const waiter=pending.get(data.id);if(!waiter||waiter.lane!==i)return;
        if(data.build!==BUILD_INFO.build){waiter.reject(Error('WASM_PROTOCOL_VERSION_MISMATCH'));return;}
        if(data.error)waiter.reject(Object.assign(Error(data.error),{code:data.code}));else waiter.resolve(data.result);
      };
      worker.onerror=()=>fail(Error('Processing Worker failed'));
      worker.onmessageerror=()=>fail(Error('Processing Worker message failed'));
    }
    await Promise.all(lanes.map((_,lane)=>request(lane,'init',{moduleURL,context,directory,lane})));
    timings.initializationMs=performance.now()-began;began=performance.now();
    const source=(async function*(){for(const job of jobs){check();yield job;}})(),results=[];
    const execute=async(job,lane)=>{
      const reply=await request(lane,'sample',{job});timings.lanes[lane]=reply.metrics;return reply.value;
    };
    for await(const {result}of orderedInputs(source,execute,lanes.length,timings)){
      check();results.push(result);timings.completed++;onProgress({type:'processing',completed:timings.completed,total:jobs.length,workers});
    }
    check();timings.samplesMs=performance.now()-began;
    // Release per-lane runtime/session resources before publishing the batch.
    began=performance.now();await close();timings.cleanupMs=performance.now()-began;
    check();began=performance.now();const result=await adapter.finishBatch(results,state,io);check();
    timings.finalizeMs=performance.now()-began;timings.coordinator={...io.metrics};
    timings.work={...io.metrics};for(const lane of timings.lanes)for(const [key,value]of Object.entries(lane))timings.work[key]+=value;
    timings.totalMs=performance.now()-start;
    return {...result,directory,timings};
  }catch(error){
    fail(error);await cleanupAfter(error,[close,()=>outputDirectory.removeEntry(name,{recursive:true})]);throw error;
  }
}
