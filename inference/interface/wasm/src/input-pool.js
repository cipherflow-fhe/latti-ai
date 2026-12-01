import {BUILD_INFO} from './build-info.js';

// Refill a lane only after its previous result has been consumed by the ZIP
// writer. Slow earlier jobs cannot accumulate an unbounded reorder queue.
export async function* orderedInputs(source,run,workers,metrics) {
 const iterator=source[Symbol.asyncIterator](),pending=[];
 const launch=async lane=>{
  const next=await iterator.next();if(next.done)return;
  const promise=Promise.resolve().then(()=>run(next.value,lane));promise.catch(()=>{});
  pending.push({task:next.value,promise,lane});metrics.peakOutstanding=Math.max(metrics.peakOutstanding,pending.length);
 };
 try{
  for(let lane=0;lane<workers;lane++)await launch(lane);
  while(pending.length){const job=pending[0],result=await job.promise;yield {task:job.task,result};pending.shift();await launch(job.lane);}
 }finally{await iterator.return?.();}
}

export async function openInputPool({workers,key,config,directory,signal,onProgress=()=>{}}) {
 return openCryptoPool({workers,key,config,directory,signal,onProgress,operation:'encrypt'});
}

export async function openDecryptPool({workers,key,config,directory,signal,onProgress=()=>{}}) {
 return openCryptoPool({workers,key,config,directory,signal,onProgress,operation:'decrypt'});
}

async function openCryptoPool({workers,key,config,directory,signal,onProgress,operation}) {
 if(![2,4].includes(workers))throw Error('inputWorkers must be 1, 2 or 4');
 const lanes=[],pending=new Map(),stops=new Map();let nextId=0,closed=false,closePromise;
 const metrics={workers,initializationMs:0,peakOutstanding:0,completed:Array(workers).fill(0),workerBusyMs:Array(workers).fill(0),workerWasmPeakBytes:Array(workers).fill(0)};
 const cancelled=()=>Object.assign(new Error('Input pool cancelled'),{code:'CANCELLED'});
 const close=(error=cancelled())=>{
  if(closePromise)return closePromise;closed=true;signal.removeEventListener('abort',abort);
  for(const request of pending.values())request.reject(error);pending.clear();
  // Await pump cleanup/closed SyncAccessHandles before removing job files.
  closePromise=Promise.all(lanes.map(lane=>new Promise((resolve,reject)=>{
   const id=++nextId,timer=setTimeout(()=>reject(new Error('Input Worker did not release its files')),5000);
   stops.set(id,()=>{clearTimeout(timer);resolve();});
   try{lane.postMessage({id,type:'stop-input',build:BUILD_INFO.build});}catch(error){clearTimeout(timer);reject(error);}
  }))).finally(()=>{for(const lane of lanes)lane.terminate();stops.clear();});
  closePromise.catch(()=>{});return closePromise;
 };
 const abort=()=>close();signal.addEventListener('abort',abort,{once:true});
 const request=(lane,type,fields)=>new Promise((resolve,reject)=>{
  if(closed||signal.aborted){reject(cancelled());return;}
  const id=++nextId,timer=setTimeout(()=>close(new Error('Input crypto Worker timed out')),120000);
  pending.set(id,{lane,resolve:v=>{clearTimeout(timer);resolve(v);},reject:e=>{clearTimeout(timer);reject(e);}});
  try{lanes[lane].postMessage({id,type,build:BUILD_INFO.build,...fields});}catch(error){close(error);}
 });
 try{
  const started=performance.now();
  for(let i=0;i<workers;i++){
   const lane=new Worker(new URL('./parameter-crypto-worker.js',import.meta.url),{type:'module'});lanes.push(lane);
   lane.onmessage=({data})=>{
    if(stops.has(data.id)){stops.get(data.id)();stops.delete(data.id);return;}
    if(closed)return;
    const request=pending.get(data.id);if(!request||request.lane!==i)return;
    if(data.progress){metrics.workerWasmPeakBytes[i]=Math.max(metrics.workerWasmPeakBytes[i],data.progress.wasmBytes||0);onProgress(i,data.progress,metrics);return;}
    if(data.error){close(new Error(data.error));return;}
    pending.delete(data.id);request.resolve(data.result);
   };
   lane.onerror=()=>close(new Error('Input crypto Worker failed'));
   lane.onmessageerror=()=>close(new Error('Input crypto Worker message failed'));
  }
  await Promise.all(lanes.map(async(_,i)=>request(i,'init',{...key,keyRole:operation==='decrypt'?'private-full':'public-encryption',config,directory:await directory.getDirectoryHandle('lane-'+i,{create:true})})));
  metrics.initializationMs=performance.now()-started;
  const execute=async(task,lane)=>{
   const fields=operation==='encrypt'?{inputName:task.inputName,file:task.source,tensor:task.tensor}:
    {outputName:task.outputName,file:task.source,target:task.target,outputFormat:task.outputFormat};
   const started=performance.now(),result=await request(lane,operation==='encrypt'?'encrypt-input':'decrypt-output',fields);
   metrics.workerBusyMs[lane]+=performance.now()-started;metrics.completed[lane]++;return result;
  };
  return {metrics,close,[operation]:execute};
 }catch(error){await close(error);throw error;}
}
