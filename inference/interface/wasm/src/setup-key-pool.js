import {BUILD_INFO} from './build-info.js';

// One key and at most one acknowledged chunk per lane. The coordinator reads
// keys in wire order; other lanes remain blocked with bounded output buffers.
export async function openSetupKeyPool({workers,parameters,profileId,secret,elements,keyBytes,signal,role='bootstrap',bootstrap=true}){
 if(!['residual','bootstrap'].includes(role)||![2,4].includes(workers)||!(secret instanceof Uint8Array)||secret.byteLength>32*1024*1024||!elements.length)throw new Error('Invalid setup Worker plan');
 const lanes=[],pending=new Map(),jobs=new Map();let id=0,closed=false,phase;
 const metrics={workers,initializationMs:0,completed:Array(workers).fill(0),crypto:{},phases:{},peakKeys:0,peakChunkBytes:0};
 let phaseStarted,phaseCompleted;
 const fail=error=>{for(const request of pending.values())request.reject(error);pending.clear();};
 const close=()=>{if(closed)return;closed=true;for(const worker of lanes)worker.terminate();signal.removeEventListener('abort',abort);fail(Object.assign(new Error('Setup pool closed'),{code:'CANCELLED'}));};
 const abort=()=>close();signal.addEventListener('abort',abort,{once:true});
 const request=(worker,type,fields={})=>new Promise((resolve,reject)=>{
  if(closed||signal.aborted){reject(Object.assign(new Error('Setup pool cancelled'),{code:'CANCELLED'}));return;}
  const requestId=++id,timer=setTimeout(()=>{fail(new Error('Setup key Worker timed out'));close();},120000);
  const waiter={resolve:value=>{clearTimeout(timer);resolve(value);},reject:error=>{clearTimeout(timer);reject(error);}};pending.set(requestId,waiter);
  try{worker.postMessage({id:requestId,type,build:BUILD_INFO.build,...fields});}catch(error){pending.delete(requestId);waiter.reject(error);}
 });
 const launch=index=>{
  if(index>=elements.length||closed)return;
  const lane=index%workers,bytes=String(BigInt(keyBytes)-(elements[index]==='rlk'?8n:0n)),job={bytes,position:0,chunk:null,packet:request(lanes[lane],'generate',{element:elements[index],keyBytes:bytes})};job.packet.catch(()=>{});
  jobs.set(index,job);metrics.peakKeys=Math.max(metrics.peakKeys,jobs.size);
 };
 try{
  for(let i=0;i<workers;i++){
   const worker=new Worker(new URL('./setup-key-worker.js',import.meta.url),{type:'module'});lanes.push(worker);
   worker.onmessage=({data})=>{const waiter=pending.get(data.id);if(!waiter)return;pending.delete(data.id);data.error?waiter.reject(new Error(data.error)):waiter.resolve(data.result);};
   worker.onerror=()=>{fail(new Error('Setup key Worker failed'));close();};
   worker.onmessageerror=()=>{fail(new Error('Setup key Worker message failed'));close();};
  }
  const initialize=async plan=>{
   if(jobs.size)throw new Error('Setup phase still has pending keys');
   ({role,secret,elements,keyBytes}=plan);
   if(!['residual','bootstrap'].includes(role)||!(secret instanceof Uint8Array)||secret.byteLength>32*1024*1024||!elements.length||metrics.phases[role])throw new Error('Invalid setup phase');
   const start=performance.now();
   const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',secret)),b=>b.toString(16).padStart(2,'0')).join('');
   await Promise.all(lanes.map(lane=>request(lane,'init',{parameters,profileId,bootstrap,role,secret,secretSHA256:digest})));
   phase={initializationMs:performance.now()-start,completed:Array(workers).fill(0),crypto:{},lanes:Array.from({length:workers},()=>({})),wallMs:0};
   metrics.phases[role]=phase;metrics.initializationMs+=phase.initializationMs;
   secret=undefined;
   phaseStarted=performance.now();phaseCompleted=0;
   for(let i=0;i<workers;i++)launch(i);
  };
  await initialize({role,secret,elements,keyBytes});
  return {metrics,initialize,keySize:index=>jobs.get(index)?.bytes,async read(index,offset,length){
   const job=jobs.get(index);if(!job||offset!==BigInt(job.position)||length<=0n||length>1048576n)throw new Error('Out-of-order setup key read: index='+index+', offset='+offset+', expected='+(job?.position??'missing')+', length='+length);
   const result=new Uint8Array(Number(length));let copied=0;
   while(copied<result.byteLength){
    if(!job.chunk){const packet=await job.packet;if(packet.done||packet.element!==elements[index]||!(packet.chunk instanceof Uint8Array))throw new Error('Incomplete setup key');job.chunk=packet.chunk;job.at=0;metrics.peakChunkBytes=Math.max(metrics.peakChunkBytes,job.chunk.byteLength);}
    const count=Math.min(job.chunk.byteLength-job.at,result.byteLength-copied);result.set(job.chunk.subarray(job.at,job.at+count),copied);job.at+=count;copied+=count;job.position+=count;
    if(job.at===job.chunk.byteLength){job.chunk=null;job.packet=request(lanes[index%workers],'next',{element:elements[index]});job.packet.catch(()=>{});}
   }
   if(job.position===Number(job.bytes)){
    const packet=await job.packet;if(!packet.done||packet.element!==elements[index])throw new Error('Trailing setup key bytes');
    const lane=index%workers;metrics.completed[lane]++;phase.completed[lane]++;for(const [key,value]of Object.entries(packet.timings)){metrics.crypto[key]=(metrics.crypto[key]||0)+value;phase.crypto[key]=(phase.crypto[key]||0)+value;phase.lanes[lane][key]=(phase.lanes[lane][key]||0)+value;}
    if(++phaseCompleted===elements.length)phase.wallMs=performance.now()-phaseStarted;
    jobs.delete(index);launch(index+workers);
   }
   return result;
  },close};
 }catch(error){close();throw error;}
}
