import {BUILD_INFO} from './build-info.js';

// A bounded set of crypto lanes. Each holds at most one vector/result; the model Worker is
// serialized, while the independent crypto Workers can run on separate cores.
export async function openParameterPool({plan,producer,key,signal,workers=4}) {
  if(![2,4,8].includes(workers))throw new Error('Parameter pool workers must be 2, 4 or 8');
  const lanes=[],pending=new Map();let nextId=0,closed=false,readQueue=Promise.resolve(),nextTask=0;
  const metrics={workers,initializationMs:0,materializationMs:0,workerBusyMs:Array(workers).fill(0),completed:Array(workers).fill(0),crypto:{},peakOutstanding:0};
  const fail=error=>{for(const request of pending.values())request.reject(error);pending.clear();};
  const close=()=>{if(closed)return;closed=true;for(const lane of lanes)lane.terminate();signal.removeEventListener('abort',abort);fail(Object.assign(new Error('Parameter pool closed'),{code:'CANCELLED'}));};
  const abort=()=>close();signal.addEventListener('abort',abort,{once:true});
  const request=(lane,type,fields,transfer=[])=>new Promise((resolve,reject)=>{
    if(closed||signal.aborted){reject(Object.assign(new Error('Parameter pool cancelled'),{code:'CANCELLED'}));return;}
    const id=++nextId,timer=setTimeout(()=>{const error=new Error('Parameter crypto Worker timed out');fail(error);close();},120000);
    pending.set(id,{resolve:value=>{clearTimeout(timer);resolve(value);},reject:error=>{clearTimeout(timer);reject(error);}});
    try{lane.postMessage({id,type,build:BUILD_INFO.build,...fields},transfer);}catch(error){pending.delete(id);reject(error);}
  });
  const tasks=[];for(let argument=0;argument<plan.length;argument++)for(let flat=0;flat<plan[argument].count;flat++)tasks.push({argument,flat});
  const results=new Map();
  const launch=()=>{
    if(nextTask>=tasks.length||closed)return;
    const ordinal=nextTask++,task=tasks[ordinal],laneIndex=ordinal%workers,item=plan[task.argument];
    const operation=(async()=>{
      const read=readQueue.then(async()=>{if(closed)throw new Error('Parameter pool closed');const start=performance.now();const bytes=await producer.value(item.id,task.flat);metrics.materializationMs+=performance.now()-start;return bytes;});
      readQueue=read.then(()=>{},()=>{});
      const bytes=await read;
      if(!(bytes instanceof Uint8Array)||bytes.byteLength!==item.slots*8)throw new Error('Invalid parameter materialization length');
      const start=performance.now();const result=await request(lanes[laneIndex],'encrypt',{level:item.level,scale:item.scale,bytes},[bytes.buffer]);
      metrics.workerBusyMs[laneIndex]+=performance.now()-start;metrics.completed[laneIndex]++;
      for(const [name,value]of Object.entries(result.timings))metrics.crypto[name]=(metrics.crypto[name]||0)+value;
      return result.bytes;
    })();
    operation.catch(()=>{});results.set(`${task.argument}:${task.flat}`,operation);metrics.peakOutstanding=Math.max(metrics.peakOutstanding,results.size);
  };
  try{
    const start=performance.now();
    for(let i=0;i<workers;i++){
      const worker=new Worker(new URL('./parameter-crypto-worker.js',import.meta.url),{type:'module'});lanes.push(worker);
      worker.onmessage=({data})=>{const request=pending.get(data.id);if(!request)return;pending.delete(data.id);data.error?request.reject(new Error(data.error)):request.resolve(data.result);};
      worker.onerror=()=>{fail(new Error('Parameter crypto Worker failed'));close();};
      worker.onmessageerror=()=>{fail(new Error('Parameter crypto Worker message failed'));close();};
    }
    await Promise.all(lanes.map(lane=>request(lane,'init',key)));metrics.initializationMs=performance.now()-start;
    for(let i=0;i<workers;i++)launch();
    return {metrics,async value(argument,flat){
      const id=`${argument}:${flat}`,operation=results.get(id);if(!operation)throw new Error('Out-of-order parameter request');
      const bytes=await operation;results.delete(id);launch();return bytes;
    },close};
  }catch(error){close();throw error;}
}
