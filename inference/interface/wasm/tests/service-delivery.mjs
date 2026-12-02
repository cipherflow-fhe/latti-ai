// Real GUI directory authorization + delivered WASM + real Docker FHE API.
// This harness only observes metrics. It never writes inference materials into
// the shared mount; all materialization is done by browser FileSystem handles.
import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {browserHarness} from './browser-harness.mjs';
const exec=promisify(execFile),root=process.env.LATTI_SERVICE_EVIDENCE||'/tmp/latti-v21-delivery-acceptance-20261201';
const delivery=process.env.LATTI_SERVICE_PACKAGE,shared=process.env.LATTI_SERVICE_DATA,picker=process.env.LATTI_DIRECTORY_PICKER_HELPER;
if(!delivery||!shared||!picker)throw Error('Set package/data/picker paths');
const container=process.env.LATTI_CONTAINER_NAME||'latti-fhe-v21',web=process.env.LATTI_DELIVERY_WEB||'http://127.0.0.1:8000',api=process.env.LATTI_SERVICE_API||'http://127.0.0.1:58996';
await mkdir(root,{recursive:true});
const h=await browserHarness(root,{}, {measureGoMemory:true}),stages=[],progress=[],native=[],gpu=[],requests=[],metrics={};let current='startup',sampling=false,gpuBusy=false,lastSample=0;
const save=(name,data)=>writeFile(root+'/'+name,JSON.stringify(data,null,2)+'\n');
const sample=async()=>{
 if(sampling)return;sampling=true;
 try{
  const now=Date.now(),{stdout}=await exec('docker',['top',container,'-eo','pid,comm']);const processes=[];
  for(const line of stdout.trim().split('\n').slice(1)){
   const [pid,command]=line.trim().split(/\s+/);try{const s=await readFile('/proc/'+pid+'/status','utf8');const field=name=>Number(s.match(new RegExp('^'+name+':\\s+(\\d+)','m'))?.[1]||0);processes.push({pid:Number(pid),command,rssKiB:field('VmRSS'),hwmKiB:field('VmHWM')});}catch{}
  }
  let cgroupBytes=null;const pid=processes[0]?.pid;
  if(pid)try{const group=(await readFile('/proc/'+pid+'/cgroup','utf8')).trim().split(':').at(-1);cgroupBytes=Number(await readFile('/sys/fs/cgroup'+group+'/memory.current','utf8'));}catch{}
  native.push({at:now,phase:current,gapMs:lastSample?now-lastSample:0,processes,cgroupBytes});lastSample=now;
 }catch(error){native.push({at:Date.now(),phase:current,error:error.message});}finally{sampling=false;}
};
const timer=setInterval(()=>sample(),250),gpuTimer=setInterval(async()=>{
 if(gpuBusy)return;gpuBusy=true;try{const {stdout}=await exec('nvidia-smi',['--query-gpu=memory.used','--format=csv,noheader,nounits']);gpu.push({at:Date.now(),phase:current,usedMiB:Number(stdout.trim().split('\n')[0])});}catch{}finally{gpuBusy=false;}
},500);
try{
 await h.page.addInitScript(()=>{const original=showDirectoryPicker;globalThis.selectedDirectories=[];globalThis.showDirectoryPicker=async options=>{const handle=await original(options);selectedDirectories.push(handle);return handle;};});
 await h.page.context().route('**/*',route=>{const url=new URL(route.request().url());if(url.hostname==='127.0.0.1'||url.hostname==='localhost'||url.protocol==='blob:'||url.protocol==='data:'){requests.push(url.href);return route.continue();}requests.push('BLOCKED '+url.href);return route.abort();});
 await h.page.exposeFunction('acceptanceStage',async name=>{current=name;stages.push({name,at:Date.now()});await h.beginPhase(name);await save('stage-events.json',stages);console.log('[service acceptance]',name);});
 await h.page.exposeFunction('acceptanceProgress',async event=>{progress.push({at:Date.now(),phase:current,...event});});
 await h.page.exposeFunction('acceptanceMetric',async(name,value)=>{metrics[name]=value;await save('details.json',metrics);});
 await h.page.goto(web+'/');
 for(const [button,path]of [['delivery',delivery],['data',shared]]){
  await h.page.locator('#'+button).click();await new Promise(resolve=>setTimeout(resolve,2000));
  await exec('python3',[picker,path]);
  await h.page.waitForFunction(count=>selectedDirectories.length===count,button==='delivery'?1:2,{timeout:15000});
 }
 const handles=await h.page.evaluate(async()=>{
  const [deliveryDirectory,serviceDirectory]=selectedDirectories;
  const p=await serviceDirectory.getFileHandle('browser-authorization-probe',{create:true}),w=await p.createWritable();await w.write('authorized');await w.close();await serviceDirectory.removeEntry(p.name);
  return {delivery:deliveryDirectory.name,data:serviceDirectory.name,read:await deliveryDirectory.queryPermission({mode:'read'}),write:await serviceDirectory.queryPermission({mode:'readwrite'})};
 });
 await save('directory-permissions.json',handles);
 const started=Date.now();
 const result=await h.page.evaluate(async apiURL=>{
  const {runServiceAcceptance}=await import('/examples/retina/workflow.mjs');
  globalThis.deliveryCheckResult=await runServiceAcceptance({deliveryDirectory:selectedDirectories[0],serviceDirectory:selectedDirectories[1],apiURL,
   onStage:acceptanceStage,onProgress:acceptanceProgress,onMetric:acceptanceMetric});
  return deliveryCheckResult.report;
 },api);
 result.totalWallMs=Date.now()-started;await save('acceptance.json',result);console.log(JSON.stringify({status:result.status,maxAbsError:result.maxAbsError,taskId:result.taskId}));
}catch(error){await save('failure.json',{message:error.message,stack:error.stack,current});console.error(error);process.exitCode=1;}
finally{
 clearInterval(timer);clearInterval(gpuTimer);await sample();
 await save('browser-progress.json',progress);await save('native-memory.json',native);await save('gpu-memory.json',gpu);await save('network.json',requests);
 await h.page.screenshot({path:root+'/final-page.png'}).catch(()=>{});await h.close();await save('browser-memory.json',{rss:h.rss,phases:h.phaseMetrics});
 const {stdout,stderr}=await exec('docker',['logs',container],{maxBuffer:64*1024*1024});await writeFile(root+'/container.log',stdout+stderr);
}
