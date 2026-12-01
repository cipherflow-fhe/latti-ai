import assert from 'node:assert/strict';
import {mkdtemp} from 'node:fs/promises';
import {browserHarness} from './browser-harness.mjs';
const root=await mkdtemp('/tmp/latti-processing-tests-');
const h=await browserHarness(root,{'/fixtures/':import.meta.dirname+'/fixtures','/delivery/':import.meta.dirname+'/../delivery'});
try{
 const result=await h.page.evaluate(async()=>{
  const api=await import('/dist/index.js');
  if(typeof api.runProcessingBatch!=='function')throw Error('Missing general processing API');
  const opfs=await navigator.storage.getDirectory(),out=await opfs.getDirectoryHandle('processing-tests',{create:true});
  const moduleURL=new URL('/fixtures/processing-module.js',location.href).href,inputFile=new File(['abc'],'input');
  const names=async()=>{const n=[];for await(const entry of out.values())n.push(entry.name);return n.sort();};
  const reports=[];
  for(const requestedWorkers of [undefined,1,2,4]){
   const workers=requestedWorkers??4;
   const result=await api.runProcessingBatch({moduleURL,options:{inputFile},outputDirectory:out,...(requestedWorkers===undefined?{}:{workers})});
   if(result.timings.workers!==workers)throw Error('Processing default must use four Workers');
   if(result.results.map(r=>r.i).join(',')!=='0,1,2,3,4,5,6,7'||result.results.some(r=>r.initialized!==1))throw Error('Ordering or init reuse');
   if(result.timings.work.syncFiles!==8)throw Error('Worker OPFS sync writes were bypassed');
   if(result.timings.peakOutstanding>workers||result.timings.completed!==8)throw Error('Unbounded queue');
   const manifest=JSON.parse(await(await(await result.directory.getFileHandle('manifest.json')).getFile()).text());
   if(manifest.state!=='committed'||manifest.count!==8)throw Error('No final commit');
   let disposed=0;for(let lane=0;lane<workers;lane++)disposed+=Number(await(await(await result.directory.getFileHandle('disposed-'+lane+'.txt')).getFile()).text());
   if(disposed!==8)throw Error('Per-lane context was reinitialized per sample');
   reports.push(result.timings);
  }
  const before=JSON.stringify(await names());
  const reject=async action=>{let failed=false;try{await action();}catch{failed=true;}if(!failed)throw Error('Expected failure');if(JSON.stringify(await names())!==before)throw Error('Residual incomplete job');};
  await reject(()=>api.runProcessingBatch({moduleURL,options:{inputFile,fail:true},outputDirectory:out,workers:4}));
  const controller=new AbortController();
  await reject(()=>api.runProcessingBatch({moduleURL,options:{inputFile,slow:true,count:100},outputDirectory:out,workers:4,signal:controller.signal,onProgress:({completed})=>{if(completed===1)controller.abort();}}));
  const pre=new AbortController();pre.abort();
  await reject(()=>api.runProcessingBatch({moduleURL,options:{inputFile},outputDirectory:out,signal:pre.signal}));
  const retry=await api.runProcessingBatch({moduleURL,options:{inputFile,count:1},outputDirectory:out,workers:2});
  if(retry.results.length!==1)throw Error('Retry failed');
  // Verify the real delivery wrapper uses the committed child directory, not
  // its parent. Stop at the prepared artifact to keep crypto/native out of this test.
  const fixture=(await(await fetch('/fixtures/preprocessing.json')).json()).fixtures[0];
  const images=await opfs.getDirectoryHandle('workflow-images',{create:true}),image=await images.getFileHandle(fixture.name,{create:true}),writer=await image.createWritable();
  await writer.write(Uint8Array.from(atob(fixture.image),c=>c.charCodeAt(0)));await writer.close();
  const {runParameterBatchWorkflow}=await import('/delivery/batch-workflow.mjs');let prepared=false,timed=false;
  try{await runParameterBatchWorkflow({rawDirectory:images,
    preprocessingURL:new URL('/dist/tasks/cifar10/preprocess.js',location.href).href,
    postprocessingURL:new URL('/dist/tasks/cifar10/postprocess.js',location.href).href,
    runtimeURL:new URL('/dist/index.js',location.href).href,
    onArtifact:async(name,value)=>{
      if(name==='preprocess-timings'){if(value.timings.workers!==4)throw Error('Workflow ignored worker count');timed=true;}
      if(name==='prepared'){
        const inputs=JSON.parse(await(await value.manifest.getFile()).text()),path=inputs.samples[0].inputs[0].file;
        const [sub,file]=path.split('/');await(await value.directory.getDirectoryHandle(sub)).getFileHandle(file);
        prepared=true;throw Error('prepared-verified');
      }
    }});throw Error('Expected controlled workflow stop');
  }catch(error){if(error.message!=='prepared-verified')throw error;}
  if(!prepared||!timed)throw Error('Workflow did not use processing lifecycle');
  return {status:'passed',reports,workflowPrepared:true};
 });
 assert.equal(result.status,'passed');
 const cdp=await h.page.context().browser().newBrowserCDPSession(),{targetInfos}=await cdp.send('Target.getTargets');
 assert.equal(targetInfos.filter(t=>t.type==='worker').length,0,'Processing Workers leaked after completion/cancellation');await cdp.detach();
 console.log(JSON.stringify(result,null,2));
}finally{await h.close();}
