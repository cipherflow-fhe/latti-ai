import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import path from 'node:path';
import {browserHarness} from './browser-harness.mjs';

const root=path.resolve(process.env.LATTI_PREFIX_BACKENDS_ROOT||'/tmp/latti-prefix-backends');await mkdir(root,{recursive:true});
execFileSync(process.env.PYTHON||'python3',[new URL('./prefix-export.py',import.meta.url).pathname,root+'/fixtures']);
const h=await browserHarness(root,{'/fixtures/':root+'/fixtures/private-source'});
try{
 const result=await h.page.evaluate(async()=>{
  const {openBrowserModelTools}=await import('/dist/index.js');const root=await navigator.storage.getDirectory();
  const put=async(dir,name,data)=>{const f=await dir.getFileHandle(name,{create:true}),w=await f.createWritable();await w.write(data);await w.close();return f;};
  const source=await root.getDirectoryHandle('source',{create:true});
  for(const name of ['model.onnx','weights.data','input.csv','inputs.json'])await put(source,name,await(await fetch('/fixtures/'+name)).arrayBuffer());
  const tools=await openBrowserModelTools();
  try{
   const split=await tools.prepareSplit({source:{directory:source,modelPath:'model.onnx',inputsManifest:await source.getFileHandle('inputs.json')},ratio:'0.5'}),prefix=await tools.exportPrefix({split});
   const inputs={samples:Array.from({length:3},(_,i)=>({case_id:'sample-'+i,inputs:[{name:'input',csv:'input.csv',shape:[1,512],axes:['N','F']}]}))};const results=[];
   for(const executionProvider of ['wasm','auto','webgpu']){
    const run=await tools.runPrefix({prefix,outputFormat:'csv',inputDirectory:source,inputsManifest:new File([JSON.stringify(inputs)],'inputs.json'),executionProvider});
    const metadata=JSON.parse(await(await run.manifest.getFile()).text()),dir=await run.directory.getDirectoryHandle('run'),batch=JSON.parse(await(await(await dir.getFileHandle('run_manifest.json')).getFile()).text());
    if(metadata.prefixExecution.sessionCreations!==1||metadata.prefixExecution.runs!==3||metadata.runtimeMetrics.workspacePeakFiles>32)throw Error('Unbounded/repeated prefix session');
    for(const record of batch.samples){const sample=await(await dir.getDirectoryHandle('cases')).getDirectoryHandle(record.case_id),spec=JSON.parse(await(await(await sample.getFileHandle('sample_manifest.json')).getFile()).text());
     const values=(await(await(await sample.getFileHandle(spec.inputs[0].csv)).getFile()).text()).trim().split(',').map(Number);
     if(values.some((v,i)=>Math.abs(v-(i+1))>1e-5))throw Error('Backend numerical mismatch');
    }
    results.push({executionProvider,...metadata.prefixExecution,workspacePeakFiles:metadata.runtimeMetrics.workspacePeakFiles});
   }
   const cleanup=[];
   for(const fault of ['invalid-second-sample','cancel-after-persist']){
    const outputDirectory=await root.getDirectoryHandle(fault,{create:true});let cancellation,error,persisted=0;
    const failureTools=await openBrowserModelTools({onProgress:p=>{
     if(p.phase==='prefix-sample-persisted'){persisted++;if(fault==='cancel-after-persist')cancellation=failureTools.cancel(p.requestId);}
    }});
    const manifest=structuredClone(inputs);
    if(fault==='invalid-second-sample'){
     await put(source,'bad.csv','not-a-number');manifest.samples[1].inputs[0].csv='bad.csv';
    }
    try{await failureTools.runPrefix({prefix,inputDirectory:source,inputsManifest:new File([JSON.stringify(manifest)],'inputs.json'),executionProvider:'wasm',outputDirectory});}
    catch(value){error=value;}finally{await failureTools.close();}
    if(!error||!persisted)throw Error('Fault did not occur after sample persistence: '+fault);
    if(fault==='cancel-after-persist'&&(error.code!=='CANCELLED'||!(await cancellation)?.accepted))throw Error('Cancellation failed');
    if((await Array.fromAsync(outputDirectory.keys())).length)throw Error('Partial prefix output retained');
    const workspaces=await root.getDirectoryHandle('latti-python-workspaces');
    if((await Array.fromAsync(workspaces.keys())).length)throw Error('Prefix workspace retained');
    cleanup.push({fault,persisted,status:'passed'});
   }
   return {status:'passed',results,cleanup};
  }finally{await tools.close();}
 });
 if(process.env.LATTI_REQUIRE_WEBGPU==='1'&&result.results.at(-1).backend!=='webgpu')throw Error('WebGPU required but fell back: '+JSON.stringify(result));
 await writeFile(root+'/report.json',JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));
}finally{await h.close();await writeFile(root+'/memory.json',JSON.stringify({rss:h.rss,phases:h.phaseMetrics},null,2)+'\n');}
