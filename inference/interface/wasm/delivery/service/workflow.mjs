import {runParameterBatchWorkflow,fileAt,readJSON,directoryAt} from '/web/batch-workflow.mjs';
import {copyFile} from '/runtime/io.js';

export async function runServiceAcceptance({deliveryDirectory,serviceDirectory,apiURL='http://127.0.0.1:58996',
 onStage=async()=>{},onProgress=()=>{},onMetric=async()=>{}}){
 const opfs=await navigator.storage.getDirectory(),privateRoot=await opfs.getDirectoryHandle('private-'+crypto.randomUUID(),{create:true});
 const taskId='retina-'+crypto.randomUUID();
 const tasks=await serviceDirectory.getDirectoryHandle('tasks',{create:true}),taskDir=await tasks.getDirectoryHandle(taskId,{create:true});
 const stages=[],details={},artifacts={};let keys,publicDirectory,prepared;
 const stage=async(name,action)=>{await onStage(name);const start=performance.now(),value=await action();stages.push({name,durationMs:performance.now()-start});return value;};
 const tree=async(source,destination)=>{
  for await(const entry of source.values()){
   if(entry.kind==='directory')await tree(entry,await destination.getDirectoryHandle(entry.name,{create:true}));
   else await copyFile(entry,await destination.getFileHandle(entry.name,{create:true}));
  }
 };
 const json=async path=>{const response=await fetch(apiURL+path);if(!response.ok)throw Error(await response.text());return response.json();};
 const modelDirectory=await directoryAt(deliveryDirectory,'examples/retina/model-owner');
 const result=await runParameterBatchWorkflow({modelDirectory,modelPath:'model.onnx',
  rawDirectory:await directoryAt(deliveryDirectory,'examples/retina/data-provider/dataset'),
  labelFile:await fileAt(deliveryDirectory,'examples/retina/data-provider/dataset/label.csv'),
  compileConfig:await fileAt(modelDirectory,'compile-config.json'),
  preprocessingURL:new URL('/examples/retina/model-owner/preprocess.js',location.href).href,
  postprocessingURL:new URL('/examples/retina/model-owner/postprocess.js',location.href).href,
  runtimeURL:new URL('/runtime/index.js',location.href).href,keyDirectory:privateRoot,generateKeys:true,
  onProgress,onStage,
  onArtifact:async(name,artifact)=>{
   if(name.endsWith('-timings')){details[name]=artifact.timings;await onMetric(name,artifact.timings);return;}
   if(name==='prepared'){prepared=artifact;artifacts.prepared=artifact;}
   if(name==='task'||name==='split'||name==='prefix'||name==='prefix-run'||name==='results')artifacts[name]=artifact;
   if(name==='keys'){
    keys=artifact.keys;details.setup=keys.timings;await onMetric('setup',details.setup);
    const {openBrowserClient}=await import('/runtime/index.js');
    const client=await openBrowserClient({keyDirectory:privateRoot});
    try{const restored=await stage('restore-check',()=>client.restore());if(restored.keyIdentity!==keys.keyIdentity)throw Error('Restore key mismatch');details.restore=restored.timings;await onMetric('restore',details.restore);}finally{await client.close();}
    await stage('deploy-evaluation-context',async()=>{
     const root=await serviceDirectory.getDirectoryHandle('keys',{create:true}),profile=await root.getDirectoryHandle(keys.profileId,{create:true});
     publicDirectory=await profile.getDirectoryHandle(keys.keyIdentity,{create:true});
     await copyFile(keys.evalContext.file,await publicDirectory.getFileHandle('eval_context.bin',{create:true}));
     await copyFile(keys.evaluationContext.manifest,await publicDirectory.getFileHandle('manifest.json',{create:true}));
    });
   }
   if(name==='runner'){
    const cfg=await readJSON(await artifact.directory.getFileHandle('task_config.json'));
    if(cfg.input_mode!=='client_ciphertext'||cfg.parameter_loading_mode!=='runtime_lazy')throw Error('Runner mode differs');
    details.provision=artifact.timings;await onMetric('provision',details.provision);
    await stage('deploy-runner',()=>taskDir.getDirectoryHandle('runner',{create:true}).then(directory=>tree(artifact.directory,directory)));
   }
  },
  runNative:async({inputBatch})=>{
   await stage('deploy-input-batch',()=>taskDir.getFileHandle('input.zip',{create:true}).then(file=>copyFile(inputBatch.archive.file,file)));
   await stage('submit-task',async()=>{
    const response=await fetch(apiURL+'/api/v1/tasks',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({user_id:'delivery',model_id:'retina-split09',task_id:taskId,deployment_mode:'server_provisioned_runner',cancel_on_disconnect:false})});
    if(!response.ok)throw Error(await response.text());const task=await response.json();if(task.total_cases!==10)throw Error('Expected ten native cases');
   });
   await stage('service-fhe',async()=>{
    for(;;){const task=await json('/api/v1/tasks/'+taskId);onProgress({phase:'service-fhe',task});if(task.status==='completed'){if(task.completed_cases!==10||task.failed_cases)throw Error('Native result count differs');
      // Task completion precedes atomic result-ZIP publication in the service.
      const results=await json('/api/v1/tasks/'+taskId+'/results');if(results.download_url){details.serviceTask=task;return;}}
     if(['failed','cancelled'].includes(task.status))throw Error(JSON.stringify(task));await new Promise(resolve=>setTimeout(resolve,500));}
   });
   return stage('download-results',async()=>{
    const response=await fetch(apiURL+'/api/v1/tasks/'+taskId+'/results/download');if(!response.ok)throw Error(await response.text());
    const file=await privateRoot.getFileHandle('results.zip',{create:true});await response.body.pipeTo(await file.createWritable());return file;
   });
  }});
 const {openBrowserModelTools}=await import('/runtime/index.js'),tools=await openBrowserModelTools();let reference;
 try{reference=await stage('full-model-reference',async()=>tools.runModel({source:{directory:modelDirectory,modelPath:'model.onnx'},inputDirectory:prepared.directory,inputsManifest:prepared.manifest}));}finally{await tools.close();}
 const refManifest=await readJSON(reference.manifest),batch=await readJSON(await fileAt(reference.directory,refManifest.entry));
 const samples=[];let maxAbsError=0;
 await stage('compare-all-outputs',async()=>{
  const resultsManifest=await readJSON(result.results.manifest);const entries=(await(await(await result.results.directory.getFileHandle(resultsManifest.entries)).getFile()).text()).trim().split('\n').map(JSON.parse);
  if(entries.length!==10||batch.samples.length!==10)throw Error('Output coverage differs');
  for(const sample of batch.samples){
   if(sample.outputs.length!==1)throw Error('Expected one output tensor');const spec=sample.outputs[0],entry=entries.find(e=>e.case_id===sample.case_id);if(!entry)throw Error('Missing decrypted case');
   const expected=new DataView(await(await fileAt(reference.directory,spec.file)).getFile().then(f=>f.arrayBuffer()));
   const actual=new DataView(await(await result.results.directory.getFileHandle(entry.path)).getFile().then(f=>f.arrayBuffer()));
   const width=spec.dtype==='float32'?4:spec.dtype==='float64'?8:0;if(!width||expected.byteLength/width!==actual.byteLength/8)throw Error('Output shape differs');
   let error=0;const values=[],references=[];for(let i=0;i<actual.byteLength/8;i++){const x=actual.getFloat64(i*8,true),y=width===4?expected.getFloat32(i*width,true):expected.getFloat64(i*width,true);if(!Number.isFinite(x)||!Number.isFinite(y))throw Error('Nonfinite result');error=Math.max(error,Math.abs(x-y));values.push(x);references.push(y);}
   maxAbsError=Math.max(error,maxAbsError);samples.push({case_id:sample.case_id,maxAbsError:error,values,references});
  }
  if(!(maxAbsError<0.1))throw Error('Maximum absolute error must be < 0.1');
 });
 const {predictionsFile,directory,timings,...statistics}=result.statistics;
 const report={status:'passed',taskId,count:10,ratio:'0.9',inputMode:'client_ciphertext',parameterMode:'encrypted_offline',loadingMode:'runtime_lazy',keyGenerationCount:1,
  profileId:keys.profileId,keyIdentity:keys.keyIdentity,evaluationDeployments:1,maxAbsError,samples,statistics,stages:[...result.stages,...stages],details};
 return {report,result,reference,privateRoot,artifacts};
}
