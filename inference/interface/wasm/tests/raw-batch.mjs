import {createWriteStream} from 'node:fs';
import {mkdir,readFile,writeFile,rename,stat,readdir} from 'node:fs/promises';
import {spawn,execFileSync} from 'node:child_process';
import path from 'node:path';
import {browserHarness} from './browser-harness.mjs';

const root=path.resolve(process.env.LATTI_BATCH_ROOT||'/tmp/latti-retina-raw-batch-20261127');
const repo=path.resolve(import.meta.dirname,'../../../..');
const raw=process.env.LATTI_BATCH_RAW||'/LattiAI-Task-Resources/retina_degree8_02/task/client/demo_10/dataset';
const model=path.join(repo,'runs/retina/model/epoch041.onnx');
const python=process.env.PYTHON||'python3';
await mkdir(root,{recursive:true});
const benchmark=process.env.LATTI_PARAMETER_BENCHMARK==='1';
const summary={status:'running',ratio:'0.9',inputMode:'client_ciphertext',parameterMode:'encrypted_offline',backend:'native GPU',loadingMode:'runtime_lazy',raw,model,stages:[],startedAt:new Date().toISOString()};
const save=async(name,value)=>writeFile(path.join(root,name),JSON.stringify(value,null,2)+'\n');
const run=async(command,args,log)=>{
  const stream=createWriteStream(path.join(root,log));
  const child=spawn(command,args,{cwd:root,env:{...process.env,OMP_NUM_THREADS:'8',OPENBLAS_NUM_THREADS:'8'}});
  child.stdout.pipe(stream,{end:false});child.stderr.pipe(stream,{end:false});
  try{await new Promise((resolve,reject)=>{child.once('error',reject);child.once('close',code=>code===0?resolve():reject(new Error(`${command} failed (${code}); see ${log}`)));});}
  finally{await new Promise(resolve=>stream.end(resolve));}
};
const native=async(operation,args=[])=>run(python,[path.join(import.meta.dirname,'raw-batch-native.py'),operation,'--root',root,...args],operation+'.log');
const store=async(data,destination)=>{
  const directory=path.join(root,destination);await mkdir(directory,{recursive:true});
  for(const [name,transfer]of data.transfers){const file=path.resolve(directory,name);if(!file.startsWith(directory+path.sep))throw new Error('Unsafe transfer');await mkdir(path.dirname(file),{recursive:true});await rename(path.join(root,transfer),file);}
};
const dataFiles=[];
for(const name of ['images','disk','lesion'])for(const file of await readdir(path.join(raw,name)))dataFiles.push(name+'/'+file);
dataFiles.push('risk_factor_5.xlsx','label.csv');
const harness=await browserHarness(root,{'/raw/':raw,'/model/':path.dirname(model),'/config/':path.join(repo,'training/config'),'/workflow/':path.join(repo,'inference/interface/wasm/delivery')});
const browserLog=createWriteStream(path.join(root,'browser.jsonl'));
harness.page.on('console',message=>browserLog.write(JSON.stringify({at:Date.now(),stage:summary.stages.at(-1)?.name,text:message.text()})+'\n'));
let gpuSampler,gpuPeak=0;
try {
  await harness.page.exposeFunction('batchStage',async name=>{
    const previous=summary.stages.at(-1);if(previous)previous.durationMs=Date.now()-previous.startedMs;
    summary.stages.push({name,startedMs:Date.now()});console.log('[batch]',name);
    await harness.beginPhase(name);await save('summary.json',summary);
  });
  await harness.page.exposeFunction('batchMetric',async(name,value)=>save(name+'.json',value));
  await harness.page.exposeFunction('batchArtifact',async(name,data)=>{
    if(name==='keys'){await store(data,'keys');summary.keys=data.keys;await save('keys.json',data.keys);}
    else if(name==='runner'){
      await store(data,'bundle');
    }else if(name==='input-batch'){
      await rename(path.join(root,data.transfer),path.join(root,'input.zip'));await save('input-batch.json',data.metadata);
    }else await store(data,name==='prefix-run'?'prefix-run':name);
  });
  await harness.page.exposeFunction('batchNative',async metadata=>{
    await save('crossings.json',metadata.crossings);
    await native('inputs',['--raw',raw]);
    await native('prepare-runner');
    gpuPeak=0;
    gpuSampler=setInterval(()=>{try{const usage=execFileSync('nvidia-smi',['--query-compute-apps=used_gpu_memory','--format=csv,noheader,nounits'],{encoding:'utf8',timeout:2000});gpuPeak=Math.max(gpuPeak,...usage.trim().split('\n').map(Number).filter(Number.isFinite));}catch{}},250);
    try{await run('/usr/bin/time',['-v','-o',path.join(root,'native-memory.txt'),path.join(repo,'build/tools/evaluate_browser_task'),
      '--mode','server_provisioned_runner','--task-dir',path.join(root,'bundle'),'--batch-manifest',path.join(root,'native-inputs/batch.json'),
      '--output-dir',path.join(root,'ciphertexts'),'--evaluation-directory',path.join(root,'keys',summary.keys.profileId,'public'),'--gpu'],'native.log');}
    finally{clearInterval(gpuSampler);gpuSampler=undefined;}
    await save('native-gpu.json',{peakMiB:gpuPeak,samplingIntervalMs:250});
    await native('zip-results');return 'output.zip';
  });
  const report=await harness.page.evaluate(async({files,benchmark})=>{
    let benchmarkTask;
    const api=await import('/dist/index.js');
    const {runParameterBatchWorkflow,fileAt,readJSON}=await import('/workflow/batch-workflow.mjs');
    const opfs=await navigator.storage.getDirectory();
    const raw=await opfs.getDirectoryHandle('raw',{create:true}),model=await opfs.getDirectoryHandle('model',{create:true}),keyDirectory=await opfs.getDirectoryHandle('model-keys',{create:true});
    const download=async(directory,name,url)=>{const response=await fetch(url);if(!response.ok)throw new Error('Missing fixture: '+url);const file=await fileAt(directory,name,true);await response.body.pipeTo(await file.createWritable());return file;};
    for(const name of files)await download(raw,name,'/raw/'+name);
    await download(model,'epoch041.onnx','/model/epoch041.onnx');
    const transfer=async handle=>{
      const name=crypto.randomUUID()+'.bin',file=await handle.getFile(),chunk=64*1024*1024;
      for(let at=0;at<file.size;at+=chunk){const response=await fetch('/artifact/'+name,{method:'POST',headers:{'X-Latti-Append':at?'1':'0'},body:file.slice(at,at+chunk)});if(!response.ok)throw new Error('Transfer failed');}
      if(!file.size)await fetch('/artifact/'+name,{method:'POST',body:file});return name;
    };
    const exportTree=async directory=>{
      const transfers=[];
      const walk=async(dir,base='')=>{for await(const entry of dir.values()){if(entry.kind==='directory')await walk(entry,base+entry.name+'/');else transfers.push([base+entry.name,await transfer(entry)]);}};
      await walk(directory);return {transfers};
    };
    const processing=await opfs.getDirectoryHandle('static-processing',{create:true});
    const upload=await api.uploadProcessingScripts({directory:processing,
      preprocessFile:new File([await(await fetch('/dist/tasks/retina/raw-preprocess.js')).arrayBuffer()],'preprocess.js'),
      postprocessFile:new File([await(await fetch('/dist/tasks/retina/raw-postprocess.js')).arrayBuffer()],'postprocess.js')});
    for(const name of ['preprocess.js','postprocess.js']){
      const response=await fetch('/artifact/uploaded-'+name,{method:'POST',body:await(await processing.getFileHandle(name)).getFile()});if(!response.ok)throw new Error('Static module publication failed');
    }
    const config=new File([await(await fetch('/config/storage_aware_config.json')).arrayBuffer()],'compile-config.json');
    const result=await runParameterBatchWorkflow({modelDirectory:model,modelPath:'epoch041.onnx',rawDirectory:raw,labelFile:await raw.getFileHandle('label.csv'),
      preprocessingURL:new URL('/artifact/uploaded-preprocess.js',location.href).href,postprocessingURL:new URL('/artifact/uploaded-postprocess.js',location.href).href,
      runtimeURL:new URL('/dist/index.js',location.href).href,compileConfig:config,keyDirectory,generateKeys:true,
      onStage:batchStage,onProgress:()=>{},
      onArtifact:async(name,artifact)=>{
        if(['input-timings','decrypt-timings','preprocess-timings','postprocess-timings'].includes(name)){await batchMetric(name,artifact.timings);return;}
        if(name==='task')benchmarkTask=artifact;
        if(name==='keys'){
          await batchMetric('setup-timings',artifact.keys.timings);
          const probe=await api.openBrowserClient({keyDirectory});
          try {
            await batchStage('restore-key-only-check');
            const deferred=await probe.restore();
            await batchStage('restore-evaluation-check');
            const verified=await probe.restore({evaluationContext:'verify'});
            if(deferred.keyIdentity!==artifact.keys.keyIdentity||verified.keyIdentity!==deferred.keyIdentity)throw new Error('Restore changed key identity');
            await batchMetric('restore-timings',{deferred,verified});
            if(benchmark){
              const taskMeta=await readJSON(benchmarkTask.manifest);
              const {directoryAt}=await import('/workflow/batch-workflow.mjs');
              const parameterDirectory=await directoryAt(benchmarkTask.directory,taskMeta.entry+'/provisioner');
              const variants=[['baseline',{chunkBytes:65536,ioMode:'async',parameterWorkers:1}],['opfs-1m',{chunkBytes:1048576,ioMode:'auto',parameterWorkers:1}]];
              for(const [name,options]of variants){
                await batchStage('parameter-benchmark-'+name);
                const result=await probe.provisionRunner({task:benchmarkTask,parameterDirectory,...options});
                const manifest=await readJSON(result.manifest),parameterManifest=await readJSON(await result.directory.getDirectoryHandle('encrypted_model_parameters').then(dir=>dir.getFileHandle('manifest.json')));
                await batchMetric('parameter-benchmark-'+name,{timings:result.timings,files:manifest.files,parameters:parameterManifest});
                for await(const entry of result.directory.values())await result.directory.removeEntry(entry.name,{recursive:entry.kind==='directory'});
              }
            }

          }finally{await probe.close();}
          const profile=await keyDirectory.getDirectoryHandle(artifact.keys.profileId);
          await batchArtifact(name,{transfers:(await exportTree(profile)).transfers.map(([n,t])=>[artifact.keys.profileId+'/'+n,t])
            .concat([['public_context.bin',await transfer(artifact.publicContext.file)]]),keys:{profileId:artifact.keys.profileId,keyIdentity:artifact.keys.keyIdentity}});
        }else if(name==='runner'){
          await batchMetric('provision-timings',artifact.timings);
          // Evaluation material was deployed once by the keys hook; this task exports only a reference.
          await batchArtifact(name,await exportTree(artifact.directory));
          // Native transport now owns the committed runner bundle.
          for await(const entry of artifact.directory.values())await artifact.directory.removeEntry(entry.name,{recursive:entry.kind==='directory'});
        }else if(name==='input-batch')await batchArtifact(name,{transfer:await transfer(artifact.archive.file),metadata:await readJSON(artifact.manifest)});
        else await batchArtifact(name,await exportTree(artifact.directory));
      },
      runNative:async({crossings,keys})=>{
        await batchNative({crossings,keyIdentity:keys.keyIdentity});
        return download(opfs,'native-output.zip','/artifact/output.zip');
      }});
    globalThis.batchWorkflowResult=result;
    const {predictionsFile,...statistics}=result.statistics;
    await fetch('/artifact/predictions.csv',{method:'POST',body:await predictionsFile.getFile()});
    return {count:result.count,stages:result.stages,statistics,keys:{profileId:result.keys.profileId,keyIdentity:result.keys.keyIdentity},crossings:result.crossings,
      processing:await readJSON(upload.manifest)};
  },{files:dataFiles,benchmark});
  await save('workflow.json',report);
  await native('compare',['--model',model,'--raw',raw,'--workflow',path.join(root,'workflow.json')]);
  summary.status='passed';summary.workflow=report;summary.comparison=JSON.parse(await readFile(path.join(root,'comparison.json'),'utf8'));
}catch(error){summary.status='failed';summary.error=error.message;process.exitCode=1;console.error(error);}
finally{
  clearInterval(gpuSampler);const last=summary.stages.at(-1);if(last)last.durationMs=Date.now()-last.startedMs;
  await harness.close();browserLog.end();summary.finishedAt=new Date().toISOString();
  await save('memory.json',{rss:harness.rss,phases:harness.phaseMetrics});await save('summary.json',summary);console.log(JSON.stringify({status:summary.status,error:summary.error,root,maxAbsError:summary.comparison?.max_abs_error}));
}
