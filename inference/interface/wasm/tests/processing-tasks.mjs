import {mkdir,readFile,readdir,writeFile,rm} from 'node:fs/promises';
import {browserHarness} from './browser-harness.mjs';
const raw=process.env.LATTI_RAW_DIRECTORY||'/LattiAI-Task-Resources/retina_degree8_02/task/client/demo_10/dataset';
const accepted=process.env.LATTI_ACCEPTED_DIRECTORY||'/tmp/latti-retina-crypto-default4-20261201';
const cifar=process.env.LATTI_CIFAR_RESULT||'/tmp/latti-ratio09-20261126/cifar10/cifar10/parameter/results/output-0.csv';
const artifacts=process.env.LATTI_PROCESSING_ARTIFACTS||'/tmp/latti-general-processing-20261201';
const files=['risk_factor_5.xlsx','label.csv'];for(const name of ['images','disk','lesion'])for(const file of await readdir(raw+'/'+name))files.push(name+'/'+file);
const reference=JSON.parse(await readFile(accepted+'/prepared/inputs.json','utf8')),resultFiles=await readdir(accepted+'/results');
const fixture=JSON.parse(await readFile(new URL('./fixtures/preprocessing.json',import.meta.url),'utf8'));
const cifarLogits=(await readFile(cifar,'utf8')).trim().split(',').map(Number);
if(cifarLogits.length!==10||cifarLogits[3]!==Math.max(...cifarLogits))throw Error('CIFAR reference changed');
await mkdir(artifacts,{recursive:true});const summaries=[];
for(const workers of [1,2,4]){
 const location=artifacts+'/workers-'+workers,h=await browserHarness(location,{'/raw/':raw,'/accepted/':accepted});
 await h.page.exposeFunction('phase',name=>h.beginPhase(name));
 try{
  const result=await h.page.evaluate(async({files,reference,resultFiles,fixture,cifarLogits,workers})=>{
   const {runProcessingBatch}=await import('/dist/index.js');
   const opfs=await navigator.storage.getDirectory(),at=async(dir,path)=>{const p=path.split('/');for(const n of p.slice(0,-1))dir=await dir.getDirectoryHandle(n,{create:true});return dir.getFileHandle(p.at(-1),{create:true});};
   const write=async(dir,path,bytes)=>{const f=await at(dir,path),w=await f.createWritable();await w.write(bytes);await w.close();return f;};
   const copy=async(dir,path,url)=>{const r=await fetch(url);if(!r.ok)throw Error(url);const f=await at(dir,path);await r.body.pipeTo(await f.createWritable());};
   const read=async f=>JSON.parse(await(await f.getFile()).text());
   const raw=await opfs.getDirectoryHandle('raw',{create:true});for(const f of files)await copy(raw,f,'/raw/'+f);
   const logits=await opfs.getDirectoryHandle('retina-results',{create:true});for(const f of resultFiles)await copy(logits,f,'/accepted/results/'+f);
   const images=await opfs.getDirectoryHandle('cifar-images',{create:true});
   const decode=b=>Uint8Array.from(atob(b),c=>c.charCodeAt(0));
   for(const f of fixture.fixtures)await write(images,f.name,decode(f.image));
   // Independent Pillow fixtures cover PNG; for JPEG, also check numerical
   // parity with the unchanged legacy browser path (decoder-specific output).
   const legacyDirectory=await opfs.getDirectoryHandle('legacy-cifar',{create:true});
   const {preprocessDirectory}=await import('/dist/tasks/cifar10/preprocess.js');
   await preprocessDirectory({inputDirectory:images,outputDirectory:legacyDirectory});
   const legacyValues={};for(const f of fixture.fixtures)legacyValues[f.name]=(await(await(await legacyDirectory.getFileHandle(f.name.replace(/\.(png|jpg)$/i,'.csv'))).getFile()).text()).trim().split(',').map(Number);
   const cifarResults=await opfs.getDirectoryHandle('cifar-results',{create:true}),records=[],labels=[];
   // Ten logical postprocess cases from an accepted real CIFAR10 native output.
   for(let i=0;i<10;i++){
    const case_id='case-'+i,bytes=new Uint8Array(80),view=new DataView(bytes.buffer);
    cifarLogits.forEach((v,i)=>view.setFloat64(i*8,v,true));await write(cifarResults,case_id+'.bin',bytes);
    records.push({case_id,path:case_id+'.bin',role:'plaintext',format:'raw',dtype:'float64',shape:[1,10],order:'C',byte_order:'little',bytes:'80'});
    labels.push({case_id,label:i<9?3:1});
   }
   await write(cifarResults,'manifest.json',JSON.stringify({state:'committed',count:'10',entries:'entries.jsonl',format:'raw'}));
   await write(cifarResults,'entries.jsonl',records.map(v=>JSON.stringify(v)+'\n').join(''));
   const tasks=[
    {name:'retina-preprocess',module:'retina/raw-preprocess',options:{inputDirectory:raw}},
    {name:'retina-postprocess',module:'retina/raw-postprocess',options:{inputDirectory:logits,labelFile:await raw.getFileHandle('label.csv')}},
    {name:'cifar10-preprocess',module:'cifar10/preprocess',options:{inputDirectory:images}},
    {name:'cifar10-postprocess',module:'cifar10/postprocess',options:{inputDirectory:cifarResults,labelFile:new File([labels.map(v=>JSON.stringify(v)+'\n').join('')],'labels.jsonl')}},
   ];
   const output=await opfs.getDirectoryHandle('output',{create:true}),rounds=[];
   for(let round=0;round<=3;round++)for(const task of tasks){
    await phase(task.name+'-'+round);const start=performance.now();
    const result=await runProcessingBatch({moduleURL:new URL('/dist/tasks/'+task.module+'.js',location.href).href,options:task.options,outputDirectory:output,workers});
    const wallMs=performance.now()-start;
    await phase('verify-'+task.name+'-'+round);
    if(result.timings.peakOutstanding>workers)throw Error('Unbounded task queue');
    if(task.name==='retina-preprocess'){
     const actual=await read(result.inputsManifest);if(actual.samples.length!==10)throw Error('Retina case coverage');
     for(const sample of actual.samples){const expected=reference.samples.find(s=>s.case_id===sample.case_id);
      if(!expected||sample.inputs.length!==3)throw Error('Retina input coverage');
      for(const input of sample.inputs){const ref=expected.inputs.find(i=>i.name===input.name);
       if(input.sha256!==ref.sha256||input.bytes!==ref.bytes)throw Error('Retina original-image tensor differs: '+sample.case_id+'/'+input.name);}
     }
    }else if(task.name==='retina-postprocess'){
     if(result.total!==10||result.correct!==9||result.accuracy!==0.9||result.specificity!==0.8||result.sensitivity!==1||result.auc!==1)throw Error('Retina metrics differ');
     if((await(await result.predictionsFile.getFile()).text()).trim().split('\n').length!==11)throw Error('Retina prediction coverage');
    }else if(task.name==='cifar10-preprocess'){
     const inputs=await read(result.inputsManifest);if(inputs.samples.length!==6)throw Error('CIFAR sample coverage');
     for(const sample of inputs.samples){const f=fixture.fixtures.find(f=>f.name.replace(/\.(png|jpg)$/i,'')===sample.case_id),ref=new DataView(decode(f.values).buffer);
      const file=await(await at(result.directory,sample.inputs[0].file)).getFile(),actual=new DataView(await file.arrayBuffer());let error=0;
      for(let i=0;i<3072;i++){
       const value=actual.getFloat32(i*4,true);if(value!==legacyValues[f.name][i])throw Error('CIFAR Worker / legacy browser mismatch');
       error=Math.max(error,Math.abs(value-ref.getFloat32(i*4,true)));
      }
      // JPEG decoders differ slightly; PNG reference follows Pillow exact path.
      if(f.name.endsWith('.png')&&error>1/(255*0.224)+1e-6)throw Error('CIFAR Pillow reference differs');
     }
    }else if(result.total!==10||result.correct!==9||result.accuracy!==0.9)throw Error('CIFAR classification differs');
    if(round)rounds.push({task:task.name,round,workers,wallMs,timings:result.timings});
    await phase('verify-cleanup');await output.removeEntry(result.directory.name,{recursive:true});
   }
   return {status:'passed',workers,rounds};
  },{files,reference,resultFiles,fixture,cifarLogits,workers});
  await writeFile(location+'/timings.json',JSON.stringify(result,null,2)+'\n');summaries.push(result);console.log('Workers '+workers+': all task output checks passed');
 }finally{
  await h.close();await writeFile(location+'/memory.json',JSON.stringify({rss:h.rss,phases:h.phaseMetrics},null,2)+'\n');
  // All processing outputs were verified before cleanup; fixture/key originals remain untouched.
  await rm(location+'/browser-profile',{recursive:true,force:true});
 }
}
await writeFile(artifacts+'/timings.json',JSON.stringify({status:'passed',summaries},null,2)+'\n');
