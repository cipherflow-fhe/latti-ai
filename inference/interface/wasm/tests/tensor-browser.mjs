import {mkdir,writeFile} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import path from 'node:path';
import {browserHarness} from './browser-harness.mjs';
const root=path.resolve(process.env.LATTI_TENSOR_EVIDENCE||'/tmp/latti-tensor-browser');await mkdir(root,{recursive:true});
execFileSync(process.env.PYTHON||'python3',[new URL('./prefix-export.py',import.meta.url).pathname,root+'/fixtures']);
const params=JSON.parse(execFileSync(process.env.PYTHON||'python3',['-c',`import json,sys
v=json.load(open(sys.argv[1]))['CKKS']['12'];v.update(poly_modulus_degree=4096,ring_type=1,n_slots=4096)
print(json.dumps({'p':v}))`,new URL('../../../lattisense/frontend/parameter.json',import.meta.url).pathname],{encoding:'utf8'}));
const h=await browserHarness(root,{'/fixtures/':root+'/fixtures/private-source'});
try{
 const result=await h.page.evaluate(async parameters=>{
  const {openBrowserModelTools,openBrowserClient,exportTensorCSV}=await import('/dist/index.js');
  const root=await navigator.storage.getDirectory(),source=await root.getDirectoryHandle('source',{create:true});
  const put=async(d,n,b)=>{const f=await d.getFileHandle(n,{create:true}),w=await f.createWritable();await w.write(b);await w.close();return f;};
  const read=async f=>JSON.parse(await(await f.getFile()).text());
  for(const n of ['model.onnx','weights.data','input.csv','inputs.json'])await put(source,n,await(await fetch('/fixtures/'+n)).arrayBuffer());
  const tools=await openBrowserModelTools();let owner,provider;
  try{
   const split=await tools.prepareSplit({source:{directory:source,modelPath:'model.onnx',inputsManifest:await source.getFileHandle('inputs.json')},ratio:'0.5'}),prefix=await tools.exportPrefix({split});
   const values=new Float32Array(Array.from({length:512},(_,i)=>i+0.25));await put(source,'input.bin',values);
   const entry={name:'input',file:'input.bin',format:'raw',dtype:'float32',shape:[1,512],axes:['N','F'],order:'C',byte_order:'little',bytes:2048};
   const run=await tools.runPrefix({prefix,inputDirectory:source,inputsManifest:new File([JSON.stringify({samples:['a','b','c','d'].map(case_id=>({case_id,inputs:[entry]}))})],'inputs.json')});
   const rm=await read(run.manifest);if(Object.keys(rm.files).some(n=>n.endsWith('.csv')))throw Error('Prefix retained CSV intermediates');
   const task=await root.getDirectoryHandle('task',{create:true}),keys=await root.getDirectoryHandle('keys',{create:true});
   const feature={dim:0,channel:512,pack_num:512,skip:8,level:1,ckks_parameter_id:'p'};
   const config={use_btp:false,evaluation_keys:[],pack_style:'ordinary',task_input_id:['crossing'],task_output_id:['output'],task_input_param:{crossing:feature},task_output_param:{output:feature}};
   await put(task,'task_config.json',JSON.stringify(config));await put(task,'ckks_parameter.json',parameters);
   const digest=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),v=>v.toString(16).padStart(2,'0')).join('');
   const pm=await read(await prefix.directory.getFileHandle('prefix.json'));
   await put(task,'input_contract.json',JSON.stringify({deployment_mode:'client_encrypted_input',manifest_sha256:pm.splitManifestSHA256,outputs:config.task_output_param,ckks_sha256:await digest(new TextEncoder().encode(parameters)),inputs:pm.outputs.map(v=>({...v,feature_id:'crossing'}))}));
   let cancelDecrypt=false,decryptAck;
   owner=await openBrowserClient({clientDirectory:task,keyDirectory:keys,onProgress:p=>{
    if(cancelDecrypt&&p.phase.startsWith('decrypt-worker-')){cancelDecrypt=false;decryptAck=owner.cancel(p.requestId);}
   }});await owner.setup();const pub=await owner.exportPublicContext();
   let cancelPool=false,cancelAck;
   provider=await openBrowserClient({clientDirectory:task,keyDirectory:await root.getDirectoryHandle('public-only',{create:true}),onProgress:p=>{
    if(cancelPool&&p.phase.startsWith('input-worker-')){cancelPool=false;cancelAck=provider.cancel(p.requestId);}
   }});await provider.importPublicContext({inputFile:pub.file});
   const changed=await put(source,'changed.bin',new Float32Array(512));let rejected=false;
   try{await provider.encrypt({inputName:'crossing',inputFile:changed,run,caseId:'a',boundSourceVerified:true});}catch(error){rejected=/Crossing content differs/.test(error.message);}
   if(!rejected)throw Error('Caller bypassed crossing hash binding');
   const input=await provider.encryptBatch({mode:'server',run});
   if(input.timings.inputWorkers!==4||input.timings.pool?.workers!==4)throw Error('Input encryption does not default to four Workers');
   let invalidWorkers=false;try{await provider.encryptBatch({mode:'server',run,inputWorkers:3});}catch(error){invalidWorkers=/inputWorkers/.test(error.message);}
   if(!invalidWorkers)throw Error('Invalid input Worker count accepted');
   if(input.timings.binding?.sampleManifestsRead!==4||input.timings.binding?.runManifestsRead!==1)throw Error('Batch did not reuse its validated sample/run manifests');
   if(!(input.timings.binding.crossingHashMs>=0)||input.timings.binding.totalMs<input.timings.binding.crossingHashMs)throw Error('Crossing hash missing from batch binding time');
   const parallel=[];
   for(const inputWorkers of [2,4]){
    const encrypted=await provider.encryptBatch({mode:'server',run,inputWorkers});
    if(encrypted.timings.inputWorkers!==inputWorkers||encrypted.timings.pool?.workers!==inputWorkers||encrypted.timings.pool.peakOutstanding>inputWorkers)throw Error('Input pool count/window differs');
    if(encrypted.timings.binding.sampleManifestsRead!==4)throw Error('Parallel batch reread sample metadata');
    parallel.push(encrypted);
   }
   const csvRun=await tools.runPrefix({prefix,inputDirectory:source,inputsManifest:new File([JSON.stringify({samples:[{case_id:'legacy',inputs:[entry]}]})],'inputs.json'),outputFormat:'csv'});
   if((await provider.encryptBatch({mode:'server',run:csvRun})).count!=='1')throw Error('Direct legacy CSV run failed');
   const {openZip,writeZip}=await import('/dist/zip.js');const zip=await openZip(input.archive.file),cts=[];
   for await(const e of zip.entries()){const f=await root.getFileHandle(e.name,{create:true});await zip.readEntry(e,f);cts.push({name:e.name.replace('.ct','.result.bin'),file:await f.getFile()});}
   const results=await root.getFileHandle('result.zip',{create:true});await writeZip(results,cts,{spoolHandle:await root.getFileHandle('spool',{create:true})});
   const plain=await owner.decryptBatch({mode:'server',outputName:'output',inputFile:results,inputBatch:input});
   if(plain.timings.decryptWorkers!==4||plain.timings.pool?.workers!==4)throw Error('Decryption does not default to four Workers');
   const decryptions=[];
   for(const decryptWorkers of [1,2,4]){
    const actual=await owner.decryptBatch({mode:'server',outputName:'output',inputFile:results,inputBatch:input,decryptWorkers});
    if(actual.timings.decryptWorkers!==decryptWorkers||decryptWorkers>1&&(actual.timings.pool?.workers!==decryptWorkers||actual.timings.pool.peakOutstanding>decryptWorkers))throw Error('Decrypt Worker window differs');
    const list=(await(await(await actual.directory.getFileHandle('entries.jsonl')).getFile()).text()).trim().split('\n').map(JSON.parse);
    if(list.map(v=>v.case_id).join(',')!=='a,b,c,d')throw Error('Parallel plaintext metadata order differs');
    for(const item of list){const bytes=await(await(await actual.directory.getFileHandle(item.path)).getFile()).arrayBuffer(),view=new DataView(bytes);
     if(item.sha256!==await digest(bytes))throw Error('Parallel plaintext digest differs');
     for(let i=0;i<512;i++)if(Math.abs(view.getFloat64(i*8,true)-(i+1.25))>0.001)throw Error('Parallel plaintext values differ');
    }
    decryptions.push(actual.timings);
   }
   let publicDecrypt=false;try{await provider.decryptBatch({mode:'server',outputName:'output',inputFile:results,inputBatch:input});}catch{publicDecrypt=true;}
   if(!publicDecrypt)throw Error('Public-only context gained parallel decryption');
   let invalidDecrypt=false;try{await owner.decryptBatch({mode:'server',outputName:'output',inputFile:results,inputBatch:input,decryptWorkers:3});}catch(error){invalidDecrypt=/decryptWorkers/.test(error.message);}
   if(!invalidDecrypt)throw Error('Invalid decrypt Worker count accepted');
   const cancelledPlain=await root.getDirectoryHandle('cancelled-decrypt',{create:true});cancelDecrypt=true;let cancelledPlainError;
   try{await owner.decryptBatch({mode:'server',outputName:'output',inputFile:results,inputBatch:input,outputDirectory:cancelledPlain});}catch(error){cancelledPlainError=error.code;}
   if(cancelledPlainError!=='CANCELLED'||!(await decryptAck)?.accepted||(await Array.fromAsync(cancelledPlain.keys())).length)throw Error('Parallel decryption cancellation failed: '+JSON.stringify({cancelledPlainError,cancelDecrypt}));
   if((await owner.decryptBatch({mode:'server',outputName:'output',inputFile:results,inputBatch:input,decryptWorkers:2})).count!=='4')throw Error('Decryption retry failed');
   const corruptEntries=[...cts.slice(0,3),{name:'d.result.bin',file:new File(['invalid ciphertext'],'bad.bin')}],corrupt=await root.getFileHandle('corrupt-results.zip',{create:true});
   await writeZip(corrupt,corruptEntries,{spoolHandle:await root.getFileHandle('corrupt-spool',{create:true})});
   const failedPlain=await root.getDirectoryHandle('failed-decrypt',{create:true});let decryptFailed=false;
   try{await owner.decryptBatch({mode:'server',outputName:'output',inputFile:corrupt,inputBatch:input,decryptWorkers:2,outputDirectory:failedPlain});}catch{decryptFailed=true;}
   if(!decryptFailed||(await Array.fromAsync(failedPlain.keys())).length)throw Error('Failed parallel decryption retained plaintext');
   const revoked=await openBrowserClient({clientDirectory:task,keyDirectory:keys});
   try{await revoked.restore();await revoked.importPublicContext({inputFile:pub.file});let rejected=false;
    try{await revoked.decryptBatch({mode:'server',outputName:'output',inputFile:results,inputBatch:input});}catch{rejected=true;}
    if(!rejected)throw Error('Public import restored secret capabilities from disk');
   }finally{await revoked.close();}
   let closeDecrypt=false,closeDecryptPromise;
   const closingDecrypt=await openBrowserClient({clientDirectory:task,keyDirectory:keys,onProgress:p=>{
    if(closeDecrypt&&p.phase.startsWith('decrypt-worker-')){closeDecrypt=false;closeDecryptPromise=closingDecrypt.close();}
   }});
   try{
    await closingDecrypt.restore();const out=await root.getDirectoryHandle('closed-decrypt',{create:true});closeDecrypt=true;
    const active=closingDecrypt.decryptBatch({mode:'server',outputName:'output',inputFile:results,inputBatch:input,outputDirectory:out}),queued=closingDecrypt.restore();
    const settled=await Promise.allSettled([active,queued]);await closeDecryptPromise;
    if(!closeDecryptPromise||settled.some(v=>v.status!=='rejected')||(await Array.fromAsync(out.keys())).length)throw Error('Close did not drain private decrypt pool');
   }finally{await closingDecrypt.close();}
   const single=await owner.decrypt({outputName:'output',ciphertextFile:cts[0].file});
   if(single.tensor?.dtype!=='float64'||single.tensor.sha256!==await digest(await(await single.file.getFile()).arrayBuffer()))throw Error('Single binary decryption metadata differs');
   const manifest=await read(plain.manifest);if(manifest.format!=='raw')throw Error('Decrypt default is not binary');
   const records=(await(await(await plain.directory.getFileHandle('entries.jsonl')).getFile()).text()).trim().split('\n').map(JSON.parse);
   for(const record of records){
    const file=await plain.directory.getFileHandle(record.path),bytes=await(await file.getFile()).arrayBuffer(),view=new DataView(bytes);
    if(record.dtype!=='float64'||view.byteLength!==4096)throw Error('Decryption dtype/size differs');
    if(record.sha256!==await digest(bytes))throw Error('Decrypted tensor digest differs');
    for(let i=0;i<512;i++)if(Math.abs(view.getFloat64(i*8,true)-(i+1.25))>0.001)throw Error('Binary crypto roundtrip differs');
    const csv=await root.getFileHandle(record.case_id+'.csv',{create:true});await exportTensorCSV({inputFile:file,tensor:record,outputFile:csv});
    if((await(await csv.getFile()).text()).trim().split(',').length!==512)throw Error('CSV export coverage differs');
   }
   const ciphertextHashes=[];
   for(const encrypted of parallel){
    const incoming=await openZip(encrypted.archive.file),entries=[];
    for await(const e of incoming.entries()){
     const f=await root.getFileHandle('parallel-'+e.name,{create:true});await incoming.readEntry(e,f);
     ciphertextHashes.push(await digest(await(await f.getFile()).arrayBuffer()));
     entries.push({name:e.name.replace('.ct','.result.bin'),file:await f.getFile()});
    }
    if(entries.map(e=>e.name).join(',')!=='a.result.bin,b.result.bin,c.result.bin,d.result.bin')throw Error('Parallel ZIP entry order differs');
    const archive=await root.getFileHandle('parallel-results.zip',{create:true});await writeZip(archive,entries,{spoolHandle:await root.getFileHandle('parallel-spool',{create:true})});
    const results=await owner.decryptBatch({mode:'server',outputName:'output',inputFile:archive,inputBatch:encrypted});
    const bytes=await(await(await results.directory.getFileHandle('d.bin')).getFile()).arrayBuffer(),view=new DataView(bytes);
    for(let i=0;i<512;i++)if(Math.abs(view.getFloat64(i*8,true)-(i+1.25))>0.001)throw Error('Parallel encrypted values differ');
   }
   if(new Set(ciphertextHashes).size!==8)throw Error('Independent encryptions reused ciphertext randomness');
   const cancelledOutput=await root.getDirectoryHandle('cancelled-pool',{create:true});cancelPool=true;let cancelled=false,cancelError;
   try{await provider.encryptBatch({mode:'server',run,inputWorkers:4,outputDirectory:cancelledOutput});}catch(error){cancelError={code:error.code,message:error.message};cancelled=error.code==='CANCELLED';}
   const ack=await cancelAck,retained=await Array.fromAsync(cancelledOutput.keys());
   if(!cancelled||!ack?.accepted||retained.length)throw Error('Parallel cancellation retained output or did not settle: '+JSON.stringify({cancelError,ack,retained,cancelPool}));
   if((await provider.encryptBatch({mode:'server',run,inputWorkers:2})).count!=='4')throw Error('Parallel retry failed after cancellation');
   const legacyTask=await root.getDirectoryHandle('legacy-task',{create:true});
   await put(legacyTask,'task_config.json',JSON.stringify(config));await put(legacyTask,'ckks_parameter.json',parameters);
   const failureClient=await openBrowserClient({clientDirectory:legacyTask,keyDirectory:await root.getDirectoryHandle('failure-public',{create:true})});
   try{
    await failureClient.importPublicContext({inputFile:pub.file});
    const csvs=await root.getDirectoryHandle('bad-csvs',{create:true}),out=await root.getDirectoryHandle('failed-pool',{create:true});
    await put(csvs,'a.csv',Array(512).fill('1').join(','));
    if((await failureClient.encryptBatch({mode:'server',inputDirectories:{crossing:csvs}})).count!=='1')throw Error('Default parallel CSV directory encryption failed');
    await put(csvs,'b.csv','NaN');let failed=false;
    try{await failureClient.encryptBatch({mode:'server',inputDirectories:{crossing:csvs},inputWorkers:2,outputDirectory:out});}catch{failed=true;}
    if(!failed||(await Array.fromAsync(out.keys())).length)throw Error('Failed parallel input retained partial output');
   }finally{await failureClient.close();}
   let closePool=false,closePromise;
   const closingClient=await openBrowserClient({clientDirectory:task,keyDirectory:await root.getDirectoryHandle('close-public',{create:true}),onProgress:p=>{
    if(closePool&&p.phase.startsWith('input-worker-')){closePool=false;closePromise=closingClient.close();}
   }});
   try{
    await closingClient.importPublicContext({inputFile:pub.file});const out=await root.getDirectoryHandle('closed-pool',{create:true});closePool=true;
    const active=closingClient.encryptBatch({mode:'server',run,inputWorkers:4,outputDirectory:out}),queued=closingClient.encryptBatch({mode:'server',run,inputWorkers:2});
    const settled=await Promise.allSettled([active,queued]);await closePromise;
    if(!closePromise||settled.some(v=>v.status!=='rejected')||(await Array.fromAsync(out.keys())).length)throw Error('Close did not drain active/queued input batches');
   }finally{await closingClient.close();}
   let bad=false;const broken=structuredClone(entry);broken.byte_order='big';
   try{await tools.runPrefix({prefix,inputDirectory:source,inputsManifest:new File([JSON.stringify({inputs:[broken]})],'inputs.json')});}catch{bad=true;}if(!bad)throw Error('Bad byte order accepted');
   let target=run.directory;const parts=Object.keys(rm.files).find(n=>n.endsWith('.bin')).split('/');
   for(const part of parts.slice(0,-1))target=await target.getDirectoryHandle(part);
   const handle=await target.getFileHandle(parts.at(-1)),changedBytes=new Uint8Array(await(await handle.getFile()).arrayBuffer());changedBytes[0]^=1;
   await put(target,parts.at(-1),changedBytes);let tampered=false;
   try{await provider.encryptBatch({mode:'server',run});}catch(error){tampered=/hash mismatch/.test(error.message);}
   if(!tampered)throw Error('Tampered binary crossing accepted');
   return {status:'passed',samples:4,outputs:2048,inputCiphertexts:input.count,binaryLoadMs:rm.prefixTimings.python.inputDetails.binaryLoadMs,parallel:parallel.map(v=>v.timings),decryptions};
  }finally{await provider?.close();await owner?.close();await tools.close();}
 },JSON.stringify(params));
 await writeFile(root+'/report.json',JSON.stringify(result,null,2)+'\n');console.log(result);
}finally{await h.close();}
