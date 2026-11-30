import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import path from 'node:path';
import {browserHarness} from './browser-harness.mjs';

const root=path.resolve(process.env.LATTI_PROVISION_INTEGRITY_ROOT||'/tmp/latti-provision-integrity');
await mkdir(root,{recursive:true});
execFileSync(process.env.PYTHON||'python3',[new URL('./model-failure-fixtures.py',import.meta.url).pathname,path.join(root,'fixtures')]);
const harness=await browserHarness(root,{'/fixtures/':path.join(root,'fixtures')});
try {
 const result=await harness.page.evaluate(async()=>{
  const {openBrowserClient}=await import('/dist/index.js');
  const root=await navigator.storage.getDirectory();
  const put=async(directory,name,data)=>{const parts=name.split('/');for(const part of parts.slice(0,-1))directory=await directory.getDirectoryHandle(part,{create:true});const file=await directory.getFileHandle(parts.at(-1),{create:true}),writer=await file.createWritable();await writer.write(data);await writer.close();return file;};
  const get=async(directory,name)=>{const parts=name.split('/');for(const part of parts.slice(0,-1))directory=await directory.getDirectoryHandle(part);return directory.getFileHandle(parts.at(-1));};
  const sha=async handle=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await(await handle.getFile()).arrayBuffer())),b=>b.toString(16).padStart(2,'0')).join('');
  const manifest=await(await fetch('/fixtures/parameter-task/artifact-manifest.json')).json();
  const directory=await root.getDirectoryHandle('task',{create:true});
  for(const name of Object.keys(manifest.files))await put(directory,name,await(await fetch('/fixtures/parameter-task/'+name)).arrayBuffer());
  const task={directory,manifest:await put(directory,'artifact-manifest.json',JSON.stringify(manifest))};
  const parameterDirectory=await directory.getDirectoryHandle('task').then(dir=>dir.getDirectoryHandle('provisioner'));
  const keyDirectory=await root.getDirectoryHandle('keys',{create:true}),outputDirectory=await root.getDirectoryHandle('exports',{create:true});
  const client=await openBrowserClient({clientDirectory:parameterDirectory,keyDirectory});
  const rejected=[];let setup;
  const reject=async(name,action,pattern)=>{let failure;try{await action();}catch(error){failure=error;}if(!failure||!pattern.test(failure.message))throw new Error(name+': rejection missing: '+failure?.message);rejected.push(name);};
  try {
   setup=await client.setup();
   if(await sha(setup.evalContext.file)!==setup.evalContext.sha256||await sha(setup.fullContext.file)!==setup.fullContext.sha256)throw new Error('Direct key hashes differ from actual files');
   const before=(await(await setup.evalContext.file.getFile()).slice(0,1).arrayBuffer());
   const patch=async data=>{const writer=await setup.evalContext.file.createWritable({keepExistingData:true});await writer.write({type:'write',position:0,data});await writer.close();};
   await patch(new Uint8Array([0]));
   const deferred=await client.restore();
   if(deferred.evaluationContextValidation!=='deferred')throw new Error('Key-only restore validated evaluation file');
   await reject('explicit evaluation hash corruption',()=>client.validateEvaluationContext(),/hash mismatch/);
   const corrupt=await client.provisionRunner({task,parameterDirectory,outputDirectory});
   if(corrupt.timings.evaluationContextCopyValidationMs!==0)throw new Error('Provision read evaluation bytes');
   const corruptFiles=JSON.parse(await(await corrupt.manifest.getFile()).text()).files;
   if(corruptFiles['eval_context.bin']||!corruptFiles['evaluation_context.json'])throw new Error('Runner did not reference shared evaluation');
   rejected.push('corrupt evaluation deferred to native load');
   await patch(before);
   const valid=await client.provisionRunner({task,parameterDirectory,outputDirectory});
   if(valid.timings.detail.parameterWorkers!==4||valid.timings.detail.pool.workers!==4)throw new Error('Default provision must use four parameter Workers');
   const bundle=JSON.parse(await(await valid.manifest.getFile()).text());
   for(const [name,entry]of Object.entries(bundle.files))if(await sha(await get(valid.directory,name))!==entry.sha256)throw new Error('Direct Runner hash mismatch: '+name);
   const reference=JSON.parse(await(await(await get(valid.directory,'evaluation_context.json')).getFile()).text());
   const deployment=JSON.parse(await(await setup.evaluationContext.manifest.getFile()).text());
   if(JSON.stringify(reference)!==JSON.stringify(deployment)||JSON.stringify(reference)!==JSON.stringify(corrupt.evaluationContext))throw new Error('Tasks did not reuse the same evaluation deployment binding');
   const parameters=JSON.parse(await(await(await get(valid.directory,'encrypted_model_parameters/manifest.json')).getFile()).text());
   if(Object.values(parameters.arguments).some(arg=>'verified_count' in arg||'encoding_max_abs_error' in arg)||'verifyMs' in valid.timings.detail.pool.crypto)throw new Error('Removed slot verification metadata is still emitted');
   const published=await(await valid.manifest.getFile()).text();
   await(await(await keyDirectory.getDirectoryHandle(setup.profileId)).getDirectoryHandle('public')).removeEntry('eval_context.bin');
   await client.restore();
   await reject('missing evaluation file explicit check',()=>client.validateEvaluationContext(),/could not be found/);
   const missing=await client.provisionRunner({task,parameterDirectory});
   if(missing.timings.evaluationContextCopyValidationMs!==0)throw new Error('Provision accessed missing evaluation');
   rejected.push('missing evaluation deferred to native load');
   if(await(await valid.manifest.getFile()).text()!==published)throw new Error('Failed operation changed committed Runner');
   return {status:'passed',rejected,generatedHashesMatchFiles:true,committedRunnerProtected:true,keyOnlyRestoreAllowsMissingEvaluation:true,provisionReferencesWithoutEvaluationIO:true,multipleTasksShareEvaluationBinding:true,parameterSelfVerificationRemoved:true,timings:valid.timings};
  }finally{await client.close();}
 });
 assert.equal(result.status,'passed');await writeFile(path.join(root,'report.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));
}finally{await harness.close();await writeFile(path.join(root,'memory.json'),JSON.stringify({rss:harness.rss,phases:harness.phaseMetrics},null,2)+'\n');}
