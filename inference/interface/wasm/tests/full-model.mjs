import {mkdir,writeFile} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {browserHarness} from './browser-harness.mjs';
const root=process.env.LATTI_FULL_MODEL_EVIDENCE||'/tmp/latti-full-model-check';await mkdir(root,{recursive:true});
execFileSync(process.env.PYTHON||'python3',[new URL('./prefix-export.py',import.meta.url).pathname,root+'/fixtures']);
// Original exported models commonly retain a symbolic batch dimension.
execFileSync(process.env.PYTHON||'python3',['-c',`import onnx,sys
p=sys.argv[1];m=onnx.load(p,load_external_data=False)
for v in [*m.graph.input,*m.graph.output]:
 if v.name!='constant':v.type.tensor_type.shape.dim[0].dim_param='batch'
onnx.save(m,p)
`,root+'/fixtures/private-source/model.onnx']);
const h=await browserHarness(root,{'/fixtures/':root+'/fixtures/private-source'});
try{
 const result=await h.page.evaluate(async()=>{
  const {openBrowserModelTools}=await import('/dist/index.js');
  const tools=await openBrowserModelTools(),root=await navigator.storage.getDirectory(),source=await root.getDirectoryHandle('source',{create:true});
  const put=async(n,data)=>{const f=await source.getFileHandle(n,{create:true}),w=await f.createWritable();await w.write(data);await w.close();return f;};
  for(const name of ['model.onnx','weights.data'])await put(name,await(await fetch('/fixtures/'+name)).arrayBuffer());
  await put('input.bin',new Float32Array(Array.from({length:512},(_,i)=>i+.25)));
  const entries={samples:['a','b','c'].map(case_id=>({case_id,inputs:[{name:'input',file:'input.bin',format:'raw',dtype:'float32',shape:[1,512],axes:['N','F'],bytes:2048,byte_order:'little',order:'C'}]}))};
  try{
   if(!tools.runModel)throw Error('Missing generic full-model inference');
   const result=await tools.runModel({source:{directory:source,modelPath:'model.onnx'},inputDirectory:source,inputsManifest:new File([JSON.stringify(entries)],'inputs.json')});
   const manifest=JSON.parse(await(await result.manifest.getFile()).text());
   const at=async path=>{let d=result.directory;const p=path.split('/');for(const n of p.slice(0,-1))d=await d.getDirectoryHandle(n);return(await d.getFileHandle(p.at(-1))).getFile();};
   const batch=JSON.parse(await(await at(manifest.entry)).text());
   if(batch.samples.length!==3||manifest.execution.sessionCreations!==1||manifest.execution.runs!==3)throw Error('No full-model session reuse');
   for(const sample of batch.samples){
    if(sample.outputs.length!==4)throw Error('Full output coverage differs');
    for(const output of sample.outputs){const f=await at(output.file);if(f.size!==output.bytes)throw Error('Output length differs');
     const view=new DataView(await f.arrayBuffer());for(let i=0;i<512;i++){
      const expected={input:i+.25,crossing:i+1.25,output:Math.fround((i+1.25)*117.125),constant:3.5}[output.name];
      if(view.getFloat32(i*4,true)!==expected)throw Error('Full-model reference numerical mismatch: '+output.name);
     }
    }
   }
   return {status:'passed',manifest,batch};
  }finally{await tools.close();}
 });
 await writeFile(root+'/result.json',JSON.stringify(result,null,2));console.log(result.status);
}finally{await h.close();}
