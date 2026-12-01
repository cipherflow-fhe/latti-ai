import {pump,fileSource} from './io.js';
import {numericToCSV} from './csv.js';

// The same bounded primitive serves the coordinator and private model-side
// Workers. A caller-provided target is the uncommitted final output file.
export async function decryptTensor({core,source,work,target,outputName,packing,outputFormat='bin',check,progress}) {
 if(!['bin','csv'].includes(outputFormat))throw Error('Invalid plaintext output format');
 const started=performance.now(),timings={ciphertextStageMs:0};
 let mark=started;
 const outputs=await pump(core,'decrypt',[outputName,String(source.size)],work,{ciphertext:fileSource(source)},check,progress,
  outputFormat==='bin'&&target?{target:async id=>{if(id!=='values')throw Error('Unknown plaintext stream');return target;}}:{});
 timings.cryptoMs=performance.now()-mark;timings.cryptoDetail=outputs.timings;mark=performance.now();
 const value=outputs.get('values');
 if(outputFormat==='bin'){
  let sha256=value.sha256;
  if(!sha256){
   const file=await value.handle.getFile(),hash=await pump(core,'sha256',['',String(file.size)],work,{bytes:fileSource(file)},check,progress);
   sha256=(await(await hash.get('sha256').handle.getFile()).text()).trim();
  }
  timings.plaintextHashMs=performance.now()-mark;
  const count=Number(value.bytes)/8;
  let shape=packing.dim===0?[1,count]:[1,packing.channel,...(packing.shape||[])];
  if(shape.reduce((a,b)=>a*b,1)!==count)shape=[count];
  const axes=shape.length===2?['N','F']:shape.map((_,i)=>'D'+i);
  timings.totalMs=performance.now()-started;
  return {file:value.handle,role:'plaintext',direct:!!target,timings,
   tensor:{format:'raw',dtype:'float64',shape,axes,order:'C',byte_order:'little',bytes:String(value.bytes),sha256}};
 }
 const file=target||await work.getFileHandle('plaintext.part',{create:true});
 await numericToCSV(await value.handle.getFile(),file,check);
 timings.numericToCSVMs=performance.now()-mark;timings.totalMs=performance.now()-started;
 return {file,role:'plaintext',direct:!!target,timings};
}
