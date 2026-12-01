import test from 'node:test';
import assert from 'node:assert/strict';

test('raw float32 input becomes bounded little-endian float64 encryption reads',async()=>{
  const {rawTensorSource}=await import('../src/tensor.js');
  const file=new File([new Uint8Array([0,0,160,63,0,0,0,192,0,0,0,128])],'input.bin');
  const tensor={format:'raw',dtype:'float32',shape:[1,3],axes:['N','F'],bytes:12,byte_order:'little',order:'C'};
  const source=rawTensorSource(file,tensor);assert.equal(source.size,24n);
  const data=new DataView((await source.readAt(8n,16n)).buffer);
  assert.equal(data.getFloat64(0,true),-2);assert.ok(Object.is(data.getFloat64(8,true),-0));
  for(const change of [{bytes:16},{dtype:'float16'},{shape:[3,2]},{byte_order:'big'},{order:'F'}])assert.throws(()=>rawTensorSource(file,{...tensor,...change}));
});

test('raw tensor CSV export preserves float64 and rejects nonfinite values',async()=>{
  const {exportTensorCSV}=await import('../src/tensor.js');
  const bytes=new Uint8Array(16),view=new DataView(bytes.buffer);view.setFloat64(0,1+2**-40,true);view.setFloat64(8,-2.25,true);
  const tensor={format:'raw',dtype:'float64',shape:[1,2],axes:['N','F'],bytes:16,byte_order:'little',order:'C'};
  let output='',aborted=false;
  const outputFile={createWritable:async()=>({write:async text=>{output+=text;},close:async()=>{},abort:async()=>{aborted=true;}})};
  await exportTensorCSV({inputFile:new File([bytes],'values.bin'),tensor,outputFile});
  assert.equal(output,'1.0000000000009095,-2.25\n');
  view.setFloat64(0,Infinity,true);
  await assert.rejects(exportTensorCSV({inputFile:new File([bytes],'values.bin'),tensor,outputFile}),/finite/);
  assert.equal(aborted,true);
});
