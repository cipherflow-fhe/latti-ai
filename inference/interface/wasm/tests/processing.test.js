import test from 'node:test';
import assert from 'node:assert/strict';

// Losing chunk bounds or aborting cleanup leaves unbounded writes / locked OPFS files.
test('processing I/O chunks writes at 1 MiB and aborts an interrupted writer',async()=>{
  const {processingIO}=await import('../src/processing-io.js');
  let written=0,largest=0,closed=0,aborted=0,stop=false;
  const handle={createWritable:async()=>({write:async b=>{written+=b.length;largest=Math.max(largest,b.length);},close:async()=>{closed++;},abort:async()=>{aborted++;}})};
  const directory={getFileHandle:async()=>handle};
  const io=processingIO(directory,()=>{if(stop)throw Error('cancelled');});
  await io.write('tensor.bin',new Uint8Array(2*1048576+17));
  assert.equal(written,2097169);assert.equal(largest,1048576);assert.equal(closed,1);
  assert.equal(io.metrics.writeBytes,2097169);assert.equal(io.metrics.filesWritten,1);
  const original=handle.createWritable;
  handle.createWritable=async()=>{const w=await original();return {...w,write:async b=>{await w.write(b);stop=true;}};};
  await assert.rejects(io.write('cancel.bin',new Uint8Array(2097152)),/cancelled/);
  assert.equal(aborted,1);assert.equal(closed,1);
});

test('processing I/O times reads/hash/compute and rejects path escapes before writes',async()=>{
  const {processingIO}=await import('../src/processing-io.js');
  const io=processingIO({getFileHandle(){throw Error('unexpected write');}});
  const bytes=await io.read(new File(['abc'],'input.bin'));
  assert.deepEqual([...new Uint8Array(bytes)],[97,98,99]);
  assert.equal(await io.hash(bytes),'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
  assert.equal(await io.compute(()=>6*7),42);
  assert.equal(io.metrics.readBytes,3);
  assert.ok(io.metrics.readMs>=0&&io.metrics.hashMs>=0&&io.metrics.computeMs>=0);
  for(const name of ['../bad','a/../../bad','/abs','a\\b'])await assert.rejects(io.write(name,new Uint8Array()),/path|name/i);
});
