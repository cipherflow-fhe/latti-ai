import test from 'node:test';
import assert from 'node:assert/strict';
import {openFileWriter} from '../src/file-writer.js';

test('OPFS writer retries partial writes, flushes and releases its lock',async()=>{
  const calls=[],stored=[];let count=0;
  const writer=await openFileWriter({async createSyncAccessHandle(){return {
    truncate:n=>calls.push(['truncate',n]),write(bytes,{at}){const n=Math.min(2,bytes.length);stored.push([at,...bytes.subarray(0,n)]);return n;},
    flush:()=>calls.push(['flush']),close:()=>count++,
  };}});
  assert.equal(writer.kind,'opfs-sync');await writer.write(new Uint8Array([1,2,3]));await writer.close();
  assert.deepEqual(stored,[[0,1,2],[2,3]]);assert.deepEqual(calls,[['truncate',0],['flush']]);assert.equal(count,1);
});

test('ordinary directories fall back, but quota/permission errors propagate',async()=>{
  const handle={async createSyncAccessHandle(){throw new DOMException('external','InvalidStateError');},async createWritable(){return {write(){},close(){},abort(){}};}};
  assert.equal((await openFileWriter(handle)).kind,'async');
  handle.createSyncAccessHandle=async()=>{throw new DOMException('full','QuotaExceededError');};
  await assert.rejects(openFileWriter(handle),/full/);
});

test('OPFS zero write fails and abort clears partial bytes and closes',async()=>{
  const calls=[];
  const writer=await openFileWriter({async createSyncAccessHandle(){return {truncate:n=>calls.push(n),write:()=>0,close:()=>calls.push('close')};}});
  assert.throws(()=>writer.write(new Uint8Array([1])),/Short OPFS write/);await writer.abort();assert.deepEqual(calls,[0,0,'close']);
});
