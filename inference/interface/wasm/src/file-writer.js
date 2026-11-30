// Sync access is available only for OPFS in Dedicated Workers. Ordinary selected
// directories keep the WritableStream path and its atomic close semantics.
export async function openFileWriter(handle,mode='auto') {
  if(mode==='auto'&&typeof handle.createSyncAccessHandle==='function') {
    let access;
    try {access=await handle.createSyncAccessHandle();}
    catch(error){if(!['NotSupportedError','InvalidStateError','TypeError'].includes(error.name))throw error;}
    if(access) {
      let position=0,closed=false;
      const close=()=>{if(!closed){access.close();closed=true;}};
      try{access.truncate(0);}catch(error){close();throw error;}
      return {kind:'opfs-sync',write(bytes){
        let offset=0;while(offset<bytes.byteLength){const n=access.write(bytes.subarray(offset),{at:position});
          if(!Number.isSafeInteger(n)||n<=0||n>bytes.byteLength-offset)throw new Error('Short OPFS write');offset+=n;position+=n;}
      },seek(at){position=at;},close(){try{access.flush();}finally{close();}},abort(){try{access.truncate(0);}finally{close();}}};
    }
  }
  const writer=await handle.createWritable();
  return {kind:'async',write:bytes=>writer.write(bytes),seek:at=>writer.seek(at),close:()=>writer.close(),abort:()=>writer.abort()};
}
