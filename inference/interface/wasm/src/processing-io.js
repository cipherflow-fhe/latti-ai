import {openFileWriter} from './file-writer.js';
import {safeName,cleanupAfter} from './io.js';

// One instance per coordinator/Worker. Durations are local accumulated work,
// not batch wall time; adding lanes must never be reported as elapsed time.
export function processingIO(directory,check=()=>{},lane=-1) {
  const metrics={readMs:0,computeMs:0,hashMs:0,writeMs:0,closeMs:0,readBytes:0,writeBytes:0,filesWritten:0,syncFiles:0};
  const timed=async(name,action)=>{check();const start=performance.now();try{return await action();}finally{metrics[name]+=performance.now()-start;}};
  const file=async source=>source.kind==='file'?source.getFile():source;
  const io={directory,lane,check,metrics,
    file:source=>timed('readMs',()=>file(source)),
    async read(source,format='bytes') {
      return timed('readMs',async()=>{
        const value=await file(source);metrics.readBytes+=value.size;
        return format==='text'?value.text():value.arrayBuffer();
      });
    },
    compute:action=>timed('computeMs',action),
    hash:bytes=>timed('hashMs',async()=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),v=>v.toString(16).padStart(2,'0')).join('')),
    async write(path,data) {
      const parts=path.split('/');parts.forEach(safeName);check();
      let dir=directory;
      for(const name of parts.slice(0,-1))dir=await dir.getDirectoryHandle(name,{create:true});
      const handle=await dir.getFileHandle(parts.at(-1),{create:true});
      const bytes=typeof data==='string'?new TextEncoder().encode(data):data;
      if(!(bytes instanceof Uint8Array))throw Error('Expected UTF-8 text or Uint8Array');
      let writer;
      try {
        await timed('writeMs',async()=>{
          writer=await openFileWriter(handle);if(writer.kind==='opfs-sync')metrics.syncFiles++;
          for(let at=0;at<bytes.length;at+=1048576){check();const chunk=bytes.subarray(at,at+1048576);await writer.write(chunk);metrics.writeBytes+=chunk.length;}
        });
        await timed('closeMs',()=>writer.close());metrics.filesWritten++;return handle;
      }catch(error){if(writer)await cleanupAfter(error,[()=>writer.abort()]);throw error;}
    },
  };
  return io;
}
