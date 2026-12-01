// Raw tensor files carry no header; their manifest describes every byte.
export function rawTensorSource(file,tensor) {
  const width={float32:4,float64:8}[tensor?.dtype];
  if(tensor?.format!=='raw'||!width||tensor.order!=='C'||tensor.byte_order!=='little'||
    !Array.isArray(tensor.shape)||!tensor.shape.length||tensor.shape.some(v=>!Number.isSafeInteger(v)||v<=0)||
    !Array.isArray(tensor.axes)||tensor.axes.length!==tensor.shape.length||new Set(tensor.axes).size!==tensor.axes.length||tensor.axes.some(v=>typeof v!=='string'||!v))throw Error('Invalid raw tensor metadata');
  const count=tensor.shape.reduce((a,b)=>a*b,1),bytes=count*width;
  if(!Number.isSafeInteger(bytes)||count>2**26||Number(tensor.bytes)!==bytes||file.size!==bytes)throw Error('Raw tensor size differs from shape/dtype');
  return {size:BigInt(count*8),async readAt(offset,length){
    if(offset<0n||length<0n||offset%8n||length%8n||length>4194304n||offset+length>BigInt(count*8))throw Error('Invalid tensor read range');
    const start=Number(offset/8n),n=Number(length/8n),raw=await file.slice(start*width,(start+n)*width).arrayBuffer();
    if(raw.byteLength!==n*width)throw Error('Truncated raw tensor');
    const view=new DataView(raw),output=width===8?new Uint8Array(raw):new Uint8Array(n*8),out=new DataView(output.buffer);
    for(let i=0;i<n;i++){
      const v=width===4?view.getFloat32(i*4,true):view.getFloat64(i*8,true);
      if(!Number.isFinite(v))throw Error('Nonfinite tensor value');
      if(width===4)out.setFloat64(i*8,v,true);
    }
    return output;
  }};
}

/** Optional interchange export; the inference pipeline consumes binary files. */
export async function exportTensorCSV({inputFile,tensor,outputFile,check=()=>{}}) {
  const file=inputFile.kind==='file'?await inputFile.getFile():inputFile,source=rawTensorSource(file,tensor);
  const writer=await outputFile.createWritable();
  try{
    for(let at=0n;at<source.size;at+=65536n){
      check();const bytes=await source.readAt(at,source.size-at<65536n?source.size-at:65536n),view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),fields=[];
      for(let i=0;i<view.byteLength;i+=8)fields.push(String(view.getFloat64(i,true)));
      await writer.write((at?',':'')+fields.join(','));
    }
    await writer.write('\n');check();await writer.close();
  }catch(error){await writer.abort().catch(()=>{});throw error;}
}
