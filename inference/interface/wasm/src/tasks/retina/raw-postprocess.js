// Retina-DKD: two logits in [DN, NDRD] order; ties select class 0, like torch.argmax.
function parseCSV(text) {
  const rows = [];
  let row = [], field = '', quoted = false, closed = false;
  const endField = () => { row.push(field); field = ''; closed = false; };
  const endRow = () => { endField(); if (row.some(value => value !== '')) rows.push(row); row = []; };
  text = text.replace(/^\uFEFF/, '');
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; } else { quoted = false; closed = true; }
      } else field += c;
    } else if (c === ',') endField();
    else if (c === '\n' || c === '\r') { endRow(); if (c === '\r' && text[i + 1] === '\n') i++; }
    else if (c === '"' && !field && !closed) quoted = true;
    else {
      if (closed || c === '"') throw Error('Invalid CSV quoting');
      field += c;
    }
  }
  if (quoted) throw Error('Unclosed CSV quote');
  if (field || row.length || closed) endRow();
  return rows;
}

const escapeCSV = value => /[",\r\n]/.test(value) ? '"' + value.replaceAll('"', '""') + '"' : value;
const numeric = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

async function prepareBatch({inputDirectory, labelFile}, io) {
  const [header, ...rows] = parseCSV(await io.read(labelFile,'text'));
  if (header?.length !== 2 || header[0] !== 'filename' || header[1] !== 'label') throw Error('Expected filename,label header');
  const labels = new Map(), names = new Set();
  for (const row of rows) {
    const [filename, value] = row, label = Number(value);
    if (row.length !== 2 || !filename || /[\/\\\0]/.test(filename) || !/\.(png|jpe?g)$/i.test(filename)) throw Error('Invalid image filename in label table');
    if (!/^[01]$/.test(value.trim())) throw Error('Expected label 0 (DN) or 1 (NDRD): ' + filename);
    const name = filename.replace(/\.(png|jpe?g)$/i, '');
    if (names.has(name.toLowerCase())) throw Error('Duplicate labeled sample: ' + filename);
    names.add(name.toLowerCase()); labels.set(name, {filename, label});
  }
  if (!labels.size) throw Error('At least one labeled sample is required');
  let raw;
  try {
    const manifest=JSON.parse(await io.read(await inputDirectory.getFileHandle('manifest.json'),'text'));
    if(manifest.format==='raw'){
      if(manifest.state!=='committed'||manifest.entries!=='entries.jsonl')throw Error('Invalid binary results manifest');
      raw=new Map();
      const text=(await io.read(await inputDirectory.getFileHandle(manifest.entries),'text')).trim();
      for(const line of text.split('\n')){const entry=JSON.parse(line);if(raw.has(entry.path)||entry.path!==entry.case_id+'.bin')throw Error('Duplicate/invalid tensor result');raw.set(entry.path,entry);}
    }
  } catch(error){if(error.name!=='NotFoundError')throw error;}
  const files = [];
  for await (const entry of inputDirectory.values()) if (entry.kind === 'file' && (raw?/\.bin$/i:/\.csv$/i).test(entry.name)) files.push(entry);
  files.sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
  if (files.length !== labels.size || raw&&raw.size!==files.length || files.some(entry => !labels.has(entry.name.slice(0,-4)))) throw Error('Labels and logits must contain the same samples');
  return {jobs:files.map(entry=>({entry,label:labels.get(entry.name.slice(0,-4)),spec:raw?.get(entry.name),raw:!!raw})),context:{},state:{}};
}

async function processSample({entry,label:{filename,label},spec,raw},context,io) {
  try {
    let values;
    if(raw){
      const file=await io.file(entry);
      if(!spec||spec.format!=='raw'||spec.dtype!=='float64'||spec.order!=='C'||spec.byte_order!=='little'||Number(spec.bytes)!==16||file.size!==16||spec.shape.reduce((a,b)=>a*b,1)!==2)throw Error('Expected 2 finite logits in a float64 tensor');
      const bytes=await io.read(file);
      if(spec.sha256&&await io.hash(bytes)!==spec.sha256)throw Error('Tensor SHA-256 mismatch');
      const view=new DataView(bytes);values=[view.getFloat64(0,true),view.getFloat64(8,true)];
    }else {
      const fields=parseCSV(await io.read(entry,'text')).flat();
      if(fields.length!==2||fields.some(value=>!numeric.test(value.trim())))throw Error('Expected 2 finite logits');
      values=fields.map(Number);
    }
    return io.compute(()=>{
      if(values.length!==2||values.some(value=>!Number.isFinite(value)))throw Error('Expected 2 finite logits');
      const [dn,ndrd]=values,prediction=Number(ndrd>dn);
      return {filename,label,prediction,matched:Number(prediction===label),score:ndrd-dn};
    });
  }catch(error){throw new Error(entry.name+': '+error.message,{cause:error});}
}

async function finishBatch(results,state,io) {
  const statistics=await io.compute(()=>{
    let correct=0,positives=0,truePositives=0,trueNegatives=0;
    for(const {label,prediction,matched}of results){correct+=matched;positives+=label;truePositives+=Number(label===1&&prediction===1);trueNegatives+=Number(label===0&&prediction===0);}
    const scores=results.slice().sort((a,b)=>a.score-b.score);let rankSum=0;
    for(let start=0;start<scores.length;){let end=start+1;while(end<scores.length&&scores[end].score===scores[start].score)end++;
      for(let i=start;i<end;i++)rankSum+=scores[i].label*(start+1+end)/2;start=end;}
    const negatives=results.length-positives;
    return {total:results.length,correct,accuracy:correct/results.length,specificity:negatives?trueNegatives/negatives:null,
      sensitivity:positives?truePositives/positives:null,auc:positives&&negatives?(rankSum-positives*(positives+1)/2)/(positives*negatives):null};
  });
  const predictionsFile=await io.write('predictions.csv','filename,label,prediction,correct\n'+results.map(({filename,label,prediction,matched})=>`${escapeCSV(filename)},${label},${prediction},${matched}\n`).join(''));
  return {predictionsFile,...statistics};
}
export const processing={prepareBatch,processSample,finishBatch};

export async function postprocess_batch(options) {
  const io={directory:options.outputDirectory,check:()=>{},file:async h=>h.kind==='file'?h.getFile():h,
    read:async(h,format)=>{const f=h.kind==='file'?await h.getFile():h;return format==='text'?f.text():f.arrayBuffer();},compute:f=>f(),
    hash:async b=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),v=>v.toString(16).padStart(2,'0')).join(''),
    async write(name,text){const handle=await options.outputDirectory.getFileHandle(name,{create:true}),writer=await handle.createWritable();
      try{await writer.write(text);await writer.close();return handle;}catch(error){await writer.abort().catch(()=>{});throw error;}}};
  const {jobs,context,state}=await prepareBatch(options,io),results=[];
  for(const job of jobs)results.push(await processSample(job,context,io));
  return finishBatch(results,state,io);
}
