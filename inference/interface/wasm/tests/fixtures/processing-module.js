export const processing={
  async prepareBatch({inputFile,count=8,fail=false,slow=false},io){
    const jobs=Array.from({length:count},(_,i)=>({i,inputFile,fail,slow}));
    return {jobs,context:{prefix:'sample-'},state:{count}};
  },
  initialize(context){return {...context,initialized:1,processed:0};},
  async processSample(job,context,io){
    if(job.slow)await new Promise(resolve=>setTimeout(resolve,50));
    io.check();if(job.fail&&job.i===1)throw Error('sample failed');
    const data=await io.read(job.inputFile);context.processed++;
    await io.write(context.prefix+job.i+'.bin',new Uint8Array(data));
    return {i:job.i,initialized:context.initialized,sha256:await io.hash(data)};
  },
  async dispose(context,io){await io.write('disposed-'+io.lane+'.txt',String(context.processed));},
  async finishBatch(results,state,io){
    await io.write('manifest.json',JSON.stringify({state:'committed',count:state.count,results}));
    return {results};
  },
};
