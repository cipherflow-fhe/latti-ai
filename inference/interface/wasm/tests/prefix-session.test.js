import test from 'node:test';
import assert from 'node:assert/strict';
import {openPrefixSession} from '../src/prefix-session.js';

async function fixture(adapter,action){
 const original=globalThis.navigator;
 Object.defineProperty(globalThis,'navigator',{configurable:true,value:{gpu:{requestAdapter:async()=>adapter}}});
 try{await action();}finally{Object.defineProperty(globalThis,'navigator',{configurable:true,value:original});}
}
const runtime=(options={})=>({env:{webgpu:{}},Tensor:class{constructor(type,data,dims){this.type=type;this.data=data;this.dims=dims;}dispose(){}},InferenceSession:{async create(_model,config){
 options.configs?.push(config);if(config.executionProviders[0]==='webgpu'&&options.failInit)throw Error('unsupported GPU');
 return {async run(){if(config.executionProviders[0]==='webgpu'&&options.failRun)throw Error('device lost');return {output:{data:[1],dispose(){}}};},async release(){options.released?.push(config.executionProviders[0]);}};
}}});

test('missing adapter uses one reusable CPU session',async()=>fixture(null,async()=>{
 const configs=[],ort=runtime({configs});const session=await openPrefixSession({model:new Uint8Array(),externalData:[],loadORT:async()=>ort});
 try{await session.run({});await session.run({});assert.equal(session.metrics.runs,2);assert.equal(configs.length,1);assert.equal(session.metrics.backend,'wasm');assert.match(session.metrics.fallbackReason,/No WebGPU/);}
 finally{await session.close();}
}));

test('GPU initialization failure falls back and releases on close',async()=>fixture({},async()=>{
 const configs=[],released=[],ort=runtime({configs,released,failInit:true});const session=await openPrefixSession({model:new Uint8Array(),externalData:[],loadORT:async()=>ort});
 try{await session.run({});assert.deepEqual(configs.map(c=>c.executionProviders[0]),['webgpu','wasm']);assert.equal(session.metrics.backend,'wasm');assert.match(session.metrics.fallbackReason,/initialization/);}
 finally{await session.close();}assert.deepEqual(released,['wasm']);
}));

test('GPU execution failure retries current sample once on CPU',async()=>fixture({},async()=>{
 const configs=[],released=[],ort=runtime({configs,released,failRun:true});const session=await openPrefixSession({model:new Uint8Array(),externalData:[],loadORT:async()=>ort});
 try{await session.run({});await session.run({});assert.equal(session.metrics.runs,2);assert.equal(session.metrics.sessionCreations,2);assert.equal(session.metrics.backend,'wasm');assert.match(session.metrics.fallbackReason,/execution/);assert.deepEqual(released,['webgpu']);}
 finally{await session.close();}
}));

test('float64 selects CPU and CPU errors propagate',async()=>fixture({},async()=>{
 const ort={env:{webgpu:{}},InferenceSession:{async create(){return {async run(){throw Error('invalid tensor');},async release(){}};}}};
 const session=await openPrefixSession({model:new Uint8Array(),externalData:[],loadORT:async()=>ort,hasFloat64:true});
 try{assert.match(session.metrics.fallbackReason,/float64/);await assert.rejects(session.run({}),/invalid tensor/);assert.equal(session.metrics.sessionCreations,1);}
 finally{await session.close();}
}));

test('fallback retains external weights and rewraps feeds for the CPU module',async()=>fixture({},async()=>{
 const weights=[{path:'weights.data',data:new Uint8Array([7])}],gpu=runtime({failRun:true}),cpu=runtime();
 const create=cpu.InferenceSession.create;
 cpu.InferenceSession.create=async(model,options)=>{
  assert.equal(model[0],3);assert.equal(options.externalData[0].data[0],7);
  const session=await create(model,options);
  session.run=async feeds=>{assert.ok(feeds.input instanceof cpu.Tensor);return {};};return session;
 };
 const session=await openPrefixSession({model:new Uint8Array([3]),externalData:weights,loadORT:async backend=>backend==='webgpu'?gpu:cpu});
 weights.length=0;
 try{await session.run({input:new gpu.Tensor('float32',new Float32Array([1]),[1])});assert.equal(session.metrics.backend,'wasm');}
 finally{await session.close();}
}));
