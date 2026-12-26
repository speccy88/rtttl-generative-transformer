import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {expectedCompoundContract,validateCompoundContract,visibleCompoundWindow,validateCompoundRows,compoundConditionIds,appendCompoundEvent,createDormantCompoundAdapter} from './compound-browser-v2.js';
const contract=expectedCompoundContract(4,16);
function harness({coreRun,durationRun,timeout=1000}={}){
 const disposed=[], calls=[];
 const tensorFactory=(type,data,dims)=>({type,data,dims,dispose(){disposed.push(this);}});
 const tensor=(dims,fill=0)=>tensorFactory('float32',new Float32Array(dims.reduce((a,b)=>a*b,1)).fill(fill),dims);
 const output=feeds=>{
  const T=feeds.events.dims[1];
  return {stop_logits:tensor([1,T,2],.2),pitch_logits:tensor([1,T,49],.3),states:tensor([1,T,16],.4)};
 };
 const core={inputNames:['events','tempo','conditions'],outputNames:['stop_logits','pitch_logits','states'],run:async feeds=>{
  calls.push(['core',feeds]);return coreRun?coreRun(feeds,output,tensor):output(feeds);
 }};
 const duration={inputNames:['states','selected_pitch'],outputNames:['duration_logits'],run:async feeds=>{
  calls.push(['duration',feeds]);return durationRun?durationRun(feeds,tensor):{duration_logits:tensor([1,1,12],Number(feeds.selected_pitch.data[0]))};
 }};
 return {adapter:createDormantCompoundAdapter({fixtureOnly:true,contract,core,duration,tensorFactory,stepTimeoutMs:timeout}),disposed,calls,core,duration,tensorFactory};
}
const args={rows:[],bpm:120,chooseStop:()=>false,choosePitch:()=>17,chooseDuration:()=>5};
test('contract is exact and fixture-only; unknown model, fields and tensor roster rejected',()=>{
 assert.deepEqual(validateCompoundContract(contract),contract);
 const actual=JSON.parse(readFileSync(new URL('./compound-abi-fixture.json',import.meta.url),'utf8'));
 assert.deepEqual(validateCompoundContract(actual),actual);
 const wrong=structuredClone(contract);wrong.core.outputs[0].shape[2]=3;
 assert.throws(()=>validateCompoundContract(wrong),/mismatch/);
 const h=harness();
 assert.throws(()=>createDormantCompoundAdapter({fixtureOnly:false,contract,core:h.core,duration:h.duration,tensorFactory:h.tensorFactory}),/fixture-only/);
 assert.throws(()=>createDormantCompoundAdapter({fixtureOnly:true,contract,core:{...h.core,inputNames:['input_ids']},duration:h.duration,tensorFactory:h.tensorFactory}),/roster/);
});
test('reference window keeps BOS and last context-1 consumed rows, first sounding interval reset',()=>{
 let rows=[];
 for(const [p,d] of [[3,2],[48,5],[20,8],[48,3],[9,4]])rows=appendCompoundEvent(rows,p,d);
 assert.deepEqual(rows,[[3,95,2,32],[48,96,5,32],[20,64,8,32],[48,96,3,32],[9,36,4,32]]);
 const copy=structuredClone(rows);
 assert.deepEqual(visibleCompoundWindow(rows,4),[[49,97,12,33],[20,95,8,32],[48,96,3,32],[9,36,4,32]]);
 assert.deepEqual(visibleCompoundWindow(rows,3),[[49,97,12,33],[48,96,3,32],[9,95,4,32]]);
 assert.deepEqual(rows,copy);
 assert.throws(()=>validateCompoundRows([[49,97,12,33]]),/Invalid/);
 assert.throws(()=>validateCompoundRows([[3,94,2,32]]),/interval/);
 assert.deepEqual(compoundConditionIds({tonic:3,mode:1,meterNumerator:4,meterDenominator:4}),[3,1,4,3]);
 assert.throws(()=>compoundConditionIds({tonic:3,mode:1,meterNumerator:0,meterDenominator:4}),/Invalid/);
});
test('stop short-circuits conditional duration; continuation sends actual selected pitch and final state only',async()=>{
 const h=harness();
 const stop=await h.adapter.step({...args,chooseStop:()=>true});
 assert.equal(stop.stop,true);assert.equal(h.calls.length,1);assert.equal(h.disposed.length,6);
 let rows=appendCompoundEvent([],7,2);
 const out=await h.adapter.step({...args,rows,bpm:240,conditions:{tonic:3,mode:1,meterNumerator:4,meterDenominator:4}});
 assert.deepEqual([out.stop,out.pitch,out.duration],[false,17,5]);
 assert.deepEqual(h.calls[1][1].events.dims,[1,2,4]);
 assert.deepEqual([...h.calls[1][1].tempo.data],[1]);
 assert.deepEqual([...h.calls[1][1].conditions.data],[3n,1n,4n,3n]);
 assert.deepEqual(h.calls[2][1].states.dims,[1,1,16]);
 assert.deepEqual([...h.calls[2][1].selected_pitch.data],[17n]);
 assert.deepEqual([...out.durationLogits],Array(12).fill(17));
 assert.equal(h.disposed.length,15);
});
test('invalid source/decision/tensor shapes cannot advance or fall back',async()=>{
 const h=harness();
 await assert.rejects(h.adapter.step({...args,rows:[[17,4,5,32]]}),/interval/);
 assert.equal(h.calls.length,0);
 await assert.rejects(h.adapter.step({...args,choosePitch:()=>49}),/outside ABI/);
 assert.equal(h.calls.length,1);
 const invalid=harness({coreRun:(feeds,out)=>{const value=out(feeds);value.states.dims=[1,1,15];return value;}});
 await assert.rejects(invalid.adapter.step(args),/output tensor mismatch/);
 assert.equal(invalid.adapter.poisoned,true);
 await assert.rejects(invalid.adapter.step(args),/unavailable/);
 assert.equal(invalid.calls.length,1);
});
test('cancel or timeout poisons active adapter; late outputs and inputs disposed, no conditional step',async()=>{
 for(const cancel of [true,false]){
  let resolve,makeOutput;
  const h=harness({timeout:cancel?1000:10,coreRun:(feeds,output)=>new Promise(r=>{resolve=r;makeOutput=()=>output(feeds);})});
  const ctrl=new AbortController();
  const pending=h.adapter.step({...args,signal:ctrl.signal});
  await assert.rejects(h.adapter.step(args),/busy/);
  if(cancel)ctrl.abort();
  await assert.rejects(pending,cancel?/cancelled/:/deadline/);
  assert.equal(h.adapter.poisoned,true);
  assert.equal(h.calls.length,1);
  assert.equal(h.disposed.length,0); // provider still holds inputs
  resolve(makeOutput());
  await new Promise(r=>setTimeout(r,0));
  assert.equal(h.disposed.length,6);
  await assert.rejects(h.adapter.step(args),/unavailable/);
 }
});
test('pre-abort or invalid callback cancellation does not start a graph',async()=>{
 const h=harness(), controller=new AbortController();controller.abort();
 await assert.rejects(h.adapter.step({...args,signal:controller.signal}),/cancelled/);
 assert.equal(h.calls.length,0);
 const after=new AbortController();
 await assert.rejects(h.adapter.step({...args,signal:after.signal,chooseStop:()=>{after.abort();return false;}}),/cancelled/);
 assert.equal(h.calls.length,1);
});
