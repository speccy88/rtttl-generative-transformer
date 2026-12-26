import test from 'node:test';
import assert from 'node:assert/strict';
import {EventTokenizer,generateSong,validateOptions,samplingDistribution,repetitionFilter} from './sampler.js';
import {probabilityMap,probabilityMass,loopEvidence} from './sampling-evidence.js';
const tok=new EventTokenizer();
const pitch=tok.tokenToId.get('<PITCH_63>'),dur=tok.tokenToId.get('<DUR_8_plain>');
const infer=async ids=>{
 const values=new Float32Array(tok.vocabSize).fill(-20);
 if((ids.length-2)%2===0){values[pitch]=3;values[tok.eosId]=2.8;}
 else values[dur]=3;
 return values;
};
const options=(extra={})=>validateOptions({profile:'none',bpm:113,minEvents:1,maxEvents:8,numSongs:1,topK:1,topP:1,...extra});
test('diagnostics distinguish allowed mass and probability truncation without altering default sample',async()=>{
 const {options:config,plan}=options({repetitionPenalty:1,maxPitchRun:0,maxMotifRepeats:0});
 const song=await generateSong({tokenizer:tok,options:config,settings:plan[0],seed:2,infer});
 const e=song.samplingDiagnostics;
 assert.equal(e.endingReason,'length-limit');assert.ok(e.topKRemoved>0);
 assert.ok(e.means.allowedMass>0&&e.means.allowedMass<=1.00000000001);
 assert.ok(e.means.postPenaltyEos>0);
 assert.ok(e.means.effectiveStopProbability>=0);
 const explicit=await generateSong({tokenizer:tok,options:{...config,endingPolicy:'natural',stopPolicy:'truncated',penaltyPolicy:'multiplicative'},settings:plan[0],seed:2,infer});
 assert.deepEqual(explicit.events,song.events);
});
test('pretruncation stop keeps genuine EOS probability even when topK would remove it',async()=>{
 const {options:config,plan}=options({stopPolicy:'pre-truncation',repetitionPenalty:1,maxPitchRun:0,maxMotifRepeats:0});
 let sampled=0;
 for(let seed=0;seed<100;seed++){
   const result=await generateSong({tokenizer:tok,options:config,settings:plan[0],seed,infer});
   if(result.samplingDiagnostics.endingReason==='sampled-eos')sampled++;
   assert.ok(result.samplingDiagnostics.means.effectiveStopProbability>0);
 }
 assert.ok(sampled>50);
});
test('additive penalty is invariant to a constant logit offset and caps remain independent',()=>{
 const ids=[pitch,tok.eosId], history=[pitch,pitch,pitch,pitch];
 const config={repetitionPenalty:1.2,repetitionWindow:16,maxPitchRun:0,maxMotifRepeats:0,penaltyPolicy:'additive'};
 const a=new Float32Array(tok.vocabSize).fill(2),b=new Float32Array(tok.vocabSize).fill(12);
 const one=repetitionFilter(a,ids,history,config),two=repetitionFilter(b,ids,history,config);
 assert.ok(Math.abs(probabilityMap(one.logits,ids).get(pitch)-probabilityMap(two.logits,ids).get(pitch))<1e-6);
 assert.deepEqual(repetitionFilter(a,ids,history,{...config,maxPitchRun:4}).allowed,[tok.eosId]);
});
test('intentional exact and loop lengths separated from natural forced stop; loop beat alignment exact over 100 seeds',async()=>{
 for(let seed=0;seed<100;seed++){
   const {options:config,plan}=options({endingPolicy:'loop',maxEvents:1+seed%12,topK:5});
   const result=await generateSong({tokenizer:tok,options:config,settings:plan[0],seed,infer});
   assert.equal(result.events.length,config.maxEvents);
   assert.equal(result.samplingDiagnostics.endingReason,'intentional-loop');assert.equal(result.samplingDiagnostics.loop.beatAligned,true);
   assert.deepEqual(result.samplingDiagnostics.loop,loopEvidence(result.events));
 }
 const {options:config,plan}=options({endingPolicy:'fixed',maxEvents:3});
 const result=await generateSong({tokenizer:tok,options:config,settings:plan[0],seed:4,infer});
 assert.equal(result.events.length,3);assert.equal(result.samplingDiagnostics.endingReason,'requested-length');
 assert.throws(()=>options({endingPolicy:'loop',promptSong:{bpm:120,events:[{pitch:60,duration:8,dotted:false}]}}),/new composition/);
});
test('top-k and top-p removal are independently observable, probability mass normalized',()=>{
 const logits=[0,1,3], ids=[0,1,2];
 assert.ok(Math.abs(probabilityMass(probabilityMap(logits,ids),ids)-1)<1e-12);
 assert.deepEqual(samplingDistribution(logits,ids,{topK:2,topP:1,temperature:1}).topKIds,[2,1]);
 const d=samplingDistribution(logits,ids,{topK:0,topP:.7,temperature:1});
 assert.deepEqual(d.topKIds,[2,1,0]);assert.deepEqual(d.entries.map(e=>e.id),[2]);
});

test('experimental fixed and loop duration budgets preserve playable 300-second limit under extreme logits',async()=>{
 for(const endingPolicy of ['fixed','loop']){
  const {options:config,plan}=options({bpm:25,endingPolicy,maxEvents:256});
  const result=await generateSong({tokenizer:tok,options:config,settings:plan[0],seed:5,
    infer:async ids=>{const logits=new Float32Array(tok.vocabSize).fill(-20);logits[pitch]=5;logits[tok.tokenToId.get('<DUR_1_dot>')]=6;return logits;}});
  assert.equal(result.events.length,256);
  const e=loopEvidence(result.events);
  assert.ok(e.beats*60/25<=300);
  if(endingPolicy==='loop')assert.equal(e.beatAligned,true);
 }
});
