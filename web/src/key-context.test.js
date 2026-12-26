import test from 'node:test';
import assert from 'node:assert/strict';
import { planBatch, applyGuidance } from './profiles.js';
import { EventTokenizer, validateOptions, generateSong } from './sampler.js';
import { sourceKey, estimateSourceKey, editedKey } from './key-context.js';
const event = pitch => ({pitch,duration:8,dotted:false});
const source = {bpm:137,events:[62,65,69,62,64,67,70,69,62,62].map(event),keyContext:{tonic:'D',mode:'natural-minor',source:'declared'}};
test('100 deterministic seeds preserve explicit source key/tempo for all source operations; compose remains mixed',()=>{
  const roots=new Set();
  for(let seed=0;seed<100;seed++) {
    const compose=planBatch({seed,numSongs:12});
    assert.deepEqual(compose,planBatch({seed,numSongs:12}));
    assert.equal(new Set(compose.map(x=>x.tonic)).size,12);
    for (const x of compose) roots.add(x.tonic);
    for(const editMode of [undefined,'variation','repair']){
      const request={seed,numSongs:2,promptSong:source,profile:'mixed',tonic:'F#',mode:'major',
        ...(editMode?{editMode,selection:{start:1,end:3}}:{})};
      const {plan}=validateOptions(request);
      for(const row of plan) assert.deepEqual([row.tonic,row.mode,row.bpm,row.keySource,row.profile,row.restyleSource],['D','natural-minor',137,'declared',null,false]);
      assert.deepEqual(validateOptions({...request,restyleSource:true}).plan.map(x=>[x.tonic,x.mode,x.bpm]),[['F#','major',137],['F#','major',137]]);
    }
  }
  assert.equal(roots.size,12);
});
test('unguided compose and historical fake C metadata abstain',()=>{
  const row=planBatch({profile:'none',tonic:'C',mode:'major'})[0];
  assert.deepEqual([row.tonic,row.mode,row.keyGuidance,row.keySource],[null,null,false,'none']);
  assert.equal(sourceKey({settings:{profile:null,tonic:'C',mode:'major'}}),null);
  assert.equal(sourceKey({settings:{profile:'cinematic',tonic:'Bb',mode:'natural-minor'}}).tonic,'A#');
});
test('source-only estimate excludes selected pitches and abstains on weak evidence',()=>{
  assert.deepEqual(estimateSourceKey(source.events),{tonic:'D',mode:'natural-minor',source:'estimated'});
  const a=[...source.events.slice(0,4),event(61),event(72),...source.events.slice(4)];
  const b=[...a];b[4]=event(66);b[5]=event(68);
  assert.deepEqual(estimateSourceKey(a,{start:4,end:6}),estimateSourceKey(b,{start:4,end:6}));
  assert.equal(estimateSourceKey(source.events.slice(0,3)),null);
  assert.equal(estimateSourceKey(Array(12).fill(event(60))),null);
  assert.equal(estimateSourceKey(Array.from({length:12},(_,i)=>event(60+i))),null);
  assert.equal(validateOptions({promptSong:{...source,keyContext:{tonic:'C',mode:'major',source:'estimated'},events:source.events.slice(0,3)}}).plan[0].tonic,null);
});
test('key-only guide is soft, no profile/rhythm bias, unguided is unchanged',()=>{
  const tokenizer=new EventTokenizer(), logits=new Float32Array(tokenizer.vocabSize);
  const allowed=[tokenizer.tokenToId.get('<PITCH_62>'),tokenizer.tokenToId.get('<PITCH_63>'),tokenizer.restId];
  const guided=applyGuidance(logits,allowed,[],tokenizer,validateOptions({promptSong:source}).plan[0]);
  assert.ok(guided[allowed[0]]>0 && guided[allowed[1]]<0);
  assert.equal(guided[tokenizer.restId],0);
  assert.equal(applyGuidance(logits,allowed,[],tokenizer,planBatch({profile:'none'})[0]),logits);
});
test('manual transposition shifts metadata; arbitrary pitch edits invalidate it',()=>{
  const after={events:source.events.map(e=>({...e,pitch:e.pitch+2}))};
  assert.equal(editedKey(source,source,after).tonic,'E');
  after.events[2].pitch++;
  assert.equal(editedKey(source,source,after),null);
});
test('direct continuation cannot bypass source settings with raw compose plan',async()=>{
  const tokenizer=new EventTokenizer();
  const result=await generateSong({tokenizer,seed:7,settings:planBatch({profile:'cinematic'})[0],
    options:{...validateOptions({promptSong:source,minEvents:1,maxEvents:1}).options},
    infer:async()=>new Float32Array(tokenizer.vocabSize)});
  assert.equal(result.settings.tonic,'D');assert.equal(result.settings.bpm,137);
  assert.deepEqual(result.events.slice(0,source.events.length),source.events);
});

test('explicit key declaration is normalized and unknown overrides older guide metadata',async()=>{
 const {declareSourceKey}=await import('./key-context.js');
 assert.deepEqual(declareSourceKey('Bb','natural-minor'),{tonic:'A#',mode:'natural-minor',source:'declared'});
 assert.equal(sourceKey({keyContext:declareSourceKey('unknown','unknown'),settings:{profile:'cinematic',tonic:'C',mode:'major'}}),null);
 assert.throws(()=>declareSourceKey('unknown','major'),/both/);
 assert.throws(()=>declareSourceKey('C','unknown'),/both/);
});
