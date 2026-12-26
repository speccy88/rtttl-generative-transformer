import test from 'node:test';
import assert from 'node:assert/strict';
import {schedule,scoreSymbolic,executePair} from '../scripts/compare-v1-samplers.mjs';
import {parseRtttl} from './rtttl.js';
test('frozen paired rosters and explicit shipped batch count',()=>{
 const h=schedule('historical','fixed','fixed');assert.equal(h.length,100);assert.equal(h[0].seed,1000);assert.equal(h[99].seed,1099);
 assert.equal(h[0].options.bpm,120);assert.equal(h[0].options.maxPitchRun,0);
 const s=schedule('confirmation','shipped','guarded');assert.equal(s.length,1080);assert.equal(s[0].options.numSongs,4);assert.equal(s[0].options.temperature,.85);assert.equal(s[0].options.maxEvents,48);
 assert.throws(()=>schedule('historical','shipped','guarded'));
 assert.throws(()=>schedule('validation','shipped','grammar'));
});
test('actual deterministic grading of original numeric exercises, no output music',()=>{
 const text='Numeric:d=8,o=4,b=120:c,c,c,c,c,c,c,c';
 const parsed=parseRtttl(text);
 const r=scoreSymbolic({...parsed,rtttl:text,forcedEos:false},{parseRtttl},8);
 assert.equal(r.valid,true);assert.equal(r.degenerate,true);
 assert.ok(r.degeneracy_flags.includes('single_pitch'));assert.equal(r.novelty_checked,false);
 assert.ok(!JSON.stringify(r).includes(text));assert.equal(r.longest_pitch_run,8);
});
test('paired coordinator preserves intent and terminal, no raw generated text',async()=>{
 const text='Numeric:d=16,o=4,b=120:c,16p,e,g';
 const song={...parseRtttl(text),rtttl:text,forcedEos:false};
 const mock={sampler:{EventTokenizer:class{},validateOptions:o=>({options:o,plan:[{}]}),generateSong:async({infer})=>{await infer([1]);return song}},parser:{parseRtttl}};
 const output=[];const rows=schedule('historical','fixed','fixed').slice(0,2);
 const r=await executePair({rows,arms:['A','B'],modules:{A:mock,B:mock},tokenizerData:{},infer:async()=>[1],append:async row=>output.push(row)});
 assert.equal(r.complete,true);assert.equal(output.length,8);assert.equal(r.counts.A.attempted,2);
 assert.deepEqual(output.filter(x=>x.record_type==='attempt_intent').map(x=>x.arm),['A','B','B','A']);
 assert(!JSON.stringify(output).includes(text));
 const fail=await executePair({rows,arms:['A','B'],modules:{A:mock,B:mock},tokenizerData:{},infer:async()=>{throw Error('fixture failure')},append:async()=>{}});
 assert.equal(fail.complete,false);assert.equal(fail.counts.A.attempted,1);assert.equal(fail.counts.A.measured,0);
});
