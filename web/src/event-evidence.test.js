import test from 'node:test';
import assert from 'node:assert/strict';
import { parseRtttl } from './rtttl.js';
import { normalizeEventEvidence,preserveEventEvidence,describeEventEvidence,boundedLibraryJson } from './event-evidence.js';
const source=parseRtttl('Synthetic:d=8,o=4,b=120:c,p,f#');
const raw={version:1,events:source.events.map((e,i)=>({midi:e.pitch,start:i*.25,duration:e.seconds,confidence:e.pitch===null?null:.6,onsetSupport:e.pitch===null?null:.5,alternatives:[{midi:48,confidence:.8,onsetSupport:.7}]}))};
test('exact anchored evidence survives local round trip, preserving original source MIDI octave',()=>{
 const valid=normalizeEventEvidence(JSON.parse(JSON.stringify(raw)),source);
 assert.deepEqual(valid,raw);
 assert.match(describeEventEvidence(valid.events[0]),/source pitch support 60%.*onset support 50%.*C3 80%.*not calibrated accuracy/);
 assert.doesNotMatch(describeEventEvidence(valid.events[1]),/source pitch support/);
});
test('continuation and same-time edits preserve only exact unchanged events',()=>{
 const extended=parseRtttl('Synthetic:d=8,o=4,b=120:c,p,f#,a');
 assert.deepEqual(preserveEventEvidence(raw,source,extended).events,[...raw.events,null]);
 const changed=parseRtttl('Synthetic:d=8,o=4,b=120:c,g,f#');
 assert.deepEqual(preserveEventEvidence(raw,source,changed).events,[raw.events[0],null,raw.events[2]]);
 const shifted=parseRtttl('Synthetic:d=8,o=4,b=120:4c,p,f#');
 assert.equal(preserveEventEvidence(raw,source,shifted),null);
 const retimed=parseRtttl('Synthetic:d=8,o=4,b=137:c,p,f#');
 assert.equal(preserveEventEvidence(raw,source,retimed),null);
 const transpose=parseRtttl('Synthetic:d=8,o=4,b=120:d,p,g#');
 assert.deepEqual(preserveEventEvidence(raw,source,transpose).events,[null,raw.events[1],null]);
});
test('malformed and stale per-event evidence never becomes a claim',()=>{
 const bad=structuredClone(raw);bad.events[0].confidence=2;bad.events[1].alternatives.push(bad.events[1].alternatives[0]);bad.events[2].start=.1;
 assert.equal(normalizeEventEvidence(bad,source),null);
 assert.equal(normalizeEventEvidence({version:99,events:raw.events},source),null);
 assert.equal(normalizeEventEvidence({version:1,events:raw.events.slice(1)},source),null);
});
test('local storage budget drops oldest optional evidence without changing kept score rows',()=>{
 const first={id:'a',rtttl:'A',eventEvidence:raw},second={id:'b',rtttl:'B',eventEvidence:raw};
 const payload={songs:[first,second]};
 const target=JSON.stringify({songs:[{id:'a',rtttl:'A'},second]}).length;
 const serialized=boundedLibraryJson(payload,target);
 assert.deepEqual(JSON.parse(serialized).songs,[{id:'a',rtttl:'A'},second]);
 assert.equal(first.eventEvidence,raw);
 assert.equal(boundedLibraryJson(payload,2),null);
});

test('audition only exact observed single pitch from a valid unchanged selected event',async()=>{
 const {auditionPitch}=await import('./event-evidence.js');
 assert.equal(auditionPitch(raw,source,{start:0,end:1},48),48);
 assert.equal(auditionPitch(raw,source,{start:0,end:1},60),null);
 assert.equal(auditionPitch(raw,source,{start:0,end:2},48),null);
 assert.equal(auditionPitch(raw,parseRtttl('Synthetic:d=8,o=4,b=120:d,p,f#'),{start:0,end:1},48),null);
});
