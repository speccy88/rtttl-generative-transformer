import test from 'node:test';
import assert from 'node:assert/strict';
import {createPitchAuditioner} from './audio.js';
test('single observed pitch audition schedules only a short mock oscillator and cancels safely',async()=>{
 const previous=globalThis.AudioContext;
 const nodes=[], ramps=[];
 let resumeResolve, delayed=false;
 globalThis.AudioContext=class {
  currentTime=5;destination={};
  resume(){return delayed?new Promise(resolve=>{resumeResolve=resolve}):Promise.resolve();}
  createOscillator(){const node={frequency:{},connect(){},disconnect(){},start(t){this.started=t},stop(t){this.stopped=t??true}};nodes.push(node);return node;}
  createGain(){return {gain:{setValueAtTime(...x){ramps.push(x)},linearRampToValueAtTime(...x){ramps.push(x)}},connect(){},disconnect(){}};}
  async close(){}
 };
 try{
  const player=createPitchAuditioner();
  await assert.rejects(player.play(109),/Invalid/);
  await player.play(69,.5);
  assert.equal(nodes.length,1);assert.equal(nodes[0].frequency.value,440);
  assert.equal(nodes[0].type,'sine');assert.equal(nodes[0].stopped-nodes[0].started,.25);
  assert.ok(ramps.every(([level])=>level>=0&&level<=.11));
  player.stop();assert.equal(nodes[0].stopped,true);
  delayed=true;const pending=player.play(48);player.stop();resumeResolve();await pending;
  assert.equal(nodes.length,1);
  await player.dispose();
 }finally{globalThis.AudioContext=previous;}
});
