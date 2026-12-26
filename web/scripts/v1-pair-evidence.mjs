// Private A/B exact scalar receipt validation; no model, notes or inference.
import { createHash } from 'node:crypto';
export const hashBytes=value=>createHash('sha256').update(value).digest('hex');
const sha=v=>typeof v==='string'&&/^[a-f0-9]{64}$/.test(v);
const commit=v=>typeof v==='string'&&/^[a-f0-9]{40}$/.test(v);
const exact=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const bool=v=>typeof v==='boolean';
const nonnegative=v=>typeof v==='number'&&Number.isFinite(v)&&v>=0;
const integer=v=>Number.isSafeInteger(v)&&v>=0;
export const scheduleDigest=rows=>hashBytes(JSON.stringify(rows));
const fail=r=>!r.valid||r.degenerate||r.forced_eos;
function sameKeys(obj,keys){return obj&&typeof obj==='object'&&!Array.isArray(obj)&&exact(Object.keys(obj).sort(),[...keys].sort())}
export function verifyLedger(rows,records){
 if(!Array.isArray(records)||!rows.length)throw Error('Missing pair ledger');
 const counts={A:{attempted:0,measured:0,failed:0},B:{attempted:0,measured:0,failed:0}},clusters=[];
 let n=0;
 for(const [i,entry] of rows.entries()){
  const cluster={A:0,B:0};
  for(const arm of(i%2?['B','A']:['A','B']))for(let j=0;j<entry.options.numSongs;j++){
   const id=entry.id+':'+j,seed=entry.seed+j;
   const intent=records[n++],terminal=records[n++];
   const common={arm,id,seed,prompt_id:entry.id,generated_index:j};
   if(!sameKeys(intent,['record_type','arm','id','seed','prompt_id','generated_index','status'])||intent.record_type!=='attempt_intent'||intent.status!=='reserved-not-observed'||Object.entries(common).some(([k,v])=>intent[k]!==v))throw Error('Missing/duplicate/out-of-order attempt intent');
   if(!terminal||terminal.record_type!=='attempt_terminal'||Object.entries(common).some(([k,v])=>terminal[k]!==v)||terminal.status!=='measured'||!bool(terminal.valid)||!nonnegative(terminal.elapsed_ms)||!integer(terminal.inference_calls)||terminal.novelty_checked!==false)throw Error('Unmeasured or invalid terminal');
   const mandatory=['record_type','arm','id','seed','prompt_id','generated_index','elapsed_ms','inference_calls','status','valid','degenerate','forced_eos','novelty_checked'];
   if(terminal.valid||Object.hasOwn(terminal,"event_count")){
    if(!sameKeys(terminal,[...mandatory,'degeneracy_flags','event_count','longest_pitch_run','repeated_motif_copies','unique_pitches','rest_fraction','pitch_range'])||!bool(terminal.degenerate)||!bool(terminal.forced_eos)||!Array.isArray(terminal.degeneracy_flags)||!terminal.degeneracy_flags.every(x=>['too_short','all_rests','single_pitch','dominant_event_at_least_90pct','short_repeated_motif','local_pitch_run_at_least_8','repeated_pitch_motif_at_least_4'].includes(x))||new Set(terminal.degeneracy_flags).size!==terminal.degeneracy_flags.length||terminal.degenerate!==(terminal.degeneracy_flags.length>0)||!['event_count','longest_pitch_run','repeated_motif_copies','unique_pitches','pitch_range'].every(k=>integer(terminal[k]))||terminal.event_count<1||terminal.longest_pitch_run>terminal.event_count||terminal.unique_pitches>terminal.event_count||terminal.pitch_range>47||!nonnegative(terminal.rest_fraction)||terminal.rest_fraction>1)throw Error('Invalid scalar terminal fields');
   }else if(!sameKeys(terminal,mandatory)||terminal.degenerate!==null||!(bool(terminal.forced_eos)||terminal.forced_eos===null))throw Error('Invalid measured failure terminal');
   counts[arm].attempted++;counts[arm].measured++;
   if(fail(terminal)){counts[arm].failed++;cluster[arm]++}
  }
  clusters.push((cluster.B-cluster.A)/entry.options.numSongs);
 }
 if(n!==records.length)throw Error('Extra attempt records');
 return {counts,clusters};
}
export function pairedClusterDelta(values,replicates=10000){
 if(!values.length||!values.every(v=>Number.isFinite(v)&&v>=-1&&v<=1)||!Number.isSafeInteger(replicates)||replicates<100||replicates>10000)throw Error('Invalid paired cluster roster');
 let state=7262026;const next=()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296};
 const means=[];const n=values.length;
 for(let k=0;k<replicates;k++){let total=0;for(let i=0;i<n;i++)total+=values[Math.floor(next()*n)];means.push(total/n)}
 means.sort((a,b)=>a-b);
 return {paired_clusters:n,mean:values.reduce((a,b)=>a+b,0)/n,lower95:means[Math.floor(.025*(replicates-1))],upper95:means[Math.ceil(.975*(replicates-1))],replicates,method:'paired prompt/batch cluster bootstrap; descriptive, no independent-song or training-seed claim'};
}
export function verifyPairReceipt({header,expected,rows,records,manifestSha,attemptsSha,terminal,terminalSha}){
 if(!sha(manifestSha)||!sha(attemptsSha)||!sha(terminalSha)||!header||header.schema!=='rtttl-v1-js-sampler-pair-v1'||header.status!=='complete'||header.complete!==true||header.actual_browser!==false||header.device_guard_attested!==false||header.rank_eligible!==false||header.release_authorized!==false||header.known_training_membership!=='unknown'||header.novelty_scope!=='unavailable'||header.attempts_sha256!==attemptsSha||!commit(header.runner_source_commit))throw Error('Exact complete provisional pair receipt unavailable');
 for(const [key,value] of Object.entries(expected))if(!exact(header[key],value))throw Error('Pair identity mismatch: '+key);
 if(header.schedule_sha256!==scheduleDigest(rows)||header.expected_attempts_per_arm!==rows.reduce((n,r)=>n+r.options.numSongs,0)||header.runtime!=='Node onnxruntime-web WASM; not browser')throw Error('Pair roster/runtime mismatch');
 const m=verifyLedger(rows,records);
 if(!exact(m.counts,header.counts))throw Error('Pair aggregate count mismatch');
 if(!terminal||terminal.status!=='verified-owned-v1-pair-terminal'||terminal.provisional_sha256!==manifestSha||terminal.attempts_sha256!==attemptsSha||terminal.scope_absent!==true||terminal.cgroup_absent!==true||terminal.watchdog_breach!==false||terminal.exit_status!==0||terminal.global_swapout_delta!==0||typeof terminal.invocation_id!=='string'||!/^[a-f0-9]{32}$/.test(terminal.invocation_id)||typeof terminal.unit!=='string'||!/^rtttl-v2-v1-pair-[a-z0-9-]+\.service$/.test(terminal.unit))throw Error('Independent actual pair terminal proof missing');
 return {counts:m.counts,paired_delta:pairedClusterDelta(m.clusters),manifest_sha256:manifestSha,attempts_sha256:attemptsSha,terminal_sha256:terminalSha,known_training_membership:'unknown',novelty_scope:'unavailable',release_authorized:false};
}
export function verifyFinalSeal(seal,expected){
 const keys=['schema','rule','runner_source_commit','modelSha256','tokenizerSha256','source_pins_sha256','suite','sampler','schedule_sha256','validation_manifest_sha256','validation_attempts_sha256','validation_terminal_sha256','known_training_membership'];
 if(!sameKeys(seal,keys)||seal.schema!=='rtttl-v1-pair-confirmation-seal-v1'||seal.rule!=='independent-review-validation-only-before-final'||seal.known_training_membership!=='unknown')throw Error('Independent pre-final A/B seal unavailable');
 for(const [k,v] of Object.entries(expected))if(!exact(seal[k],v))throw Error('Final A/B seal identity mismatch: '+k);
 return true;
}
