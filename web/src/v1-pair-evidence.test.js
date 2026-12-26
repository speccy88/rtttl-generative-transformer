import test from 'node:test';
import assert from 'node:assert/strict';
import {schedule,scoreSymbolic,executePair,expectedPairHeader} from '../scripts/compare-v1-samplers.mjs';
import {verifyLedger,verifyPairReceipt,verifyFinalSeal,scheduleDigest,pairedClusterDelta} from '../scripts/v1-pair-evidence.mjs';
import {parseRtttl} from './rtttl.js';
const rows=schedule('validation','fixed','fixed').slice(0,2);
const source='Numeric:d=8,o=4,b=120:c,16p,e,g';
const mock={sampler:{EventTokenizer:class{},validateOptions:o=>({options:o,plan:[{}]}),generateSong:async({infer})=>{await infer([1]);return {...parseRtttl(source),rtttl:source,forcedEos:false}}},parser:{parseRtttl}};
test('exact paired ledger rejects missing or reordered attempts and raw fields',async()=>{
 const records=[];
 await executePair({rows,arms:['A','B'],modules:{A:mock,B:mock},tokenizerData:{},infer:async()=>[],append:async r=>records.push(r)});
 const result=verifyLedger(rows,records);
 assert.equal(result.counts.A.measured,2);assert.equal(result.counts.B.failed,2);assert.deepEqual(result.clusters,[0,0]);
 assert.throws(()=>verifyLedger(rows,records.slice(1)));
 assert.throws(()=>verifyLedger(rows,[...records,records[0]]));
 assert.throws(()=>verifyLedger(rows,[records[1],records[0],...records.slice(2)]));
 const bad=structuredClone(records);bad[1].rtttl=source;
 assert.throws(()=>verifyLedger(rows,bad),/scalar/);
 const unmeasured=structuredClone(records);unmeasured[1].status='timeout';
 assert.throws(()=>verifyLedger(rows,unmeasured),/Unmeasured/);
 assert.equal(pairedClusterDelta([1,1],100).mean,1);
});
test('independent guard and exact final seal fixture are mandatory',async()=>{
 const records=[];
 await executePair({rows,arms:['A','B'],modules:{A:mock,B:mock},tokenizerData:{},infer:async()=>[],append:async r=>records.push(r)});
 const expected=expectedPairHeader('validation','fixed','fixed');
 const header={...expected,schema:'rtttl-v1-js-sampler-pair-v1',status:'complete',complete:true,actual_browser:false,device_guard_attested:false,rank_eligible:false,release_authorized:false,known_training_membership:'unknown',novelty_scope:'unavailable',attempts_sha256:'2'.repeat(64),runner_source_commit:'a'.repeat(40),schedule_sha256:scheduleDigest(rows),expected_attempts_per_arm:2,runtime:'Node onnxruntime-web WASM; not browser',counts:verifyLedger(rows,records).counts};
 const terminal={status:'verified-owned-v1-pair-terminal',provisional_sha256:'1'.repeat(64),attempts_sha256:'2'.repeat(64),scope_absent:true,cgroup_absent:true,watchdog_breach:false,exit_status:0,global_swapout_delta:0,invocation_id:'a'.repeat(32),unit:'rtttl-v2-v1-pair-fixture.service'};
 const args={header,expected,rows,records,manifestSha:'1'.repeat(64),attemptsSha:'2'.repeat(64),terminal,terminalSha:'3'.repeat(64)};
 assert.equal(verifyPairReceipt(args).release_authorized,false);
 assert.throws(()=>verifyPairReceipt({...args,terminal:{...terminal,scope_absent:false}}));
 assert.throws(()=>verifyPairReceipt({...args,header:{...header,known_training_membership:'verified'}}));
 const seal={schema:'rtttl-v1-pair-confirmation-seal-v1',rule:'independent-review-validation-only-before-final',runner_source_commit:header.runner_source_commit,modelSha256:header.modelSha256,tokenizerSha256:header.tokenizerSha256,source_pins_sha256:'4'.repeat(64),suite:'fixed',sampler:'fixed',schedule_sha256:'5'.repeat(64),validation_manifest_sha256:'1'.repeat(64),validation_attempts_sha256:'2'.repeat(64),validation_terminal_sha256:'3'.repeat(64),known_training_membership:'unknown'};
 assert.equal(verifyFinalSeal(seal,{validation_attempts_sha256:'2'.repeat(64)}),true);
 assert.throws(()=>verifyFinalSeal(seal,{validation_attempts_sha256:'9'.repeat(64)}));
 assert.throws(()=>verifyFinalSeal({...seal,waive:true},{}));
});

test('actual private validation files and independently pinned final seal fixture',async()=>{
 const {mkdtemp,writeFile,rm}=await import('node:fs/promises');
 const {tmpdir}=await import('node:os');
 const {join}=await import('node:path');
 const {hashBytes}=await import('../scripts/v1-pair-evidence.mjs');
 const {verifyConfirmationInputs}=await import('../scripts/compare-v1-samplers.mjs');
 const dir=await mkdtemp(join(tmpdir(),'rtttl-private-test-'));
 try{
  const roster=schedule('validation','fixed','guarded'),records=[];
  const paired=await executePair({rows:roster,arms:['A','B'],modules:{A:mock,B:mock},tokenizerData:{},infer:async()=>[],append:async r=>records.push(r)});
  const ledger=records.map(r=>JSON.stringify(r)).join('\n')+'\n';
  const sha=hashBytes(ledger),runner='a'.repeat(40),expected=expectedPairHeader('validation','fixed','guarded');
  const header={...expected,schema:'rtttl-v1-js-sampler-pair-v1',status:'complete',...paired,actual_browser:false,device_guard_attested:false,rank_eligible:false,release_authorized:false,known_training_membership:'unknown',novelty_scope:'unavailable',attempts_sha256:sha,runner_source_commit:runner,schedule_sha256:scheduleDigest(roster),expected_attempts_per_arm:120,runtime:'Node onnxruntime-web WASM; not browser'};
  const manifest=JSON.stringify(header),manifestSha=hashBytes(manifest);
  const term=JSON.stringify({status:'verified-owned-v1-pair-terminal',provisional_sha256:manifestSha,attempts_sha256:sha,scope_absent:true,cgroup_absent:true,watchdog_breach:false,exit_status:0,global_swapout_delta:0,invocation_id:'a'.repeat(32),unit:'rtttl-v2-v1-pair-fixture.service'});
  const final={...expectedPairHeader('confirmation','fixed','guarded'),schedule_sha256:scheduleDigest(schedule('confirmation','fixed','guarded'))};
  const seal=JSON.stringify({schema:'rtttl-v1-pair-confirmation-seal-v1',rule:'independent-review-validation-only-before-final',runner_source_commit:runner,modelSha256:header.modelSha256,tokenizerSha256:header.tokenizerSha256,source_pins_sha256:hashBytes(JSON.stringify(header.source_pins)),suite:'fixed',sampler:'guarded',schedule_sha256:final.schedule_sha256,validation_manifest_sha256:manifestSha,validation_attempts_sha256:sha,validation_terminal_sha256:hashBytes(term),known_training_membership:'unknown'});
  const args={};
  for(const [key,text] of [['validation-manifest',manifest],['validation-attempts',ledger],['validation-terminal',term],['confirmation-seal',seal]]){
   const path=join(dir,key);await writeFile(path,text,{mode:0o600});args['--'+key]=path;args['--'+key+'-sha256']=hashBytes(text);
  }
  const proof=await verifyConfirmationInputs(args,final,runner);
  assert.equal(proof.counts.A.measured,120);assert.equal(proof.release_authorized,false);
  await assert.rejects(()=>verifyConfirmationInputs({...args,'--confirmation-seal-sha256':'0'.repeat(64)},final,runner));
  await assert.rejects(()=>verifyConfirmationInputs(args,final,'b'.repeat(40)));
 }finally{await rm(dir,{recursive:true,force:true})}
});
