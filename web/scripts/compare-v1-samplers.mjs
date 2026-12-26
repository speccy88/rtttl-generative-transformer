// Exact A/B same-model JS sampler experiment. Actual execution explicitly
// local Node WASM only, never called browser/WebGPU, no music files/logits.
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { scheduleDigest,verifyPairReceipt,verifyFinalSeal } from './v1-pair-evidence.mjs';
import { readFile, lstat, realpath, mkdir, open } from 'node:fs/promises';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';
const root=resolve(dirname(fileURLToPath(import.meta.url)),'../..');
const sha=x=>createHash('sha256').update(x).digest('hex');
const PINS=JSON.parse(await readFile(join(root,'configs/v1_sampler_comparison.json'),'utf8'));
const base=JSON.parse(await readFile(join(root,'configs/v1-production-baseline.json'),'utf8'));
const manifest=base.manifest;
const PHASES={historical:[1000,1100],validation:[20000,20120],confirmation:[30000,31080]};
const GUIDES=['pop-hook','chiptune','cinematic','dance','lullaby',null];
const KEYS=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
const CONTROLS={grammar:{temperature:1,topK:0,topP:1,repetitionPenalty:1,maxPitchRun:0,maxMotifRepeats:0},
 fixed:{temperature:.8,topK:20,topP:.95,repetitionPenalty:1,maxPitchRun:0,maxMotifRepeats:0},
 guarded:{temperature:.8,topK:20,topP:.95,repetitionPenalty:1.2,maxPitchRun:4,maxMotifRepeats:3}};
const POLICY={stopPolicy:'truncated',penaltyPolicy:'multiplicative',endingPolicy:'natural'};
const EXPERIMENT={stopPolicy:'pre-truncation',penaltyPolicy:'additive',endingPolicy:'natural'};
export function schedule(phase,suite,sampler){
 if(!Object.hasOwn(PHASES,phase)||!['fixed','studio','shipped'].includes(suite)||!Object.hasOwn(CONTROLS,sampler)||phase==='historical'&&suite!=='fixed'||suite==='shipped'&&sampler!=='guarded')throw Error('Invalid frozen comparison scope');
 const [start,stop]=PHASES[phase],rows=[];
 for(let seed=start;seed<stop;seed++){
  const i=seed-start,block=Math.floor(i/6),guide=GUIDES[i%6];
  let options={numSongs:1,bpm:120,minEvents:16,maxEvents:64,profile:null,tonic:null,mode:null,...CONTROLS[sampler],repetitionWindow:16,maxMotifLength:16};
  if(suite==='studio')Object.assign(options,{bpm:[72,120,168][(block+i%6)%3],maxEvents:[24,48,72,96][(block+i%6)%4],profile:guide,tonic:guide?KEYS[(block*7+i%6)%12]:null,mode:guide?['major','natural-minor'][(block+i%6)%2]:null});
  if(suite==='shipped')Object.assign(options,{numSongs:4,bpm:null,profile:'mixed',minEvents:16,maxEvents:48,temperature:.85});
  rows.push({id:suite+':'+seed,seed,options});
 }
 return rows;
}
async function importPinned(checkout,arm,requireCommit=false){
 const dir=await realpath(checkout);
 if(!isAbsolute(checkout)||dir!==resolve(checkout))throw Error('Exact absolute source checkout required');
 if(requireCommit&&execFileSync('git',['rev-parse','HEAD'],{cwd:dir,encoding:'utf8'}).trim()!==PINS.source_pins[arm].commit)throw Error('Exact final source commit mismatch');
 for(const [name,expected] of Object.entries(PINS.source_pins[arm].files)){
  const path=join(dir,name);const st=await lstat(path);
  if(!st.isFile()||st.isSymbolicLink()||await realpath(path)!==path||sha(await readFile(path))!==expected)throw Error('Pinned sampler dependency mismatch: '+name);
 }
 return {sampler:await import(pathToFileURL(join(dir,'web/src/sampler.js')).href),
  parser:await import(pathToFileURL(join(dir,'web/src/rtttl.js')).href)};
}
function longest(values){let longest=0,run=0;for(let i=0;i<values.length;i++){run=i&&values[i]===values[i-1]?run+1:1;longest=Math.max(longest,run)}return longest}
export function scoreSymbolic(result,parser,minEvents){
 try{
  const song=parser.parseRtttl(result.rtttl),events=result.events,pitches=events.map(e=>e.pitch),pitched=pitches.filter(x=>x!==null);
  const keys=events.map(e=>JSON.stringify([e.pitch,e.duration,e.dotted]));
  const roundtrip=song.bpm===result.bpm&&JSON.stringify(song.events.map(({pitch,duration,dotted})=>({pitch,duration,dotted})))===JSON.stringify(events.map(({pitch,duration,dotted})=>({pitch,duration,dotted})));
  const counts=new Map();for(const k of keys)counts.set(k,(counts.get(k)||0)+1);
  let motif=0;for(let period=2;period<=Math.min(16,Math.floor(pitches.length/2));period++){let matched=0;for(let i=period;i<pitches.length;i++){matched=pitches[i]===pitches[i-period]?matched+1:0;const copies=Math.floor((matched+period)/period);if(copies>=2&&new Set(pitches.slice(i-period+1,i+1)).size>1)motif=Math.max(motif,copies)}}
  const flags=[];
  if(keys.length<minEvents)flags.push('too_short');
  if(!pitched.length)flags.push('all_rests');
  if(pitched.length>=8&&new Set(pitched).size===1)flags.push('single_pitch');
  if(keys.length>=8&&Math.max(...counts.values())/keys.length>=.9)flags.push('dominant_event_at_least_90pct');
  if(keys.length>=12&&[1,2,3,4].some(period=>keys.filter((k,i)=>k===keys[i%period]).length/keys.length>=.9))flags.push('short_repeated_motif');
  if(longest(pitches)>=8)flags.push('local_pitch_run_at_least_8');
  if(motif>=4)flags.push('repeated_pitch_motif_at_least_4');
  return {status:'measured',valid:roundtrip,degenerate:flags.length>0,degeneracy_flags:flags,forced_eos:result.forcedEos===true,event_count:events.length,
   longest_pitch_run:longest(pitches),repeated_motif_copies:motif,unique_pitches:new Set(pitched).size,rest_fraction:(events.length-pitched.length)/events.length,pitch_range:pitched.length?Math.max(...pitched)-Math.min(...pitched):0,
   // No match claims: common reference and own training membership separate.
   novelty_checked:false};
 }catch{return {status:'measured',valid:false,degenerate:null,forced_eos:typeof result?.forcedEos==='boolean'?result.forcedEos:null,novelty_checked:false}}
}
export async function executePair({rows,arms,modules,tokenizerData,infer,append,signal,deadlineMs=30000}){
 const counts=Object.fromEntries(arms.map(a=>[a,{attempted:0,measured:0,failed:0}]));
 for(const [i,entry] of rows.entries()){
  for(const arm of(i%2?[...arms].reverse():arms)){
   const module=modules[arm==='A'?'A':'B'];const tokenizer=new module.sampler.EventTokenizer(tokenizerData);
   const options={...entry.options,seed:entry.seed,...(arm==='B-policy'?EXPERIMENT:POLICY)};
   const p=module.sampler.validateOptions(options);
   for(let j=0;j<options.numSongs;j++){
    if(signal?.aborted)return {complete:false,counts};
    const start=performance.now(),seed=entry.seed+j;
    const id=entry.id+':'+j;
    await append({record_type:'attempt_intent',arm,id,seed,prompt_id:entry.id,generated_index:j,status:'reserved-not-observed'});
    if(signal?.aborted)return {complete:false,counts};
    let calls=0,result;
    try{
     const cancelled=()=>signal?.aborted||performance.now()-start>deadlineMs;
     const song=await module.sampler.generateSong({infer:async ids=>{if(cancelled())throw Error('deadline');calls++;return infer(ids)},tokenizer,options:p.options,settings:p.plan[j],seed,contextLength:manifest.contextLength,isCancelled:cancelled});
     result=scoreSymbolic(song,module.parser,options.minEvents);
    }catch{result={status:signal?.aborted?'cancelled':performance.now()-start>deadlineMs?'timeout':'infrastructure_failure',valid:null,degenerate:null,forced_eos:null,novelty_checked:false}}
    const row={record_type:'attempt_terminal',arm,id,seed,prompt_id:entry.id,generated_index:j,elapsed_ms:performance.now()-start,inference_calls:calls,...result};
    await append(row);counts[arm].attempted++;
    if(result.status==='measured'){counts[arm].measured++;if(!result.valid||result.degenerate||result.forced_eos)counts[arm].failed++}
    if(result.status!=='measured')return {complete:false,counts};
   }
  }
 }
 return {complete:true,counts};
}
function cleanRunner(){
 const st=execFileSync('git',['status','--porcelain','--untracked-files=no'],{cwd:root,encoding:'utf8'}).trim();
 const commit=execFileSync('git',['rev-parse','HEAD'],{cwd:root,encoding:'utf8'}).trim();
 if(st||!/^[a-f0-9]{40}$/.test(commit))throw Error('Freeze exact clean runner source');
 return commit;
}
export async function readPinnedPrivate(path,expected,maxBytes){
 if(typeof path!=='string'||!isAbsolute(path)||!/^[a-f0-9]{64}$/.test(expected||''))throw Error('Exact private receipt path and SHA required');
 const canonical=resolve(path),real=await realpath(path);if(real!==canonical)throw Error('Linked receipt rejected');
 const handle=await open(canonical,'r');
 try{
  const st=await handle.stat(),ls=await lstat(canonical);
  if(!st.isFile()||!ls.isFile()||ls.isSymbolicLink()||st.dev!==ls.dev||st.ino!==ls.ino||st.nlink!==1||st.size>maxBytes||st.mode&0o077||typeof process.getuid!=='function'||st.uid!==process.getuid())throw Error('Private owned receipt required');
  const bytes=await handle.readFile();
  if(bytes.length!==st.size||sha(bytes)!==expected)throw Error('Receipt bytes drift');
  return bytes.toString('utf8');
 }finally{await handle.close()}
}
export function expectedPairHeader(phase,suite,sampler){
 return {phase,suite,sampler,arms:['A','B'],source_pins:PINS.source_pins,modelSha256:manifest.modelSha256,tokenizerSha256:manifest.tokenizerSha256};
}
export async function verifyConfirmationInputs(args,header,runner){
 const [v,lines,guard,seal]=await Promise.all([
  readPinnedPrivate(args['--validation-manifest'],args['--validation-manifest-sha256'],1024*1024),
  readPinnedPrivate(args['--validation-attempts'],args['--validation-attempts-sha256'],32*1024*1024),
  readPinnedPrivate(args['--validation-terminal'],args['--validation-terminal-sha256'],1024*1024),
  readPinnedPrivate(args['--confirmation-seal'],args['--confirmation-seal-sha256'],1024*1024)]);
 const prereq=verifyPairReceipt({header:JSON.parse(v),expected:{phase:'validation',suite:header.suite,sampler:header.sampler,arms:['A','B'],source_pins:header.source_pins,modelSha256:header.modelSha256,tokenizerSha256:header.tokenizerSha256,runner_source_commit:runner},
  rows:schedule('validation',header.suite,header.sampler),records:lines.trimEnd().split('\n').map(x=>JSON.parse(x)),manifestSha:args['--validation-manifest-sha256'],attemptsSha:args['--validation-attempts-sha256'],terminal:JSON.parse(guard),terminalSha:args['--validation-terminal-sha256']});
 verifyFinalSeal(JSON.parse(seal),{runner_source_commit:runner,modelSha256:header.modelSha256,tokenizerSha256:header.tokenizerSha256,source_pins_sha256:sha(JSON.stringify(header.source_pins)),suite:header.suite,sampler:header.sampler,schedule_sha256:header.schedule_sha256,validation_manifest_sha256:prereq.manifest_sha256,validation_attempts_sha256:prereq.attempts_sha256,validation_terminal_sha256:prereq.terminal_sha256});
 return {...prereq,confirmation_seal_sha256:args['--confirmation-seal-sha256']};
}
async function main(){
 const argv=process.argv.slice(2),args={};for(let i=0;i<argv.length;i++){const k=argv[i];if(k==='--plan'||k==='--execute'||k==='--experimental-B-policy'){args[k]=true;continue}if(!['--phase','--suite','--sampler','--A-source','--B-source','--model','--output','--validation-manifest','--validation-manifest-sha256','--validation-attempts','--validation-attempts-sha256','--validation-terminal','--validation-terminal-sha256','--confirmation-seal','--confirmation-seal-sha256'].includes(k)||i+1===argv.length)throw Error('Invalid CLI option');args[k]=argv[++i]}
 if(!!args['--plan']===!!args['--execute'])throw Error('Select --plan or --execute');
 const phase=args['--phase'],suite=args['--suite'],sampler=args['--sampler'];
 const rows=schedule(phase,suite,sampler),arms=args['--experimental-B-policy']?['A','B','B-policy']:['A','B'];
 const header={schema:'rtttl-v1-js-sampler-pair-v1',phase,suite,sampler,arms,source_pins:PINS.source_pins,modelSha256:manifest.modelSha256,tokenizerSha256:manifest.tokenizerSha256,expected_attempts_per_arm:rows.reduce((s,r)=>s+r.options.numSongs,0),runtime:'Node onnxruntime-web WASM; not browser',requires_separate_novelty_proof:true,schedule_sha256:scheduleDigest(rows),known_training_membership:'unknown',novelty_scope:'unavailable',confirmation_seal_required:phase==='confirmation'};
 if(args['--plan']){console.log(JSON.stringify({...header,status:'plan-only'},null,2));return}
 const runner=cleanRunner();let confirmation=null;
 if(phase==='confirmation'){
  if(arms.length!==2)throw Error('Experimental B-policy excluded from confirmation');
  confirmation=await verifyConfirmationInputs(args,header,runner);
 }else if(Object.keys(args).some(k=>k.startsWith('--validation-')||k.startsWith('--confirmation-')))throw Error('Unexpected final receipt for development');

 const {['--A-source']:a,['--B-source']:b,['--model']:modelDir,['--output']:output}=args;
 if(!a||!b||!modelDir||!output)throw Error('Explicit exact local sources, model, new private output required');
 const target=resolve(output);if(target===root||target.startsWith(root+'/'))throw Error('Private output must be outside source');
 const modules={A:await importPinned(a,'A',phase==='confirmation'),B:await importPinned(b,'B',phase==='confirmation')};
 const modelRoot=await realpath(modelDir);if(modelRoot!==resolve(modelDir))throw Error('Model path must be canonical');
 const modelPath=join(modelRoot,'model.onnx'),vocabPath=join(modelRoot,'tokenizer.json');
 const [ms,vs]=await Promise.all([lstat(modelPath),lstat(vocabPath)]);
 if(!ms.isFile()||ms.isSymbolicLink()||ms.size!==manifest.modelBytes||!vs.isFile()||vs.isSymbolicLink()||vs.size>1048576)throw Error('Invalid pinned local artifact sizes');
 const bytes=await readFile(modelPath),vocab=await readFile(vocabPath);
 if(bytes.length!==manifest.modelBytes||sha(bytes)!==manifest.modelSha256||sha(vocab)!==manifest.tokenizerSha256)throw Error('Pinned V1 bytes mismatch');
 const tokenizerData=JSON.parse(vocab);
 const ort=await import('onnxruntime-web');ort.env.wasm.numThreads=1;
 const session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm']});
 const signal=new AbortController();const stop=()=>signal.abort();process.once('SIGINT',stop);process.once('SIGTERM',stop);
 await mkdir(target,{mode:0o700});const f=await open(join(target,'attempts.jsonl'),'wx',0o600);
 const receipt=await open(join(target,'manifest.json'),'wx',0o600);
 const intent=await open(join(target,'run-intent.json'),'wx',0o600);
 try{await intent.write(JSON.stringify({...header,runner_source_commit:runner,confirmation,status:'in_progress',actual_browser:false,device_guard_attested:false,release_authorized:false})+'\n');await intent.sync()}finally{await intent.close()}

 try{
  const result=await executePair({rows,arms,modules,tokenizerData,signal:signal.signal,
   infer:async ids=>{const tensor=new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),[1,ids.length]);let p;try{p=await session.run({input_ids:tensor});const v=p.logits;if(v.dims.at(-1)!==940)throw Error('Wrong logits');return Float32Array.from(v.data.subarray(v.data.length-940));}finally{tensor.dispose();if(p)Object.values(p).forEach(v=>v.dispose());}},
   append:async row=>{await f.write(JSON.stringify(row)+'\n');await f.sync();}});
  await receipt.write(JSON.stringify({...header,...result,runner_source_commit:runner,confirmation,attempts_sha256:sha(await readFile(join(target,'attempts.jsonl'))),status:result.complete?'complete':'incomplete',actual_browser:false,device_guard_attested:false,rank_eligible:false,release_authorized:false},null,2)+'\n');await receipt.sync();
  console.log(JSON.stringify({complete:result.complete,counts:result.counts}));
  if(!result.complete)process.exitCode=2;
 }finally{await f.close();await receipt.close();await session.release();process.off('SIGINT',stop);process.off('SIGTERM',stop)}
}
if(process.argv[1]&&fileURLToPath(import.meta.url)===resolve(process.argv[1]))main().catch(e=>{console.error(e.message);process.exitCode=1});
