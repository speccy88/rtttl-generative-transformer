// Read-only final A/B evidence aggregation, no model or music access.
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {schedule,expectedPairHeader,verifyConfirmationInputs,readPinnedPrivate} from './compare-v1-samplers.mjs';
import {verifyPairReceipt} from './v1-pair-evidence.mjs';
export async function aggregatePair(args){
 const [m,l,t]=await Promise.all([
  readPinnedPrivate(args['--manifest'],args['--manifest-sha256'],1024*1024),
  readPinnedPrivate(args['--attempts'],args['--attempts-sha256'],32*1024*1024),
  readPinnedPrivate(args['--terminal'],args['--terminal-sha256'],1024*1024)]);
 const h=JSON.parse(m);
 if(!['validation','confirmation'].includes(h.phase))throw Error('Explicit validation/final phase only');
 const expected=expectedPairHeader(h.phase,h.suite,h.sampler);
 const result=verifyPairReceipt({header:h,expected,rows:schedule(h.phase,h.suite,h.sampler),records:l.trimEnd().split('\n').map(JSON.parse),
  manifestSha:args['--manifest-sha256'],attemptsSha:args['--attempts-sha256'],terminal:JSON.parse(t),terminalSha:args['--terminal-sha256']});
 if(h.phase==='confirmation'){
  const prereq=await verifyConfirmationInputs(args,h,h.runner_source_commit);
  if(JSON.stringify(prereq)!==JSON.stringify(h.confirmation))throw Error('Final receipt prior-validation linkage mismatch');
 }else if(h.confirmation!==null)throw Error('Validation receipt claims confirmation');
 return {schema:'rtttl-v1-pair-guarded-evidence-v1',phase:h.phase,suite:h.suite,sampler:h.sampler,...result,actual_browser:false,rank_eligible:false,release_authorized:false};
}
async function main(){
 const argv=process.argv.slice(2),args={};
 const fields=['manifest','attempts','terminal','validation-manifest','validation-attempts','validation-terminal','confirmation-seal'].flatMap(k=>['--'+k,'--'+k+'-sha256']);
 for(let i=0;i<argv.length;i++){let k=argv[i];if(!fields.includes(k)||i+1>=argv.length||Object.hasOwn(args,k))throw Error('Invalid option');args[k]=argv[++i]}
 console.log(JSON.stringify(await aggregatePair(args),null,2));
}
if(process.argv[1]&&fileURLToPath(import.meta.url)===resolve(process.argv[1]))main().catch(()=>{console.error('Exact verified paired evidence unavailable');process.exitCode=2});
