// Dormant numeric adapter for the reviewed compound Python export ABI.
// No fetching, session creation, playback, melody generation or release
// qualification here. The Studio model registry still refuses V2.
export const COMPOUND_ABI='rtttl-compound-graph-v2.0';
export const COMPOUND_BOS=Object.freeze([49,97,12,33]);
const DURATIONS=[1,2,4,8,16,32], METER_DENOMINATORS=[0,1,2,4,8,16,32];
const integer=(v,min,max)=>Number.isInteger(v)&&v>=min&&v<=max;
const field=(name,dtype,shape)=>({name,dtype,shape});
export function expectedCompoundContract(context,d) {
  if(!integer(context,2,1024)||!integer(d,16,1024))throw new Error('Compound model dimensions outside bounded reference adapter.');
  return {schema:COMPOUND_ABI,precision:'float32',opset:17,context_events:context,d_model:d,
    tokenizer:{version:2,schema:'rtttl-compound-event-v2.0',pitch_range:[60,107],pitch_rest:48,pitch_bos:49,pitch_pad:50,
      interval_range:[-47,47],interval_unknown:95,interval_rest:96,interval_bos:97,interval_pad:98,durations:[...DURATIONS],
      duration_bos:12,duration_pad:13,position_bins:32,position_unknown:32,position_bos:33,position_pad:34,bpm_range:[25,900],
      tempo_transform:'log2(bpm/120)',condition_sizes:[13,3,17,7],mode_codes:['major','natural-minor','unknown'],
      meter_denominators:[...METER_DENOMINATORS]},
    core:{file:'causal-state.onnx',inputs:[field('events','int64',['batch','events',4]),field('tempo','float32',['batch',1]),field('conditions','int64',['batch',4])],
      outputs:[field('stop_logits','float32',['batch','events',2]),field('pitch_logits','float32',['batch','events',49]),field('states','float32',['batch','events',d])]},
    duration:{file:'conditional-duration.onnx',inputs:[field('states','float32',['batch','events',d]),field('selected_pitch','int64',['batch','events'])],
      outputs:[field('duration_logits','float32',['batch','events',12])]},
    constraints:{batch_min:1,event_min:1,event_max:context,selected_pitch_min:0,selected_pitch_max:48},
    parity_tolerance:{atol:2e-5,rtol:2e-4},cache_layout:'none; complete reference causal window, no claimed incremental KV cache'};
}
function exact(a,b) {
  if(a===b)return true;
  if(!a||!b||typeof a!=='object'||typeof b!=='object'||Array.isArray(a)!==Array.isArray(b))return false;
  const keys=Object.keys(b);
  return Object.keys(a).length===keys.length&&keys.every(k=>Object.hasOwn(a,k)&&exact(a[k],b[k]));
}
export function validateCompoundContract(contract) {
  const expected=expectedCompoundContract(contract?.context_events,contract?.d_model);
  if(!exact(contract,expected))throw new Error('Compound graph contract mismatch.');
  return expected;
}
export function validateCompoundRows(rows) {
  if(!Array.isArray(rows)||rows.length>1024)throw new Error('Compound consumed-event allocation bound.');
  let previous=null;
  return rows.map(row=>{
    if(!Array.isArray(row)||row.length!==4)throw new Error('Compound consumed row shape mismatch.');
    const [p,i,d,r]=row;
    if(!integer(p,0,48)||!integer(d,0,11)||!integer(r,0,32))throw new Error('Invalid consumed compound row.');
    const interval=p===48?96:previous===null?95:p-previous+47;
    if(i!==interval)throw new Error('Inconsistent consumed-event interval.');
    if(p!==48)previous=p;
    return [...row];
  });
}
export function visibleCompoundWindow(rows,context) {
  if(!integer(context,2,1024))throw new Error('Invalid compound context length.');
  const visible=validateCompoundRows(rows).slice(-(context-1));
  const first=visible.find(row=>row[0]!==48);
  if(first)first[1]=95;
  return [[...COMPOUND_BOS],...visible];
}
export function compoundConditionIds(conditions={tonic:12,mode:2,meterNumerator:0,meterDenominator:0}) {
  const {tonic,mode,meterNumerator:n,meterDenominator:d}=conditions;
  if(!integer(tonic,0,12)||!integer(mode,0,2)||!integer(n,0,16)||!METER_DENOMINATORS.includes(d)||(n===0)!==(d===0))throw new Error('Invalid explicit compound conditions.');
  return [tonic,mode,n,METER_DENOMINATORS.indexOf(d)];
}
export function appendCompoundEvent(rows,pitch,duration) {
  const current=validateCompoundRows(rows);
  if(current.length>=1024||!integer(pitch,0,48)||!integer(duration,0,11))throw new Error('Compound candidate outside event bounds.');
  const previous=current.findLast(row=>row[0]!==48)?.[0];
  const row=[pitch,pitch===48?96:previous===undefined?95:pitch-previous+47,duration,32];
  return [...current,row];
}
const names=(session,definition)=>{
  if(!session||typeof session.run!=='function'||!exact(session.inputNames,definition.inputs.map(x=>x.name))
    ||!exact(session.outputNames,definition.outputs.map(x=>x.name)))throw new Error('Compound session I/O roster mismatch.');
};
function tensorValues(output,shape) {
  if(!output||output.type!=='float32'||!exact(output.dims,shape)||!(output.data instanceof Float32Array)||
    output.data.length!==shape.reduce((a,b)=>a*b,1)||!output.data.every(Number.isFinite))throw new Error('Compound graph output tensor mismatch.');
  return output.data;
}
const dispose=value=>{try{value?.dispose?.();}catch{}};
const abortError=()=>new Error('Compound reference step cancelled.');
// A timed-out or cancelled in-flight session is permanently poisoned. Inputs
// and outputs are disposed only after its underlying run settles, not while
// a provider may still use them. No provider/model fallback is attempted.
export function createDormantCompoundAdapter({fixtureOnly,contract,core,duration,tensorFactory,stepTimeoutMs=45000}) {
  if(fixtureOnly!==true)throw new Error('Compound browser adapter is fixture-only and not qualified.');
  const c=validateCompoundContract(contract);
  names(core,c.core);names(duration,c.duration);
  if(typeof tensorFactory!=='function'||!integer(stepTimeoutMs,1,45000))throw new Error('Invalid bounded compound tensor adapter.');
  let busy=false,poisoned=false;
  const checked=signal=>{if(signal?.aborted)throw abortError();};
  async function run(session,feeds,signal,read) {
    const inputs=Object.values(feeds);
    try{checked(signal);}catch(error){inputs.forEach(dispose);throw error;}
    let timer,listener;
    let operation;
    try{
      operation=Promise.resolve(session.run(feeds)).then(result=>{
        try{
          if(poisoned||signal?.aborted)throw abortError();
          return read(result);
        }finally{if(result&&typeof result==='object')Object.values(result).forEach(dispose);}
      }).catch(error=>{poisoned=true;throw error;}).finally(()=>inputs.forEach(dispose));
    }catch(error){poisoned=true;inputs.forEach(dispose);throw error;}
    const deadline=new Promise((_,reject)=>{
      timer=setTimeout(()=>{poisoned=true;reject(new Error('Compound reference graph exceeded its deadline.'));},stepTimeoutMs);
      if(signal){listener=()=>{poisoned=true;reject(abortError());};signal.addEventListener('abort',listener,{once:true});if(signal.aborted)listener();}
    });
    return Promise.race([operation,deadline]).finally(()=>{clearTimeout(timer);if(listener)signal.removeEventListener('abort',listener);});
  }
  function makeFeeds(spec){
    const feeds={};
    try{
      for(const [name,type,data,dims] of spec){
        const tensor=tensorFactory(type,data,dims);feeds[name]=tensor;
        if(!tensor||tensor.type!==type||!exact(tensor.dims,dims)||tensor.data!==data)throw new Error('Compound input tensor factory mismatch.');
      }
      return feeds;
    }
    catch(error){Object.values(feeds).forEach(dispose);throw error;}
  }
  async function step({rows,bpm,conditions,chooseStop,choosePitch,chooseDuration,signal}) {
    if(poisoned||busy)throw new Error('Compound reference adapter unavailable or busy.');
    if(!integer(bpm,25,900)||typeof chooseStop!=='function'||typeof choosePitch!=='function'||typeof chooseDuration!=='function')throw new Error('Invalid compound step inputs.');
    const window=visibleCompoundWindow(rows,c.context_events),T=window.length,D=c.d_model;
    const cond=compoundConditionIds(conditions);
    checked(signal);busy=true;
    try{
      const feeds=makeFeeds([
        ['events','int64',BigInt64Array.from(window.flat(),BigInt),[1,T,4]],
        ['tempo','float32',Float32Array.of(Math.log2(bpm/120)),[1,1]],
        ['conditions','int64',BigInt64Array.from(cond,BigInt),[1,4]]
      ]);
      const out=await run(core,feeds,signal,result=>{
        if(!exact(Object.keys(result).sort(),['pitch_logits','states','stop_logits']))throw new Error('Compound causal output roster mismatch.');
        return {stop:tensorValues(result.stop_logits,[1,T,2]).slice(-2),
          pitch:tensorValues(result.pitch_logits,[1,T,49]).slice(-49),
          state:tensorValues(result.states,[1,T,D]).slice(-D)};
      });
      checked(signal);
      const stop=chooseStop(out.stop.slice());
      if(stop!==true&&stop!==false)throw new Error('Compound stop decision must be boolean.');
      checked(signal);
      if(stop)return {stop:true,stopLogits:out.stop};
      const pitch=choosePitch(out.pitch.slice());
      if(!integer(pitch,0,48))throw new Error('Compound selected pitch outside ABI.');
      checked(signal);
      const dur=await run(duration,makeFeeds([
        ['states','float32',out.state,[1,1,D]],['selected_pitch','int64',BigInt64Array.of(BigInt(pitch)),[1,1]]
      ]),signal,result=>{
        if(!exact(Object.keys(result),['duration_logits']))throw new Error('Compound duration output roster mismatch.');
        return tensorValues(result.duration_logits,[1,1,12]).slice();
      });
      checked(signal);
      const selectedDuration=chooseDuration(dur.slice());
      checked(signal);
      if(!integer(selectedDuration,0,11))throw new Error('Compound selected duration outside ABI.');
      return {stop:false,pitch,duration:selectedDuration,stopLogits:out.stop,pitchLogits:out.pitch,durationLogits:dur};
    }finally{busy=false;}
  }
  return Object.freeze({step,get poisoned(){return poisoned;},fixtureOnly:true,browserAdmitted:false});
}
