// Experimental policy diagnostics; no RNG draws, no musical-quality claim.
export function probabilityMap(logits, ids, temperature=1) {
  if (!ids.length || !Number.isFinite(temperature) || temperature<=0 || ids.some(i=>!Number.isFinite(logits[i]))) return null;
  let peak=-Infinity;
  for(const id of ids) peak=Math.max(peak,logits[id]);
  const map=new Map(ids.map(id=>[id,Math.exp((logits[id]-peak)/temperature)]));
  const total=[...map.values()].reduce((a,b)=>a+b,0);
  for(const [id,p] of map) map.set(id,p/total);
  return map;
}
export function probabilityMass(map, ids) {
  return map ? ids.reduce((n,id)=>n+(map.get(id)??0),0):null;
}
const fields=['allowedMass','rawEos','guidedEos','hardFilteredEos','postPenaltyEos','truncatedEos','effectiveStopProbability','hardRemovedMass','penaltyDisplacedMass'];
export function createSamplingEvidence() {
  const sums=Object.fromEntries(fields.map(k=>[k,0])), counts=Object.fromEntries(fields.map(k=>[k,0]));
  let steps=0,eosEligible=0,topKRemoved=0,topPRemoved=0;
  return {
    observe(raw,grammar,guided,legal,penalized,distribution,eos,temp,boundary,stopPolicy) {
      steps++;
      const full=probabilityMap(raw,Array.from({length:raw.length},(_,i)=>i));
      const guide=probabilityMap(guided,grammar,temp);
      const hard=probabilityMap(guided,legal,temp);
      const final=probabilityMap(penalized,legal,temp);
      const values={allowedMass:probabilityMass(full,grammar)};
      if(boundary){
        values.rawEos=full?.get(eos)??null;
        values.guidedEos=guide?.get(eos)??null;
        values.hardFilteredEos=hard?.get(eos)??null;
        values.postPenaltyEos=final?.get(eos)??null;
        if(grammar.includes(eos)){
          eosEligible++;
          values.truncatedEos=distribution.entries.find(e=>e.id===eos)?.probability??0;
          values.effectiveStopProbability=stopPolicy==='pre-truncation'?values.postPenaltyEos:values.truncatedEos;
          if(!distribution.topKIds.includes(eos))topKRemoved++;
          else if(!distribution.entries.some(e=>e.id===eos))topPRemoved++;
        }
        values.hardRemovedMass=probabilityMass(guide,grammar.filter(id=>!legal.includes(id)));
        values.penaltyDisplacedMass=hard&&final?legal.reduce((n,id)=>n+Math.abs(hard.get(id)-final.get(id)),0)/2:null;
      }
      for(const [key,value] of Object.entries(values)) if(Number.isFinite(value)){sums[key]+=value;counts[key]++;}
    },
    finish(extra){return {version:1,steps,eosEligible,topKRemoved,topPRemoved,means:Object.fromEntries(fields.map(k=>[k,counts[k]?sums[k]/counts[k]:null])),counts,...extra};}
  };
}
// RTTTL durations are integer sixteenth-beat units, including dotted notes.
export const beatUnits=e=>64/e.duration*(e.dotted?1.5:1);
export function durationPlan(tokenizer, count) {
  const rows=[Array.from({length:16},(_,i)=>i===0?0:Infinity)];
  const durations=[...tokenizer.durationById.values()].map(beatUnits);
  for(let n=1;n<=count;n++){
    const row=Array(16).fill(Infinity);
    for(let i=0;i<16;i++) for(const d of durations) row[(i+d)%16]=Math.min(row[(i+d)%16],rows[n-1][i]+d);
    rows.push(row);
  }
  return rows;
}
export function loopDurationFilter(allowed,tokenizer,units,remaining,maxUnits,plan) {
  return allowed.filter(id=>{
    const next=units+beatUnits(tokenizer.durationById.get(id));
    const need=(16-next%16)%16;
    return next+plan[remaining][need]<=maxUnits;
  });
}
export function loopEvidence(events) {
  const units=events.reduce((sum,e)=>sum+beatUnits(e),0);
  const first=events[0]?.pitch,last=events.at(-1)?.pitch;
  return {beatAligned:units%16===0,beats:units/16,
    seamPitchDistance:first!==null&&first!==undefined&&last!==null&&last!==undefined?Math.abs(first-last):null,
    seamHasRest:first===null||last===null};
}
