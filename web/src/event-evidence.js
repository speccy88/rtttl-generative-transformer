// Local transcription evidence. Values are model/grid support, not calibrated
// probability of correct transcription. Evidence is anchored to an event and
// the original excerpt-relative time; edited or retimed events lose it.
const support = x => Number.isFinite(x) && x >= 0 && x <= 1;
const midi = x => Number.isInteger(x) && x >= 21 && x <= 108;
const sameTime = (a,b) => Number.isFinite(a) && Math.abs(a-b) < 1e-8;
function anchored(row,event,start) {
  return row && row.midi===event.pitch && sameTime(row.start,start) && sameTime(row.duration,event.seconds)
    && (row.confidence===null || support(row.confidence)) && (row.onsetSupport===null || support(row.onsetSupport))
    && Array.isArray(row.alternatives) && row.alternatives.length<=4
    && row.alternatives.every(a=>a && midi(a.midi) && support(a.confidence) && support(a.onsetSupport))
    && new Set(row.alternatives.map(a=>a.midi)).size===row.alternatives.length;
}
export function normalizeEventEvidence(raw, song) {
  if (!raw || raw.version!==1 || !Array.isArray(raw.events) || raw.events.length!==song.events.length) return null;
  let start=0;
  const events=song.events.map((event,i)=>{
    const row=raw.events[i];
    const result=anchored(row,event,start) ? {midi:event.pitch,start,duration:event.seconds,
      confidence:event.pitch===null?null:row.confidence,onsetSupport:event.pitch===null?null:row.onsetSupport,
      alternatives:row.alternatives.map(a=>({midi:a.midi,confidence:a.confidence,onsetSupport:a.onsetSupport}))}:null;
    start+=event.seconds;
    return result;
  });
  return events.some(Boolean)?{version:1,events}:null;
}
export function preserveEventEvidence(raw,before,after) {
  const valid=normalizeEventEvidence(raw,before);
  if (!valid) return null;
  return normalizeEventEvidence({version:1,events:after.events.map((_,i)=>valid.events[i]??null)},after);
}
const names=['C','C sharp','D','D sharp','E','F','F sharp','G','G sharp','A','A sharp','B'];
export function describeEventEvidence(row) {
  if (!row) return '';
  const alternatives=row.alternatives.map(a=>`${names[a.midi%12]}${Math.floor(a.midi/12)-1} ${Math.round(a.confidence*100)}%`);
  return [row.confidence===null?'':`source pitch support ${Math.round(row.confidence*100)}%`,
    row.onsetSupport===null?'':`onset support ${Math.round(row.onsetSupport*100)}%`,
    alternatives.length?`detected source pitches: ${alternatives.join(', ')}`:'',
    'not calibrated accuracy'].filter(Boolean).join('; ');
}

// Keep existing score storage within its original read limit. Drop oldest
// optional evidence first, without mutating in-memory versions or scores.
export function boundedLibraryJson(payload, maxChars=5_000_000) {
  const songs=payload.songs.map(song=>({...song}));
  const copy={...payload,songs};
  let json=JSON.stringify(copy);
  for(const song of songs) {
    if(json.length<=maxChars) break;
    if(song.eventEvidence) { delete song.eventEvidence; json=JSON.stringify(copy); }
  }
  return json.length<=maxChars?json:null;
}

// Only a single observed pitch from the exact selected event can be auditioned.
// No sequence is inferred, octave-shifted or reconstructed.
export function auditionPitch(raw, song, selection, candidateMidi) {
  if (!selection || !Number.isInteger(selection.start) || selection.end!==selection.start+1) return null;
  const row=normalizeEventEvidence(raw,song)?.events[selection.start];
  return row?.alternatives.find(a=>a.midi===candidateMidi)?.midi ?? null;
}
