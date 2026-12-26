// Key context is metadata and soft sampling guidance, not a claim of harmonic
// correctness. Estimates are deliberately conservative and never use edited notes.
import { PITCH_CLASSES, SCALES, PROFILES, normalizeTonic } from './profiles.js';
const SOURCES = new Set(['declared', 'explicit-control', 'guide-target', 'estimated']);
function context(tonic, mode, source) {
  if (!SOURCES.has(source) || !Object.hasOwn(SCALES, mode)) return null;
  try { return { tonic: normalizeTonic(tonic), mode, source }; } catch { return null; }
}
export function declareSourceKey(tonic, mode) {
  if (tonic === 'unknown' && mode === 'unknown') return { source: 'unknown' };
  const key = context(tonic, mode, 'declared');
  if (!key) throw new Error('Choose both a tonic and mode, or clear both to Unknown.');
  return key;
}
export function sourceKey(song) {
  if (song.keyContext) return context(song.keyContext.tonic, song.keyContext.mode, song.keyContext.source);
  if (song.tonic && song.mode) return context(song.tonic, song.mode, 'declared');
  const s = song.settings || song.generation_settings || {};
  if (s.keySource) return context(s.tonic, s.mode, s.keySource);
  // Old unguided output incorrectly carried C major. Do not trust it.
  return Object.hasOwn(PROFILES, s.profile) ? context(s.tonic, s.mode, 'guide-target') : null;
}
export function sourceProfile(song) {
  const profile = song.sourceProfile ?? (song.settings || song.generation_settings || {}).profile;
  return Object.hasOwn(PROFILES, profile) ? profile : null;
}
export function estimateSourceKey(events, selection = null) {
  const notes = events.filter((e, i) => e.pitch !== null && (!selection || i < selection.start || i >= selection.end));
  if (notes.length < 8 || new Set(notes.map(e => e.pitch % 12)).size < 5) return null;
  const weights = Array(12).fill(0), counts = Array(12).fill(0);
  for (const e of notes) {
    weights[e.pitch % 12] += Math.min(2, 4 / e.duration * (e.dotted ? 1.5 : 1));
    counts[e.pitch % 12]++;
  }
  const total = weights.reduce((a,b) => a+b, 0);
  const first = notes[0].pitch % 12, last = notes.at(-1).pitch % 12, candidates = [];
  for (let root = 0; root < 12; root++) for (const [mode, intervals] of Object.entries(SCALES)) {
    const coverage = intervals.reduce((a,i) => a + weights[(root+i)%12],0) / total;
    const share = weights[root]/total;
    candidates.push({ root, mode, coverage, share, score: coverage + .5*share + .07*(first===root) + .12*(last===root) });
  }
  candidates.sort((a,b) => b.score-a.score);
  const best = candidates[0];
  if (best.coverage < .95 || counts[best.root] < 2 || last !== best.root ||
      (first !== best.root && best.share < .3) || best.score-candidates[1].score < .08) return null;
  return context(PITCH_CLASSES[best.root], best.mode, 'estimated');
}
export function preserveSourceSettings(settings, song, options = {}) {
  if (options.restyleSource !== undefined && typeof options.restyleSource !== 'boolean') throw new Error('restyleSource must be boolean.');
  const tempo = { bpm: song.bpm, tempoSource: 'prompt', continuation: !options.editMode };
  if (options.restyleSource) return { ...settings, ...tempo, restyleSource: true };
  const declared = sourceKey(song);
  const key = declared && declared.source !== 'estimated' ? declared : estimateSourceKey(song.events, options.editMode ? options.selection : null);
  const profile = sourceProfile(song);
  return { ...settings, ...tempo, profile, profileSource: profile ? 'source' : 'none',
    tonic: key?.tonic ?? null, mode: key?.mode ?? null, keySource: key?.source ?? 'unknown',
    keyGuidance: Boolean(key), restyleSource: false };
}
// A manual edit can carry declared/guide metadata only if pitches remain
// unchanged or all pitched events were transposed by the same interval.
export function editedKey(song, before, after) {
  const key = sourceKey(song);
  if (!key || key.source === 'estimated' || before.events.length !== after.events.length) return null;
  let shift = null;
  for (let i=0; i<before.events.length; i++) {
    const a=before.events[i].pitch, b=after.events[i].pitch;
    if (a===null || b===null) { if (a!==b) return null; continue; }
    if (shift===null) shift=b-a;
    else if (shift!==b-a) return null;
  }
  if (shift === null) return null;
  return { ...key, tonic: PITCH_CLASSES[(PITCH_CLASSES.indexOf(key.tonic)+shift%12+12)%12] };
}
