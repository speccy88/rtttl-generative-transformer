import { applyGuidance, createRng, planBatch } from './profiles.js';
import { createSamplingEvidence, probabilityMap, beatUnits, durationPlan, loopDurationFilter, loopEvidence } from './sampling-evidence.js';
import { sourceKey, sourceProfile, preserveSourceSettings } from './key-context.js';
import { eventSeconds, MAX_AUDIO_SECONDS, MAX_EVENTS } from './rtttl.js';

export const DEFAULT_OPTIONS = Object.freeze({
  numSongs: 4, profile: 'mixed', minEvents: 16, maxEvents: 48, temperature: .8,
  topK: 20, topP: .95, seed: 42, repetitionPenalty: 1.2, repetitionWindow: 16,
  maxPitchRun: 4, maxMotifRepeats: 3, maxMotifLength: 16,
});

const MODEL_DURATIONS = new Set([1, 2, 4, 8, 16, 32]);

export const EDIT_LIMITS = Object.freeze({ selectedEvents: 16, batchSize: 4, repairCandidates: 4,
  suffixEvents: 8, inferenceCalls: 320 });
const EDIT_STRENGTHS = Object.freeze({ low: .25, medium: .5, high: 1 });

// Edit API: editMode is 'variation' or 'repair'; selection is a zero-based,
// half-open event range of 1..16 events containing at least one pitched note.
// Strength accepts low=.25, medium=.5 (default), high=1, or a number in (0,1].
// The maximum pitch displacement is 1+floor(11*strength) semitones and at most
// ceil(selected pitched notes*strength) pitches may change. Tempo, duration,
// dottedness, rests, event count and every unselected event remain exact.
// minEvents/maxEvents are irrelevant to edits. A repair may prefer the original.
function validateEditOptions(options, song) {
  if (!['variation', 'repair'].includes(options.editMode)) throw new Error('editMode must be variation or repair.');
  if (!song) throw new Error('Variation and repair require a parsed promptSong.');
  const { selection } = options;
  if (!selection || typeof selection !== 'object' || Array.isArray(selection)
      || !Number.isInteger(selection.start) || !Number.isInteger(selection.end)
      || selection.start < 0 || selection.end > song.events.length || selection.end <= selection.start) {
    throw new Error('Select a valid half-open event range: 0 <= start < end <= source event count.');
  }
  if (selection.end - selection.start > EDIT_LIMITS.selectedEvents) {
    throw new Error('Select at most ' + EDIT_LIMITS.selectedEvents + ' events for one variation or repair.');
  }
  const pitchedIndices = [];
  for (let i = selection.start; i < selection.end; i++) if (song.events[i].pitch !== null) pitchedIndices.push(i);
  if (!pitchedIndices.length) throw new Error('Select at least one pitched note; rests are preserved.');
  const supplied = options.editStrength ?? 'medium';
  const strength = typeof supplied === 'string' ? EDIT_STRENGTHS[supplied] : supplied;
  if (!Number.isFinite(strength) || strength <= 0 || strength > 1) {
    throw new Error('editStrength must be low, medium, high, or a number greater than 0 and at most 1.');
  }
  const numSongs = options.numSongs ?? DEFAULT_OPTIONS.numSongs;
  if (!Number.isInteger(numSongs) || numSongs < 1 || numSongs > EDIT_LIMITS.batchSize) {
    throw new Error('Choose between 1 and ' + EDIT_LIMITS.batchSize + ' edited versions per batch.');
  }
  return { selection: { start: selection.start, end: selection.end }, strength, pitchedIndices,
    maxPitchDistance: 1 + Math.floor(11 * strength), maxChangedEvents: Math.ceil(pitchedIndices.length * strength) };
}

// A prompt is a parsed score, not raw tokens or an audio recording. Only its
// musical fields enter the model; caller-owned events and cached seconds are
// never mutated or trusted. Unsupported notes are rejected, never rounded.
export function validatePromptSong(song) {
  if (!song || typeof song !== 'object' || Array.isArray(song)) throw new Error('A melody source must be a parsed promptSong.');
  if (!Number.isInteger(song.bpm) || song.bpm < 25 || song.bpm > 900) throw new Error('The source tempo must be an integer from 25 to 900 BPM.');
  if (!Array.isArray(song.events) || !song.events.length || song.events.length > MAX_EVENTS) {
    throw new Error(`A melody source must contain between 1 and ${MAX_EVENTS} events.`);
  }
  const events = Array.from(song.events, (event, index) => {
    if (!event || typeof event !== 'object' || Array.isArray(event)) throw new Error(`Invalid source event ${index + 1}.`);
    if (event.pitch !== null && (!Number.isInteger(event.pitch) || event.pitch < 60 || event.pitch > 107)) {
      throw new Error(`Source note ${index + 1} must be a rest or a MIDI pitch from 60 to 107 (C4–B7).`);
    }
    if (!MODEL_DURATIONS.has(event.duration)) {
      throw new Error(`Source note ${index + 1}: the melody model supports durations 1, 2, 4, 8, 16 and 32; 64th notes need their duration edited first.`);
    }
    if (typeof event.dotted !== 'boolean') throw new Error(`Source note ${index + 1} must specify dotted as true or false.`);
    return { pitch: event.pitch, duration: event.duration, dotted: event.dotted };
  });
  const durationSeconds = events.reduce((total, event) => total + eventSeconds(song.bpm, event.duration, event.dotted), 0);
  if (durationSeconds > MAX_AUDIO_SECONDS) throw new Error('The source exceeds the five-minute playback limit; select a shorter excerpt.');
  return { name: typeof song.name === 'string' ? song.name.slice(0, 256) : 'Source', bpm: song.bpm, events, durationSeconds, keyContext: sourceKey(song), sourceProfile: sourceProfile(song) };
}

function validateContinuationBudget(song, options) {
  if (!Number.isInteger(options.minEvents) || !Number.isInteger(options.maxEvents)
      || options.minEvents < 1 || options.maxEvents < options.minEvents || options.maxEvents > 256) {
    throw new Error('A continuation must request between 1 and 256 additional events.');
  }
  if (song.events.length + options.maxEvents > MAX_EVENTS) {
    throw new Error(`Source plus additional events must not exceed ${MAX_EVENTS}; select a shorter excerpt or fewer additional events.`);
  }
  if (song.durationSeconds + options.minEvents * eventSeconds(song.bpm, 32) > MAX_AUDIO_SECONDS) {
    throw new Error('There is not enough time for the requested continuation within the five-minute playback limit.');
  }
}

export function validateOptions(options = {}) {
  const value = { ...DEFAULT_OPTIONS, ...options };
  const editing = value.editMode !== undefined && value.editMode !== null;
  if (!['natural','fixed','loop'].includes(value.endingPolicy ?? 'natural')) throw new Error('Unknown ending policy.');
  if (!['truncated','pre-truncation'].includes(value.stopPolicy ?? 'truncated')) throw new Error('Unknown stop policy.');
  if (!['multiplicative','additive'].includes(value.penaltyPolicy ?? 'multiplicative')) throw new Error('Unknown repetition penalty policy.');
  if ((value.endingPolicy ?? 'natural') !== 'natural' && (editing || value.promptSong)) throw new Error('Exact length and beat-aligned loops are new composition options only.');
  const integer = (name, minimum, maximum = Number.MAX_SAFE_INTEGER) => {
    if (!Number.isSafeInteger(value[name]) || value[name] < minimum || value[name] > maximum) {
      throw new Error(`${name} must be an integer from ${minimum} to ${maximum}.`);
    }
  };
  if (!editing) { integer('minEvents', 1, 256); integer('maxEvents', value.minEvents, 256); }
  integer('topK', 0, 940); integer('repetitionWindow', 1, 512);
  integer('maxPitchRun', 0, 256); integer('maxMotifRepeats', 0, 256); integer('maxMotifLength', 2, 256);
  if (value.maxMotifRepeats === 1) throw new Error('Motif repeat limit must be 0 (off), or at least 2.');
  if (!Number.isFinite(value.temperature) || value.temperature <= 0) throw new Error('Temperature must be finite and positive.');
  if (!Number.isFinite(value.topP) || value.topP <= 0 || value.topP > 1) throw new Error('topP must be greater than 0 and at most 1.');
  if (!Number.isFinite(value.repetitionPenalty) || value.repetitionPenalty < 1) throw new Error('Repetition penalty must be finite and at least 1.');
  // Explicit continuation mode: min/maxEvents count NEW events. The source
  // tempo is authoritative; controls intended for a new song cannot retime it.
  if (value.promptSong !== undefined && value.promptSong !== null) {
    value.promptSong = validatePromptSong(value.promptSong);
    if (!editing) validateContinuationBudget(value.promptSong, value);
    value.bpm = value.promptSong.bpm;
    value.bpmRange = null;
  }
  if (editing) {
    const edit = validateEditOptions(value, value.promptSong);
    value.selection = edit.selection;
    value.editStrength = edit.strength;
  } else if (value.selection !== undefined || value.editStrength !== undefined) {
    throw new Error('selection and editStrength require editMode variation or repair.');
  }
  if (value.restyleSource !== undefined && typeof value.restyleSource !== 'boolean') throw new Error('restyleSource must be boolean.');
  if (value.restyleSource && !value.promptSong) throw new Error('Restyle requires a source melody.');
  const plan = planBatch(value).map(settings => value.promptSong ?
    { ...preserveSourceSettings(settings, value.promptSong, value), ...(editing ? { editMode: value.editMode } : {}) } : settings);
  return { options: value, plan };
}

export class EventTokenizer {
  constructor(vocabulary = null) {
    const tokens = ['<PAD>', '<BOS>', '<EOS>'];
    for (let bpm = 25; bpm <= 900; bpm++) tokens.push(`<BPM_${bpm}>`);
    for (let pitch = 60; pitch <= 107; pitch++) tokens.push(`<PITCH_${pitch}>`);
    tokens.push('<REST>');
    for (const duration of [1, 2, 4, 8, 16, 32]) for (const suffix of ['plain', 'dot']) tokens.push(`<DUR_${duration}_${suffix}>`);
    if (vocabulary && (vocabulary.version !== 1 || !Array.isArray(vocabulary.tokens)
      || tokens.length !== vocabulary.tokens.length || tokens.some((token, i) => token !== vocabulary.tokens[i]))) {
      throw new Error('The downloaded melody vocabulary is incompatible with this player.');
    }
    this.tokens = tokens;
    this.tokenToId = new Map(tokens.map((token, index) => [token, index]));
    this.bosId = 1; this.eosId = 2; this.vocabSize = tokens.length;
    this.restId = this.tokenToId.get('<REST>');
    this.bpmById = new Map(); this.pitchById = new Map(); this.durationById = new Map();
    for (let bpm = 25; bpm <= 900; bpm++) this.bpmById.set(this.tokenToId.get(`<BPM_${bpm}>`), bpm);
    for (let pitch = 60; pitch <= 107; pitch++) this.pitchById.set(this.tokenToId.get(`<PITCH_${pitch}>`), pitch);
    for (const duration of [1, 2, 4, 8, 16, 32]) for (const dotted of [false, true]) {
      this.durationById.set(this.tokenToId.get(`<DUR_${duration}_${dotted ? 'dot' : 'plain'}>`), { duration, dotted });
    }
    this.bpmIds = [...this.bpmById.keys()];
    this.eventStartIds = [...this.pitchById.keys(), this.restId];
    this.durationIds = [...this.durationById.keys()];
    this.eventStartSet = new Set(this.eventStartIds);
  }

  allowedNext(ids, minEvents = 1, maxEvents = 256) {
    if (!Number.isInteger(minEvents) || !Number.isInteger(maxEvents) || minEvents < 1 || maxEvents < minEvents) throw new Error('Invalid event budget.');
    if (!ids.length) return [this.bosId];
    if (ids[0] !== this.bosId) throw new Error('Melody must start with BOS.');
    if (ids.at(-1) === this.eosId) return [];
    if (ids.length === 1) return [...this.bpmIds];
    if (!this.bpmById.has(ids[1])) throw new Error('BPM must follow BOS.');
    if ((ids.length - 2) % 2) {
      if (!this.eventStartSet.has(ids.at(-1))) throw new Error('Invalid event-start token.');
      return [...this.durationIds];
    }
    if (ids.length > 2 && !this.durationById.has(ids.at(-1))) throw new Error('An event must end with duration.');
    const count = (ids.length - 2) / 2;
    if (count >= maxEvents) return [this.eosId];
    return [...this.eventStartIds, ...(count >= minEvents ? [this.eosId] : [])];
  }

  encodePrefix(song) {
    const source = validatePromptSong(song);
    const ids = [this.bosId, this.tokenToId.get(`<BPM_${source.bpm}>`)];
    for (const event of source.events) {
      ids.push(event.pitch === null ? this.restId : this.tokenToId.get(`<PITCH_${event.pitch}>`),
        this.tokenToId.get(`<DUR_${event.duration}_${event.dotted ? 'dot' : 'plain'}>`));
    }
    // No EOS: the next model decision extends the complete final source event.
    return ids;
  }

  decode(ids, name = 'Melody') {
    const tokens = [...ids];
    while (tokens.at(-1) === 0) tokens.pop();
    if (tokens.length < 5 || tokens[0] !== this.bosId || tokens.at(-1) !== this.eosId
      || !this.bpmById.has(tokens[1]) || (tokens.length - 3) % 2) throw new Error('Incomplete or invalid melody sequence.');
    const events = [];
    for (let i = 2; i < tokens.length - 1; i += 2) {
      if (!this.eventStartSet.has(tokens[i]) || !this.durationById.has(tokens[i + 1])) throw new Error('Invalid pitch or duration in melody.');
      events.push({ pitch: this.pitchById.get(tokens[i]) ?? null, ...this.durationById.get(tokens[i + 1]) });
    }
    const bpm = this.bpmById.get(tokens[1]);
    return { name, bpm, events, rtttl: toRtttl({ name, bpm, events }) };
  }
}

export function toRtttl({ name, bpm, events }) {
  const compactName = String(name).normalize('NFKD').replace(/[^a-zA-Z0-9 _-]/g, '').trim().slice(0, 11) || 'Melody';
  const pitchNames = ['c', 'c#', 'd', 'd#', 'e', 'f', 'f#', 'g', 'g#', 'a', 'a#', 'b'];
  const notes = events.map(({ pitch, duration, dotted }) => {
    const note = pitch === null ? 'p' : `${pitchNames[pitch % 12]}${Math.floor(pitch / 12) - 1}`;
    return `${duration}${note}${dotted ? '.' : ''}`;
  });
  return `${compactName}:d=4,o=6,b=${bpm}:${notes.join(',')}`;
}

export function neuralContext(ids, contextLength) {
  if (!Number.isInteger(contextLength) || contextLength < 4) throw new Error('Model context must contain at least four tokens.');
  if (ids.length <= contextLength) return ids;
  const body = ids.slice(2);
  let start = Math.max(0, body.length - (contextLength - 2));
  start += start % 2;
  return [...ids.slice(0, 2), ...body.slice(start)];
}

export function repetitionFilter(logits, allowed, history, options) {
  const counts = { penalty_steps: 0, pitch_run_blocks: 0, motif_blocks: 0 };
  if (!history.length) return { logits, allowed, counts };
  const { repetitionPenalty, repetitionWindow, maxPitchRun, maxMotifRepeats, maxMotifLength } = options;
  const blocked = new Set();
  if (maxPitchRun && history.length >= maxPitchRun && history.slice(-maxPitchRun).every(id => id === history.at(-1))) {
    blocked.add(history.at(-1)); counts.pitch_run_blocks = 1;
  }
  if (maxMotifRepeats) {
    const end = Math.min(maxMotifLength, Math.floor(history.length / maxMotifRepeats));
    for (let period = 2; period <= end; period++) {
      const motif = history.slice(-period);
      if (new Set(motif).size > 1 && history.slice(-period * maxMotifRepeats).every((id, i) => id === motif[i % period])) {
        blocked.add(motif[0]); counts.motif_blocks = 1;
      }
    }
  }
  const kept = allowed.filter(id => !blocked.has(id));
  let scores = logits;
  if (repetitionPenalty !== 1) {
    scores = Float32Array.from(logits);
    const legal = new Set(kept);
    for (const id of new Set(history.slice(-repetitionWindow))) if (legal.has(id)) {
      scores[id] = options.penaltyPolicy === 'additive' ? scores[id]-Math.log(repetitionPenalty) : scores[id] < 0 ? scores[id] * repetitionPenalty : scores[id] / repetitionPenalty;
      counts.penalty_steps = 1;
    }
  }
  return { logits: scores, allowed: kept, counts };
}

export function samplingDistribution(logits, allowed, { temperature = .8, topK = 20, topP = .95 } = {}) {
  if (!allowed.length) throw new Error('No legal next melody token.');
  if (!Number.isFinite(temperature) || temperature <= 0 || !Number.isInteger(topK) || topK < 0
    || !Number.isFinite(topP) || topP <= 0 || topP > 1) throw new Error('Invalid sampling settings.');
  let entries = allowed.map(id => ({ id, score: logits[id] }));
  if (entries.some(entry => !Number.isFinite(entry.score))) throw new Error('The model produced non-finite legal-token logits.');
  entries.sort((a, b) => b.score - a.score || a.id - b.id);
  if (topK && topK < entries.length) entries = entries.slice(0, topK);
  // Subtract before scaling so even very small positive temperatures are safe.
  const topKIds=entries.map(e=>e.id);
  const maximum = entries[0].score;
  let sum = 0;
  for (const entry of entries) { entry.probability = Math.exp((entry.score - maximum) / temperature); sum += entry.probability; }
  for (const entry of entries) entry.probability /= sum;
  if (topP < 1) {
    let cumulative = 0; let keep = 0;
    do { cumulative += entries[keep++].probability; } while (keep < entries.length && cumulative <= topP);
    entries = entries.slice(0, keep);
    sum = entries.reduce((total, entry) => total + entry.probability, 0);
    for (const entry of entries) entry.probability /= sum;
  }
  return {entries,topKIds};
}
export function sampleToken(logits, allowed, rng, options = {}) {
  const {entries}=samplingDistribution(logits,allowed,options);
  return sampleEntries(entries,rng);
}
function sampleEntries(entries,rng) {
  const random = rng();
  if (!Number.isFinite(random) || random < 0 || random >= 1) throw new Error('Random generator must return a value from 0 to 1, excluding 1.');
  let target = random;
  for (const entry of entries) {
    if (target < entry.probability) return entry.id;
    target -= entry.probability;
  }
  return entries.findLast(entry => entry.probability > 0).id;
}

export class GenerationCancelled extends Error {
  constructor() { super('Generation cancelled.'); this.name = 'GenerationCancelled'; }
}

// Raw full-vocabulary likelihood, without temperature, top-k, profile guidance,
// or the proposal's pitch constraints. All repair candidates score the same
// number of tokens, including unchanged durations and the known right suffix.
function tokenLogProbability(logits, id) {
  let maximum = -Infinity;
  for (const score of logits) maximum = Math.max(maximum, score);
  let normalizer = 0;
  for (const score of logits) normalizer += Math.exp(score - maximum);
  return logits[id] - maximum - Math.log(normalizer);
}

async function generateEditedSong({ infer, tokenizer, options, settings, seed, contextLength,
  name, isCancelled, onProgress }) {
  const source = validatePromptSong(options.promptSong);
  const edit = validateEditOptions(options, source);
  const { selection, strength, pitchedIndices, maxPitchDistance, maxChangedEvents } = edit;
  const sourceIds = tokenizer.encodePrefix(source);
  const firstToken = 2 + selection.start * 2;
  const lastToken = 2 + selection.end * 2;
  const suffixEventCount = Math.min(EDIT_LIMITS.suffixEvents, source.events.length - selection.end);
  const lastScoredToken = lastToken + suffixEventCount * 2;
  const effectiveSettings = { ...preserveSourceSettings(settings, source, options),
    editMode: options.editMode, editStrength: strength };
  const cache = new Map();
  let inferenceCalls = 0;
  let candidateIndex = 0;
  let phase = 'sample';
  const checkCancelled = () => { if (isCancelled()) throw new GenerationCancelled(); };
  const progress = eventCount => onProgress({ editMode: options.editMode, editPhase: phase,
    eventCount, maxEvents: selection.end - selection.start + (phase === 'score' ? suffixEventCount : 0),
    candidateIndex, candidateCount: options.editMode === 'repair' ? EDIT_LIMITS.repairCandidates + 1 : 1,
    inferenceCalls, inferenceBudget: EDIT_LIMITS.inferenceCalls, selection });
  const predict = async ids => {
    checkCancelled();
    const context = neuralContext(ids, contextLength);
    const key = context.join(',');
    if (cache.has(key)) return cache.get(key);
    if (inferenceCalls >= EDIT_LIMITS.inferenceCalls) throw new Error('This edit exceeded its browser inference budget. Select fewer notes.');
    inferenceCalls++;
    const output = await infer(context);
    checkCancelled();
    if (!output || output.length !== tokenizer.vocabSize) throw new Error('The model output does not match its vocabulary.');
    if (!Array.from(output).every(Number.isFinite)) throw new Error('The model produced non-finite logits while editing.');
    const logits = Float32Array.from(output);
    cache.set(key, logits);
    // Cached or WASM inference may otherwise occupy one task until completion.
    if (inferenceCalls % 4 === 0) {
      await new Promise(resolve => setTimeout(resolve, 0));
      checkCancelled();
    }
    return logits;
  };
  const changedCount = ids => pitchedIndices.reduce((count, index) => count + Number(ids[2 + index * 2] !== sourceIds[2 + index * 2]), 0);

  const propose = async index => {
    checkCancelled();
    candidateIndex = index;
    phase = 'sample';
    const rng = createRng(seed + ':' + options.editMode + ':candidate:' + index);
    const shuffled = [...pitchedIndices];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    const editable = new Set(shuffled.slice(0, maxChangedEvents));
    const requiredChange = shuffled[0];
    const ids = sourceIds.slice(0, firstToken);
    const history = ids.slice(2).filter((_, index) => index % 2 === 0);
    for (let index = selection.start; index < selection.end; index++) {
      checkCancelled();
      const originalId = sourceIds[2 + index * 2];
      let next = originalId;
      if (editable.has(index)) {
        const originalPitch = source.events[index].pitch;
        const allowed = [...tokenizer.pitchById.keys()].filter(id => Math.abs(tokenizer.pitchById.get(id) - originalPitch) <= maxPitchDistance
          && (index !== requiredChange || id !== originalId));
        const raw = await predict(ids);
        const logits = applyGuidance(raw, allowed, history, tokenizer, effectiveSettings);
        next = sampleToken(logits, allowed, rng, options);
      }
      // Rhythm and rests are forced source tokens, not generated or rounded.
      ids.push(next, sourceIds[3 + index * 2]);
      history.push(next);
      progress(index - selection.start + 1);
    }
    return [...ids, ...sourceIds.slice(lastToken)];
  };

  let chosen;
  let scoreDetails = null;
  let originalChosen = false;
  if (options.editMode === 'variation') {
    chosen = await propose(0);
  } else {
    const candidates = [{ ids: sourceIds, original: true }];
    const seen = new Set([sourceIds.slice(firstToken, lastToken).join(',')]);
    for (let index = 1; index <= EDIT_LIMITS.repairCandidates; index++) {
      const ids = await propose(index);
      const key = ids.slice(firstToken, lastToken).join(',');
      if (!seen.has(key)) { candidates.push({ ids, original: false }); seen.add(key); }
    }
    phase = 'score';
    for (let index = 0; index < candidates.length; index++) {
      checkCancelled();
      candidateIndex = index;
      const candidate = candidates[index];
      let spanLogLikelihood = 0;
      let suffixLogLikelihood = 0;
      for (let offset = firstToken; offset < lastScoredToken; offset++) {
        const logits = await predict(candidate.ids.slice(0, offset));
        const likelihood = tokenLogProbability(logits, candidate.ids[offset]);
        if (offset < lastToken) spanLogLikelihood += likelihood;
        else suffixLogLikelihood += likelihood;
        if (offset % 2 === 1) progress((offset - firstToken + 1) / 2);
      }
      candidate.score = { candidateIndex: index, original: candidate.original, changedEventCount: changedCount(candidate.ids),
        spanLogLikelihood, suffixLogLikelihood, totalLogLikelihood: spanLogLikelihood + suffixLogLikelihood };
    }
    // Stable ties prefer the original, then the first sampled alternative.
    let winner = candidates[0];
    for (const candidate of candidates.slice(1)) if (candidate.score.totalLogLikelihood > winner.score.totalLogLikelihood + 1e-7) winner = candidate;
    chosen = winner.ids;
    originalChosen = winner.original;
    scoreDetails = { method: 'forward-log-likelihood', scoreUnit: 'natural-log',
      suffixEventCount, scoredTokenCount: lastScoredToken - firstToken,
      sampledCandidateAttempts: EDIT_LIMITS.repairCandidates, candidateCount: candidates.length,
      originalLogLikelihood: candidates[0].score.totalLogLikelihood, winningLogLikelihood: winner.score.totalLogLikelihood,
      scoreDelta: winner.score.totalLogLikelihood - candidates[0].score.totalLogLikelihood,
      candidates: candidates.map(candidate => candidate.score) };
  }
  checkCancelled();
  const song = tokenizer.decode([...chosen, tokenizer.eosId], name);
  return { ...song, settings: effectiveSettings, seed, continuation: false, prefixEventCount: selection.start,
    generatedEventCount: 0, forcedEos: false,
    interventions: { penalty_steps: 0, pitch_run_blocks: 0, motif_blocks: 0 },
    editMode: options.editMode, selection, editStrength: strength, changedEventCount: changedCount(chosen),
    maxPitchDistance, maxChangedEvents, originalChosen,
    repairMethod: options.editMode === 'repair' ? 'forward-likelihood-reranking' : null, scoreDetails, inferenceCalls };
}

export async function generateSong({ infer, tokenizer, options, settings, seed, contextLength = 256,
  name = 'Melody', isCancelled = () => false, onProgress = () => {} }) {
  if (options.editMode !== undefined && options.editMode !== null) {
    return generateEditedSong({ infer, tokenizer, options, settings, seed, contextLength, name, isCancelled, onProgress });
  }
  const prompt = options.promptSong === undefined || options.promptSong === null ? null : validatePromptSong(options.promptSong);
  if (prompt) validateContinuationBudget(prompt, options);
  const prefixEventCount = prompt?.events.length ?? 0;
  const ids = prompt ? tokenizer.encodePrefix(prompt) : [tokenizer.bosId];
  const history = prompt ? ids.slice(2).filter((_, index) => index % 2 === 0) : [];
  const endingPolicy=options.endingPolicy??'natural',stopPolicy=options.stopPolicy??'truncated';
  if(!['natural','fixed','loop'].includes(endingPolicy)||!['truncated','pre-truncation'].includes(stopPolicy)) throw new Error('Invalid ending/stop policy.');
  if(prompt&&endingPolicy!=='natural')throw new Error('Exact length and beat-aligned loops are new composition options only.');
  const minimum = prefixEventCount + (endingPolicy==='natural'?options.minEvents:options.maxEvents);
  const maximum = prefixEventCount + options.maxEvents;
  const effectiveSettings = prompt ? preserveSourceSettings(settings, prompt, options) : settings;
  const interventions = { penalty_steps: 0, pitch_run_blocks: 0, motif_blocks: 0 };
  const rng = createRng(`${seed}:melody`);
  let forcedEos = false, endingReason=null, units=0;
  const evidence=createSamplingEvidence();
  const loopPlan=endingPolicy==='loop'?durationPlan(tokenizer,options.maxEvents):null;
  let durationSeconds = prompt?.durationSeconds ?? 0;
  if (!prompt && settings.bpm !== null) ids.push(tokenizer.tokenToId.get(`<BPM_${settings.bpm}>`));
  while (ids.at(-1) !== tokenizer.eosId) {
    if (isCancelled()) throw new GenerationCancelled();
    let allowed = tokenizer.allowedNext(ids, minimum, maximum);
    if (prompt) {
      const completeEvents = Math.floor((ids.length - 2) / 2);
      const shortest = eventSeconds(prompt.bpm, 32);
      if ((ids.length - 2) % 2) {
        // Leave enough duration for the minimum NEW event count, and never
        // produce a continued score that the shared player cannot import.
        const reserved = Math.max(0, minimum - completeEvents - 1) * shortest;
        allowed = allowed.filter(id => {
          const duration = tokenizer.durationById.get(id);
          return durationSeconds + eventSeconds(prompt.bpm, duration.duration, duration.dotted) + reserved <= MAX_AUDIO_SECONDS;
        });
        if (!allowed.length) throw new Error('The continuation exceeded the five-minute playback limit.');
      } else if (durationSeconds + shortest > MAX_AUDIO_SECONDS) {
        if (completeEvents < minimum) throw new Error('The continuation cannot fit the requested minimum within the five-minute playback limit.');
        allowed = [tokenizer.eosId];
      }
    }
    if(endingPolicy!=='natural'&&ids.length>=3&&(ids.length-2)%2){
      const complete=Math.floor((ids.length-2)/2),remaining=maximum-complete-1;
      const maxUnits=MAX_AUDIO_SECONDS*tokenizer.bpmById.get(ids[1])*16/60;
      allowed=endingPolicy==='loop'?loopDurationFilter(allowed,tokenizer,units,remaining,maxUnits,loopPlan)
        :allowed.filter(id=>units+beatUnits(tokenizer.durationById.get(id))+remaining*2<=maxUnits);
    }
    if (allowed.length === 1 && allowed[0] === tokenizer.eosId) {
      ids.push(tokenizer.eosId); forcedEos = true;
      endingReason=endingPolicy==='natural'?(Math.floor((ids.length-3)/2)>=maximum?'length-limit':'duration-limit'):endingPolicy==='loop'?'intentional-loop':'requested-length';
      break;
    }
    let logits = await infer(neuralContext(ids, contextLength));
    if (isCancelled()) throw new GenerationCancelled();
    if (logits.length !== tokenizer.vocabSize) throw new Error('The model output does not match its vocabulary.');
    const raw=logits, grammar=[...allowed];
    logits = applyGuidance(logits, allowed, history, tokenizer, effectiveSettings);
    const guided=logits, boundary=ids.length>=2&&(ids.length-2)%2===0;
    if (ids.length >= 2 && (ids.length - 2) % 2 === 0) {
      const filtered = repetitionFilter(logits, allowed, history, options);
      logits = filtered.logits; allowed = filtered.allowed;
      for (const key of Object.keys(interventions)) interventions[key] += filtered.counts[key];
    }
    const distribution=samplingDistribution(logits,allowed,options);
    evidence.observe(raw,grammar,guided,allowed,logits,distribution,tokenizer.eosId,options.temperature??.8,boundary,stopPolicy);
    let next;
    if(stopPolicy==='pre-truncation'&&allowed.includes(tokenizer.eosId)){
      const p=probabilityMap(logits,allowed,options.temperature??.8).get(tokenizer.eosId);
      const u=rng();
      if(u<p) next=tokenizer.eosId;
      else {
        const pitches=samplingDistribution(logits,allowed.filter(id=>id!==tokenizer.eosId),options);
        next=sampleEntries(pitches.entries,()=>Math.min(1-Number.EPSILON,(u-p)/(1-p)));
      }
    }else next=sampleEntries(distribution.entries,rng);
    if(next===tokenizer.eosId)endingReason='sampled-eos';
    if(tokenizer.durationById.has(next))units+=beatUnits(tokenizer.durationById.get(next));
    ids.push(next);
    if (tokenizer.eventStartSet.has(next)) history.push(next);
    if (prompt && tokenizer.durationById.has(next)) {
      const event = tokenizer.durationById.get(next);
      durationSeconds += eventSeconds(prompt.bpm, event.duration, event.dotted);
    }
    onProgress({ tokenCount: ids.length, eventCount: Math.max(0, Math.floor((ids.length - 2) / 2) - prefixEventCount),
      maxEvents: options.maxEvents, prefixEventCount });
    // WASM can resolve inference in the same task; give cancel messages time to
    // reach the worker even when no GPU await yields to the event loop.
    if (ids.length % 8 === 0) await new Promise(resolve => setTimeout(resolve, 0));
  }
  const song = tokenizer.decode(ids, name);
  return { ...song, settings: { ...effectiveSettings, bpm: song.bpm }, seed, forcedEos, interventions,
    samplingDiagnostics:evidence.finish({endingPolicy,stopPolicy,penaltyPolicy:options.penaltyPolicy??'multiplicative',endingReason,
      loop:endingPolicy==='loop'?loopEvidence(song.events):null}),
    continuation: Boolean(prompt), prefixEventCount, generatedEventCount: song.events.length - prefixEventCount };
}
