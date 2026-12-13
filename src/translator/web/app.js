'use strict';
// A separately hosted frontend can set this before loading app.js.
const API_BASE = window.TRANSLATOR_API_BASE || '';
const $ = (id) => document.getElementById(id);
let demoCases = [];
let demoRunning = false;
let stopRequested = false;
let lastWorkerStatus = null;
let queueProgress = null;
let openStage = null;

async function api(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  let body;
  try { body = await response.json(); } catch { throw new Error(`Server returned ${response.status}.`); }
  if (!response.ok) {
    const error = new Error(body.error || `Server returned ${response.status}.`);
    error.details = body;
    throw error;
  }
  return body;
}
function post(path, data = {}) { return api(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)}); }
function showPage(page, push = false) {
  $('translate-page').classList.toggle('hidden', page !== 'translate');
  $('demo-page').classList.toggle('hidden', page !== 'demo');
  $('presentation-page').classList.toggle('hidden', page !== 'presentation');
  document.querySelectorAll('nav [data-page]').forEach(a => a.classList.toggle('active', a.dataset.page === page));
  if (push) history.pushState({page}, '', page === 'demo' ? '/demo' : page === 'presentation' ? '/presentation' : '/');
  if (page === 'demo' && !demoCases.length) loadCases();
}
document.querySelectorAll('[data-page]').forEach(a => a.addEventListener('click', (e) => { e.preventDefault(); showPage(a.dataset.page, true); }));
function pageFromPath() { return location.pathname === '/demo' ? 'demo' : location.pathname === '/presentation' ? 'presentation' : 'translate'; }
window.addEventListener('popstate', () => showPage(pageFromPath()));
showPage(pageFromPath());

async function refreshStatus() {
  try {
    const status = await api('/api/status');
    lastWorkerStatus = status;
    const labels = {stopped: 'Models sleeping', starting: 'Loading models…', ready: 'Models ready', busy: 'Translating…', error: 'Model error'};
    $('status-text').textContent = labels[status.state] || status.state;
    $('status-dot').className = `status-dot ${status.state}`;
    $('status-text').title = status.error || (status.idle_seconds_remaining != null ? `Unload in ${status.idle_seconds_remaining}s if idle` : '');
    $('start-worker').disabled = ['starting', 'ready', 'busy'].includes(status.state);
    $('stop-worker').disabled = !['starting', 'ready'].includes(status.state) || Number(status.pending_requests || 0) > 0;
    renderQueueStatus();
  } catch { lastWorkerStatus = null; $('status-text').textContent = 'Backend offline'; $('status-dot').className = 'status-dot error'; $('queue-status').textContent = ''; $('start-worker').disabled = true; $('stop-worker').disabled = true; }
}
function renderQueueStatus() {
  const count = Number(lastWorkerStatus?.pending_requests || 0);
  const inSystem = count ? `${count} request${count === 1 ? '' : 's'} active or waiting` : '';
  if (!queueProgress) { $('queue-status').textContent = inSystem; return; }
  const elapsed = queueProgress.state === 'start' ? (performance.now() - queueProgress.started) / 1000 : queueProgress.elapsed;
  const label = queueProgress.state === 'start' ? 'Waiting / starting' : queueProgress.state === 'failed' ? 'Wait failed' : 'Last wait';
  $('queue-status').textContent = `${label}: ${elapsed.toFixed(1)} s${inSystem ? ` · ${inSystem}` : ''}`;
}
function updateQueue(event) {
  if (event.stage !== 'Worker / queue' || !['start', 'finished', 'failed'].includes(event.state)) return;
  queueProgress = event.state === 'start' ? {state: event.state, started: performance.now()} : {state: event.state, elapsed: Number(event.elapsed_seconds || 0)};
  renderQueueStatus(); refreshStatus();
}
setInterval(refreshStatus, 2500); setInterval(renderQueueStatus, 200); refreshStatus();
$('start-worker').addEventListener('click', async () => { try { await post('/api/start'); await refreshStatus(); } catch (e) { $('status-text').textContent = e.message; } });
$('stop-worker').addEventListener('click', async () => {
  $('stop-worker').disabled = true;
  try { await post('/api/stop'); await refreshStatus(); }
  catch (e) { $('status-text').textContent = e.message; }
});
$('sentence').addEventListener('input', e => $('char-count').textContent = `${e.target.value.length} / 2000`);
$('translate-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const sentence = $('sentence').value.trim();
  if (!sentence) return;
  $('translate-button').disabled = true;
  $('result').classList.add('hidden');
  $('source-trace-wrap').classList.add('hidden');
  const stageCard = $('translate-stage-card'); stageCard.replaceChildren(createStageProgress(stageCard)); stageCard.classList.remove('hidden'); stageCard.stageData = {};
  $('translate-message').className = 'message';
  $('translate-message').textContent = 'Preparing models if needed, then translating…';
  refreshStatus();
  const stageClock = setInterval(() => refreshTimers(stageCard), 100);
  try {
    const response = await streamTranslation(sentence, event => updateStage(stageCard, event));
    const result = response.result;
    applyArtifacts(stageCard, result.stages);
    renderWordTrace($('source-trace'), sentence, $('result-text'), result.translation, result.word_trace || []);
    $('source-trace-wrap').classList.toggle('hidden', !(result.word_trace || []).length);
    const uncertainGender = result.decisions?.some(d => ['gf_spelling_fallback', 'gender_sense_conflict'].includes(d.reason));
    $('result-meta').textContent = `Generated in ${result.elapsed_seconds.toFixed(1)} s${result.truncated ? ' · Alternatives truncated' : ''}${uncertainGender ? ' · Spanish noun gender uncertain; alternatives are provisional' : ''}`;
    const alternatives = $('alternatives'); alternatives.replaceChildren();
    if (result.translations.length > 1) {
      const label = document.createElement('p'); label.textContent = 'Other possible translations'; alternatives.append(label);
      const list = document.createElement('ul');
      result.translations.slice(1).forEach(text => {const li = document.createElement('li'); li.textContent = text; list.append(li);});
      alternatives.append(list);
    }
    $('analysis').textContent = JSON.stringify({structure: result.structure, senses: result.senses, sense_metadata: result.sense_metadata, decisions: result.decisions, variants: result.variants}, null, 2);
    $('result').classList.remove('hidden'); $('translate-message').textContent = '';
  } catch (error) {
    $('translate-message').className = 'message error';
    $('translate-message').textContent = `Could not translate: ${error.message}`;
    applyArtifacts(stageCard, error.details?.stages);
    if (error.details?.analysis_log || error.details?.alternatives?.length) {
      $('result').classList.remove('hidden'); $('result-text').textContent = 'Translation unavailable'; $('result-meta').textContent = ''; $('alternatives').replaceChildren();
      const candidates = error.details.alternatives?.length ? `\n\nUnresolved dictionary candidates:\n${JSON.stringify(error.details.alternatives, null, 2)}` : '';
      $('analysis').textContent = (error.details.analysis_log || '') + candidates;
    }
  } finally { clearInterval(stageClock); finishActiveStages(stageCard); $('translate-button').disabled = false; refreshStatus(); }
});

function normalize(value) { return value.normalize('NFC').toLocaleLowerCase('es').replace(/[^\p{L}\p{N}]+/gu, ' ').trim().replace(/\s+/g, ' '); }
const STAGES = [
  ['Structural analysis', 'Structure generation'],
  ['Meaning disambiguation', 'Meaning disambiguation'],
  ['GF adapter', 'Grammar adaptation'],
  ['Spanish word selection', 'Spanish word selection'],
  ['GF cache lookup/build and loading', 'GF grammar preparation'],
  ['GF realization', 'Spanish realization'],
];

async function streamTranslation(sentence, onProgress) {
  const response = await fetch(`${API_BASE}/api/translate-stream`, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({sentence})
  });
  if (!response.ok) {
    let details;
    try { details = await response.json(); } catch { details = {}; }
    throw new Error(details.error || `Server returned ${response.status}.`);
  }
  if (!response.body) throw new Error('This browser does not support streaming responses.');
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let buffer = '', finalResult = null;
  while (true) {
    const {value, done} = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), {stream: !done});
    let boundary;
    while ((boundary = buffer.indexOf('\n\n')) !== -1) {
      const frame = buffer.slice(0, boundary); buffer = buffer.slice(boundary + 2);
      for (const line of frame.split('\n')) {
        if (!line.startsWith('data: ')) continue;
        const event = JSON.parse(line.slice(6));
        if (event.type === 'progress' || event.type === 'artifact') onProgress(event);
        else if (event.type === 'error') throw new Error(event.error || 'Translation failed.');
        else if (event.type === 'result') finalResult = event.payload;
      }
    }
    if (done) break;
  }
  if (!finalResult) throw new Error('The translation stream ended before a result arrived.');
  if (!finalResult.ok) {
    const error = new Error(finalResult.error || 'Translation failed.');
    error.details = finalResult;
    throw error;
  }
  return finalResult;
}

const slides = Array.from(document.querySelectorAll('.slide'));
slides.forEach((slide, index) => {
  const kicker = slide.querySelector('.slide-kicker');
  if (kicker) kicker.textContent = `${String(index + 1).padStart(2, '0')} / ${kicker.textContent.split(' / ').slice(1).join(' / ')}`;
});
let slideIndex = 0;
function showSlide(index) {
  slideIndex = Math.max(0, Math.min(index, slides.length - 1));
  slides.forEach((slide, i) => slide.classList.toggle('hidden', i !== slideIndex));
  $('slide-counter').textContent = `${String(slideIndex + 1).padStart(2, '0')} / ${String(slides.length).padStart(2, '0')}`;
  $('slide-prev').disabled = slideIndex === 0;
  $('slide-next').disabled = slideIndex === slides.length - 1;
}
$('slide-prev').addEventListener('click', () => showSlide(slideIndex - 1));
$('slide-next').addEventListener('click', () => showSlide(slideIndex + 1));
document.addEventListener('keydown', event => {
  if ($('presentation-page').classList.contains('hidden') || $('stage-dialog').open || event.altKey || event.ctrlKey || event.metaKey || event.target.closest('input, textarea, select, [contenteditable="true"]')) return;
  if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
    event.preventDefault(); showSlide(slideIndex + (event.key === 'ArrowRight' ? 1 : -1));
  }
});
showSlide(0);

$('presentation-form').addEventListener('submit', async event => {
  event.preventDefault();
  const sentence = $('presentation-sentence').value.trim();
  if (!sentence) return;
  const card = $('presentation-stages'), output = $('presentation-output'), message = $('presentation-message');
  card.stageData = {}; card.replaceChildren(createStageProgress(card)); card.classList.remove('hidden');
  output.replaceChildren(); output.classList.add('hidden');
  message.className = 'message'; message.textContent = 'Preparing models if needed, then translating…';
  $('presentation-run').disabled = true;
  const clock = setInterval(() => refreshTimers(card), 100);
  try {
    const response = await streamTranslation(sentence, progress => updateStage(card, progress));
    const result = response.result;
    applyArtifacts(card, result.stages);
    const label = document.createElement('small'); label.textContent = 'SPANISH TRANSLATION';
    const translation = document.createElement('p'); translation.textContent = result.translation;
    output.append(label, translation);
    if (result.translations?.length > 1) {
      const alternatives = document.createElement('p'); alternatives.className = 'presentation-alternatives';
      alternatives.textContent = `Alternatives: ${result.translations.slice(1).join(' / ')}${result.truncated ? ' (truncated)' : ''}`;
      output.append(alternatives);
    }
    output.classList.remove('hidden'); message.textContent = '';
  } catch (error) {
    applyArtifacts(card, error.details?.stages);
    message.className = 'message error'; message.textContent = `Could not translate: ${error.message}`;
  } finally {
    clearInterval(clock); finishActiveStages(card); $('presentation-run').disabled = false; refreshStatus();
  }
});

function updateStage(card, event) {
  if (event.stage === 'Worker / queue') { updateQueue(event); return; }
  if (event.type === 'artifact') {
    card.stageData ||= {};
    card.stageData[event.stage] = event.data;
    if (openStage?.card === card && openStage.key === event.stage) renderStageDialog();
    return;
  }
  const box = Array.from(card.querySelectorAll('.stage-box')).find(element => element.dataset.stage === event.stage);
  if (!box || !['start', 'finished', 'failed'].includes(event.state)) return;
  box.classList.remove('active', 'finished', 'failed');
  if (event.state === 'start') {
    box.classList.add('active'); box.dataset.started = String(performance.now());
  } else {
    box.classList.add(event.state); delete box.dataset.started;
    box.querySelector('.stage-time').textContent = `${Number(event.elapsed_seconds || 0).toFixed(1)} s${event.state === 'failed' ? ' · failed' : ''}`;
  }
  if (openStage?.card === card && openStage.key === event.stage) renderStageDialog();
}

function refreshTimers(card) {
  card.querySelectorAll('.stage-box.active').forEach(box => {
    box.querySelector('.stage-time').textContent = `${((performance.now() - Number(box.dataset.started)) / 1000).toFixed(1)} s`;
  });
  if (openStage?.card === card) renderStageDialog();
}

function stageSummary(key, data) {
  if (!data) return 'Details are not available yet. If the step has finished, restart the backend to load the updated worker.';
  if (key === 'Structural analysis') {
    const s = data.structure || {};
    const subject = s.subject?.text || 'unknown subject', verb = s.predicate?.head?.lemma || 'unknown verb', object = s.predicate?.object?.text || 'no direct object';
    return `${subject} → ${verb} → ${object}. ${s.tense || 'Unknown tense'}, ${s.polarity || 'unknown polarity'}. Source coverage: ${data.coverage || 'unknown'}${data.attempt > 1 ? ` (attempt ${data.attempt})` : ''}.${data.error ? ` ${data.error}` : ''}`;
  }
  if (key === 'Meaning disambiguation') {
    const senses = data.senses || [], unresolved = senses.filter(s => s.status !== 'resolved').length;
    const lines = senses.map(s => `${s.occurrence_id}: ${s.gloss || s.status}`).join('\n');
    return `${data.completed ?? senses.length} of ${data.total ?? senses.length} meanings processed${unresolved ? `; ${unresolved} unresolved` : ''}.${lines ? `\n${lines}` : ''}`;
  }
  if (key === 'GF adapter') {
    const s = data.semantic || {};
    return `Prepared ${s.verb?.tense || 'unknown'} tense, ${s.verb?.polarity || 'unknown'} polarity and the subject–verb–object structure for Spanish grammar.${data.past_aspect_uncertain ? ' Past aspect has multiple possible forms.' : ''}`;
  }
  if (key === 'Spanish word selection') {
    const entries = Object.entries(data.requests || {}).map(([role, request]) => `${role}: ${request.english_lemma} → ${request.spanish?.lemma}`).join('\n');
    return `${data.complete ? 'Dictionary choices prepared.' : 'Dictionary lookup in progress.'}${entries ? `\n${entries}` : ''}${data.decisions?.length ? `\n${data.decisions.length} choice(s) have alternatives or uncertainty.` : ''}`;
  }
  if (key === 'GF cache lookup/build and loading') return `GF grammar cache: ${data.cache || 'unknown'}. ${data.lexicon?.length || 0} lexical entries were prepared.`;
  if (key === 'GF realization') return `${data.translations?.length || 0} distinct translation(s) generated.${data.translations?.length ? `\n${data.translations.join('\n')}` : ''}${data.truncated ? '\nAlternatives were truncated.' : ''}`;
  return 'Stage details are shown below.';
}

function renderStageDialog() {
  if (!openStage) return;
  const {card, key, label} = openStage;
  const box = Array.from(card.querySelectorAll('.stage-box')).find(item => item.dataset.stage === key);
  const state = box?.classList.contains('failed') ? 'Failed' : box?.classList.contains('finished') ? 'Finished' : box?.classList.contains('active') ? 'Running' : 'Not started';
  const time = box?.querySelector('.stage-time')?.textContent || '—';
  const data = card.stageData?.[key];
  $('stage-dialog-title').textContent = label;
  $('stage-dialog-status').textContent = `${state} · ${time}`;
  $('stage-dialog-summary').textContent = stageSummary(key, data);
  $('stage-dialog-data').textContent = data ? JSON.stringify(data, null, 2) : 'No data available yet.';
}

function showStageDialog(card, key, label) {
  openStage = {card, key, label}; renderStageDialog();
  const dialog = $('stage-dialog');
  if (!dialog.open) dialog.showModal();
}
$('close-stage-dialog').addEventListener('click', () => $('stage-dialog').close());
$('stage-dialog').addEventListener('close', () => { openStage = null; });
$('stage-dialog').addEventListener('click', event => { if (event.target === event.currentTarget) event.currentTarget.close(); });

function createStageProgress(card) {
  const progress = document.createElement('div'); progress.className = 'stage-progress'; progress.setAttribute('aria-label', 'Translation stages');
  STAGES.forEach(([key, label]) => {
    const box = document.createElement('button'); box.type = 'button'; box.className = 'stage-box'; box.dataset.stage = key;
    const name = document.createElement('span'); name.className = 'stage-name'; name.textContent = label;
    const time = document.createElement('span'); time.className = 'stage-time'; time.textContent = '—';
    box.append(name, time); box.addEventListener('click', () => showStageDialog(card, key, label)); progress.append(box);
  });
  return progress;
}

function applyArtifacts(card, stages) {
  if (!stages) return;
  card.stageData = {...(card.stageData || {}), ...stages};
  if (openStage?.card === card) renderStageDialog();
}

function finishActiveStages(card) {
  card.querySelectorAll('.stage-box.active').forEach(box => {
    box.classList.remove('active'); box.classList.add('failed'); box.querySelector('.stage-time').textContent += ' · interrupted';
  });
  if (openStage?.card === card) renderStageDialog();
}

let traceId = 0;
function sliceCodepoints(text, start, end) { return Array.from(text).slice(start, end).join(''); }
function describeWord(word) {
  const lines = [`${word.text}${word.lemma && word.lemma.toLocaleLowerCase() !== word.text.toLocaleLowerCase() ? ` → lemma: ${word.lemma}` : ''}`, `Role: ${word.role}`, `Part of speech: ${word.pos || 'not identified'}`];
  const features = Object.entries(word.features || {}).filter(([, value]) => value != null && value !== 'unknown');
  if (features.length) lines.push(features.map(([key, value]) => `${key.replaceAll('_', ' ')}: ${value}`).join(' · '));
  if (word.sense) lines.push(`Meaning (${word.sense.status}): ${word.sense.gloss || 'unresolved'}`);
  if (word.spanish_lemma) lines.push(`Spanish dictionary form: ${word.spanish_lemma}`);
  lines.push(word.target_text ? `→ ${word.target_text} (inferred surface match)` : '→ No unique Spanish word linked');
  if (word.note) lines.push(word.note);
  return lines.join('\n');
}

function renderWordTrace(sourceEl, source, translationEl, translation, words) {
  sourceEl.replaceChildren(); translationEl.replaceChildren();
  if (!words.length) { sourceEl.textContent = source; translationEl.textContent = translation; return; }
  const targets = new Map();
  for (const word of words) {
    if (!word.target) continue;
    const {start, end} = word.target;
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start || end > Array.from(translation).length) continue;
    targets.set(`${start}:${end}`, {start, end});
  }
  const ordered = Array.from(targets.values()).sort((a, b) => a.start - b.start || a.end - b.end);
  let targetPos = 0;
  for (const target of ordered) {
    if (target.start < targetPos) continue;
    translationEl.append(document.createTextNode(sliceCodepoints(translation, targetPos, target.start)));
    const span = document.createElement('span'); span.className = 'trace-target'; span.dataset.target = `${target.start}:${target.end}`;
    span.textContent = sliceCodepoints(translation, target.start, target.end); translationEl.append(span); targetPos = target.end;
  }
  translationEl.append(document.createTextNode(sliceCodepoints(translation, targetPos)));
  let sourcePos = 0;
  for (const word of words) {
    const start = word.source?.start, end = word.source?.end;
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < sourcePos || end <= start || end > Array.from(source).length) continue;
    sourceEl.append(document.createTextNode(sliceCodepoints(source, sourcePos, start)));
    const button = document.createElement('button'); button.type = 'button'; button.className = 'trace-word';
    button.append(document.createTextNode(sliceCodepoints(source, start, end)));
    const tip = document.createElement('span'); tip.className = 'word-tooltip'; tip.id = `word-tip-${++traceId}`; tip.setAttribute('role', 'tooltip'); tip.textContent = describeWord(word);
    button.setAttribute('aria-describedby', tip.id); button.append(tip);
    const targetKey = word.target ? `${word.target.start}:${word.target.end}` : null;
    const highlight = active => translationEl.querySelectorAll('.trace-target').forEach(span => { if (span.dataset.target === targetKey) span.classList.toggle('highlight', active); });
    button.addEventListener('mouseenter', () => highlight(true)); button.addEventListener('mouseleave', () => highlight(false));
    button.addEventListener('focus', () => highlight(true)); button.addEventListener('blur', () => { highlight(false); button.classList.remove('show-info'); });
    button.addEventListener('click', () => button.classList.toggle('show-info'));
    sourceEl.append(button); sourcePos = end;
  }
  sourceEl.append(document.createTextNode(sliceCodepoints(source, sourcePos)));
}

function caseElement(item) {
  const card = document.createElement('article'); card.className = 'demo-case'; card.id = `case-${item.id}`;
  card.stageData = {};
  const header = document.createElement('div'); header.className = 'case-heading';
  const id = document.createElement('span'); id.className = 'case-id'; id.textContent = `${item.id.toUpperCase()} · ${item.expected_support === 'unsupported' ? 'OUTSIDE CURRENT GRAMMAR' : 'SUPPORTED GRAMMAR'}`;
  const status = document.createElement('span'); status.className = 'case-status'; status.textContent = 'Not run'; header.append(id, status);
  const title = document.createElement('h3'); title.className = 'case-source'; title.textContent = item.sentence;
  const detail = document.createElement('div'); detail.className = 'case-detail';
  const referenceLabel = document.createElement('strong'); referenceLabel.textContent = 'References  ';
  detail.append(referenceLabel, document.createTextNode(item.references.join('  /  ')));
  const output = document.createElement('div'); output.className = 'case-detail case-output';
  const note = document.createElement('div'); note.className = 'case-note'; note.textContent = item.notes || '';
  const content = document.createElement('div'); content.className = 'case-content';
  content.append(header, title, detail, output, note);
  const progress = createStageProgress(card);
  card.append(content, progress); return card;
}
async function loadCases() {
  try {
    const result = await api('/api/demo'); demoCases = result.cases;
    $('demo-cases').replaceChildren(...demoCases.map(caseElement));
  } catch (e) { $('demo-progress').className = 'message error'; $('demo-progress').textContent = `Could not load evaluation cases: ${e.message}`; }
}
$('stop-demo').addEventListener('click', () => { stopRequested = true; $('stop-demo').disabled = true; $('demo-progress').textContent = 'Stopping after the current sentence…'; });
$('run-demo').addEventListener('click', async () => {
  if (demoRunning) return;
  if (!demoCases.length) await loadCases();
  if (!demoCases.length) return;
  $('demo-cases').replaceChildren(...demoCases.map(caseElement));
  demoRunning = true; stopRequested = false; $('run-demo').disabled = true; $('stop-demo').disabled = false;
  $('demo-progress').className = 'message';
  let completed = 0, matches = 0;
  for (const item of demoCases) {
    if (stopRequested) break;
    const card = $(`case-${item.id}`), status = card.querySelector('.case-status'), output = card.querySelector('.case-output');
    status.textContent = 'Running…'; output.textContent = ''; $('demo-progress').textContent = `Running ${completed + 1} of ${demoCases.length}. Models load automatically if needed.`;
    const clock = setInterval(() => refreshTimers(card), 100);
    try {
      const response = await streamTranslation(item.sentence, event => updateStage(card, event));
      const result = response.result, refs = new Set(item.references.map(normalize));
      applyArtifacts(card, result.stages);
      const exact = result.translations.some(value => refs.has(normalize(value)));
      if (exact) matches++;
      status.textContent = exact ? 'Reference match' : 'Review needed';
      const uncertainGender = result.decisions?.some(d => ['gf_spelling_fallback', 'gender_sense_conflict'].includes(d.reason));
      const label = document.createElement('strong'); label.textContent = 'Output: ';
      const primary = document.createElement('span'); primary.className = 'case-translation';
      renderWordTrace(card.querySelector('.case-source'), item.sentence, primary, result.translation, result.word_trace || []);
      output.replaceChildren(label, primary);
      const alternatives = (result.translations || []).filter(value => value !== result.translation);
      if (alternatives.length) output.append(document.createTextNode(`  /  ${alternatives.join('  /  ')}`));
      if (result.truncated || uncertainGender) output.append(document.createTextNode(`${result.truncated ? '\nAlternatives truncated.' : ''}${uncertainGender ? '\nSpanish noun gender is uncertain; alternatives are provisional.' : ''}`));
      if (result.word_trace?.length) {
        const hint = document.createElement('div'); hint.className = 'trace-hint'; hint.textContent = 'Hover or focus an English word to inspect its analysis and possible Spanish match.'; output.append(hint);
      }
      if (result.senses?.length || result.decisions?.length) {
        const details = document.createElement('details'), summary = document.createElement('summary'), meanings = document.createElement('pre');
        summary.textContent = 'Selected meanings and dictionary choices';
        const senses = (result.senses || []).map(sense => `${sense.occurrence_id}: ${sense.status} — ${sense.gloss || 'unresolved'}`).join('\n');
        const usage = result.sense_metadata?.length ? `\n\nDictionary usage labels:\n${JSON.stringify(result.sense_metadata, null, 2)}` : '';
        const choices = result.decisions?.length ? `\n\nDictionary choices:\n${JSON.stringify(result.decisions, null, 2)}` : '';
        meanings.textContent = senses + usage + choices;
        details.append(summary, meanings); output.append(details);
      }
    } catch (e) {
      applyArtifacts(card, e.details?.stages);
      status.textContent = 'No translation'; output.textContent = `Error: ${e.message}`;
      if (e.details?.analysis_log || e.details?.alternatives?.length) {
        const details = document.createElement('details'), summary = document.createElement('summary'), log = document.createElement('pre');
        const candidates = e.details.alternatives?.length ? `\n\nUnresolved dictionary candidates:\n${JSON.stringify(e.details.alternatives, null, 2)}` : '';
        summary.textContent = 'Analysis before the error'; log.textContent = (e.details.analysis_log || '') + candidates;
        details.append(summary, log); output.append(details);
      }
    }
    finally { clearInterval(clock); finishActiveStages(card); }
    completed++;
  }
  $('demo-progress').textContent = `${stopRequested ? 'Stopped' : 'Finished'}: ${completed} of ${demoCases.length} cases; ${matches} matched a listed reference. Review all results.`;
  demoRunning = false; $('run-demo').disabled = false; $('stop-demo').disabled = true; refreshStatus();
});
