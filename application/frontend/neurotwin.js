import { createVirtualMonitor } from './virtual_monitor.js';

const $ = (id) => document.getElementById(id);
const svgNamespace = 'http://www.w3.org/2000/svg';
const stageIds = ['stim', 'acquisition', 'processing', 'assessment', 'results'];
const labels = ['Stimulation', 'Acquisition', 'Processing', 'Live assessment', 'Results'];
const channels = [
  ['face', 'Facial analysis'], ['body', 'Body analysis'], ['sound', 'Sound analysis'],
];

// Landmarks share the front-view artwork's 340 by 510 coordinate space.
const landmarks = [
  {
    name: 'middle finger', segment: 'C7 sensory association', x: 49, y: 268,
    rx: 16, ry: 23, spineY: 96, path: 'M49 268 Q56 240 74 211 Q103 173 109 126 Q119 101 170 96',
  },
  {
    name: 'biceps tendon', segment: 'C5–C6 reflex', x: 101, y: 155,
    rx: 16, ry: 19, spineY: 87, path: 'M101 155 Q110 138 112 124 Q119 102 170 87',
  },
  {
    name: 'patellar tendon', segment: 'L2–L4 reflex', x: 133, y: 345,
    rx: 17, ry: 21, spineY: 206, path: 'M133 345 Q143 310 145 275 Q143 238 170 206',
  },
];

let step = -1;
let liveWorkspace = false;
let selected = null;
let armed = false;
let monitorFrame = 0;
let monitorTime = null;
let monitorReadTime = -Infinity;
const virtualMonitor = createVirtualMonitor();
let mediaStream = null;
let pendingMedia = false;
let mediaGeneration = 0;
let connectionController = null;
let pollTimer = 0;
let snapshot = null;
let caregiverAlert = 'baseline';
let replayWithheld = false;
let virtualSignal = null;
let spinalHandoff = '';
const nstfTraces = new Map();
const evidenceNodes = { baseline: 'baselineEvidence', stimulus: 'stimulusEvidence' };
let rehearsalStatus = '';
let virtualRequest = null;
let alertSpeech = null;

function svgElement(name, attributes) {
  const node = document.createElementNS(svgNamespace, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
}

const nav = document.querySelector('nav');
labels.forEach((label, index) => {
  const button = document.createElement('button');
  const number = document.createElement('span');
  number.className = 'nav-number';
  number.setAttribute('aria-hidden', 'true');
  number.textContent = String(index + 1).padStart(2, '0');
  button.append(number, label);
  button.addEventListener('click', () => go(index));
  nav.append(button);
});

function updateNavigation() {
  [...nav.children].forEach((button, index) => {
    button.disabled = index > 0 && !selected;
    if (step === index) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  });
  $('nextStim').disabled = !selected;
}

function drawStrike(region, mirror) {
  const { x, y, path, spineY, segment } = region;
  const hitX = mirror ? 340 - x : x;
  const pathway = svgElement('path', { d: path, class: 'active-path', pathLength: 1000 });
  if (mirror) pathway.setAttribute('transform', 'translate(340 0) scale(-1 1)');
  const spine = svgElement('circle', { cx: 170, cy: spineY, r: 4, class: 'target target-spine' });
  const point = svgElement('circle', { cx: hitX, cy: y, r: 3.8, class: 'target' });
  const hammer = svgElement('g', { class: 'hammer-strike', transform: `translate(${hitX + 8} ${y - 9})` });
  const moving = svgElement('g', { class: 'strike' });
  moving.append(
    svgElement('rect', { x: -2, y: 0, width: 4, height: 24, rx: 2, fill: '#b9a495' }),
    svgElement('rect', { x: -10, y: -4, width: 20, height: 8, rx: 3, fill: '#fff1e5' }),
  );
  hammer.append(moving);
  const label = svgElement('text', { x: 181, y: spineY - 4, class: 'response-label' });
  label.textContent = segment.split(' ')[0];
  $('response').replaceChildren(pathway, spine, point, hammer, label);
}

function hit(landmark, side, mirror) {
  if (!armed) {
    $('hint').textContent = 'Select the reflex hammer first.';
    return;
  }
  selected = { name: `${side} ${landmark.name}`, segment: landmark.segment };
  snapshot = null;
  clearCaregiverAlert();
  drawStrike(landmark, mirror);
  $('region').textContent = selected.name;
  $('segment').textContent = selected.segment;
  $('hint').textContent = 'Virtual stimulus registered. The neural pathway is highlighted.';
  updateNavigation();
}

for (const landmark of landmarks) {
  for (const [side, mirror] of [['Right', false], ['Left', true]]) {
    const label = `${side} ${landmark.name}`;
    const zone = svgElement('ellipse', {
      cx: mirror ? 340 - landmark.x : landmark.x, cy: landmark.y,
      rx: landmark.rx, ry: landmark.ry, class: 'zone',
      tabindex: 0, role: 'button', 'aria-label': label,
    });
    const title = svgElement('title', {});
    title.textContent = label;
    zone.append(title);
    zone.addEventListener('click', () => hit(landmark, side, mirror));
    zone.addEventListener('keydown', (event) => {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      event.preventDefault();
      hit(landmark, side, mirror);
    });
    $('zones').append(zone);
  }
}

function setHammer(active) {
  armed = active;
  $('hammer').setAttribute('aria-pressed', String(active));
  $('stage').classList.toggle('armed', active);
  $('hint').textContent = active
    ? 'Tap a highlighted finger, biceps tendon, or knee.'
    : 'Select the reflex hammer to begin.';
}

function reset() {
  selected = null;
  snapshot = null;
  clearCaregiverAlert();
  setHammer(false);
  $('response').replaceChildren();
  $('region').textContent = '—';
  $('segment').textContent = '—';
  go(0);
}

function go(index, { live = false } = {}) {
  if (index > 0 && !selected && !live) return;
  if (step === 3 && (index !== 3 || liveWorkspace !== live)) {
    cancelVirtualRequest();
    stopAlertSpeech();
    $('voiceStatus').textContent = '';
    stopMedia();
    disconnect();
  }
  step = index;
  liveWorkspace = index === 3 && live;
  $('home').hidden = index !== -1;
  $('patientMonitor').hidden = liveWorkspace;
  $('liveWorkspace').hidden = !liveWorkspace;
  $('virtualAssessmentActions').hidden = liveWorkspace;
  $('liveAssessmentActions').hidden = !liveWorkspace;
  $('returnToReplay').hidden = !selected;
  $('assessmentTag').textContent = liveWorkspace ? 'Local research feed' : 'Synthetic spinal replay';
  $('assessmentTitle').textContent = liveWorkspace ? 'Live observations' : 'Virtual assessment';
  $('assessmentDescription').textContent = liveWorkspace
    ? 'Inspect camera and microphone preview or connect to the local model service.'
    : 'Review synthetic signals and the NSTF replay decision.';
  stageIds.forEach((id, current) => { $(id).hidden = index !== current; });
  updateNavigation();
  if (index === 4) renderResults();
  const showMonitor = index === 3 && !liveWorkspace;
  if (showMonitor && !monitorFrame) monitorFrame = requestAnimationFrame(drawMonitor);
  if (!showMonitor && monitorFrame) {
    cancelAnimationFrame(monitorFrame);
    monitorFrame = 0;
    monitorTime = null;
    monitorReadTime = -Infinity;
  }
  window.scrollTo(0, 0);
}

function setPreview(visible, status) {
  $('video').hidden = !visible;
  $('previewPlaceholder').hidden = visible;
  $('mediaStatus').textContent = status;
  $('stop').disabled = !visible && !pendingMedia;
}

function refreshMediaButtons() {
  $('capture').disabled = Boolean(connectionController || mediaStream || pendingMedia);
  $('stop').disabled = !mediaStream && !pendingMedia;
}

function stopMedia() {
  mediaGeneration++;
  mediaStream?.getTracks().forEach((track) => track.stop());
  mediaStream = null;
  $('video').srcObject = null;
  setPreview(false, 'Camera and microphone are off.');
  refreshMediaButtons();
}

async function startMedia() {
  if (connectionController || mediaStream || pendingMedia) return;
  const generation = ++mediaGeneration;
  pendingMedia = true;
  setPreview(false, 'Waiting for camera and microphone permission…');
  refreshMediaButtons();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
    if (generation !== mediaGeneration || step !== 3) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    mediaStream = stream;
    $('video').srcObject = stream;
    setPreview(true, 'Local preview active. Media stays in this browser.');
  } catch {
    if (generation === mediaGeneration) {
      setPreview(false, 'Preview unavailable. Check browser permissions and device access.');
    }
  } finally {
    pendingMedia = false;
    refreshMediaButtons();
  }
}

function displayValue(value) {
  if (typeof value === 'number' && Number.isFinite(value)) return value.toFixed(3);
  if (typeof value === 'string' && value.trim()) return value.slice(0, 160);
  if (value && typeof value === 'object') return JSON.stringify(value).slice(0, 220);
  return null;
}

function isFresh(record) {
  return record?.fresh === true && record.stale === false && record.status === 'available';
}

function renderModels(id, state) {
  const rows = channels.map(([key, label]) => {
    const model = state?.modalities?.[key];
    const fresh = isFresh(model);
    const prediction = fresh ? displayValue(model.prediction) : null;
    const row = document.createElement('div');
    row.className = 'metric';
    const heading = document.createElement('div');
    heading.className = 'panel-heading';
    const name = document.createElement('small');
    name.textContent = label;
    const status = document.createElement('span');
    status.className = 'status';
    status.dataset.tone = fresh ? 'good' : 'neutral';
    const stale = model?.stale === true && Number.isFinite(model.age_s);
    status.textContent = fresh ? 'Fresh input' : stale ? 'Stale' : 'Unavailable';
    heading.append(name, status);
    const value = document.createElement('strong');
    value.textContent = prediction ?? (fresh ? 'No model prediction' : 'Unavailable');
    const details = document.createElement('small');
    const quality = fresh ? displayValue(model.quality) : null;
    const age = displayValue(model?.age_s);
    details.textContent = [quality && `Input quality ${quality}`, age && `Age ${age} s`]
      .filter(Boolean).join(' · ');
    row.append(heading, value);
    if (details.textContent) row.append(details);
    return row;
  });
  $(id).replaceChildren(...rows);
}

function renderFusion(id, state) {
  const label = document.createElement('small');
  label.textContent = 'Research fusion output';
  const value = document.createElement('strong');
  const ready = state?.fusion_status === 'available' &&
    channels.some(([key]) => isFresh(state.modalities?.[key]));
  value.textContent = (ready && displayValue(state.prediction)) || 'Unavailable';

  const weights = ready ? channels.flatMap(([key, name]) => {
    const weight = state.fusion_weights?.[key];
    return Number.isFinite(weight) ? [`${name.split(' ')[0]} ${(100 * weight).toFixed(0)}%`] : [];
  }) : [];
  $(id).replaceChildren(label, value);
  if (weights.length) {
    const detail = document.createElement('small');
    detail.textContent = weights.join(' · ');
    $(id).append(detail);
  }
}

function renderResults() {
  $('resultRegion').textContent = selected.name;
  $('resultSegment').textContent = selected.segment;
  $('liveResult').hidden = !snapshot;
  renderModels('finalModels', snapshot);
  renderFusion('resultFusion', snapshot);
  $('resultNote').textContent = snapshot?.note ||
    (snapshot ? 'Research observation captured from the local service.' : 'No inference snapshot captured.');
  $('snapshotTime').textContent = snapshot ? `Backend snapshot · ${snapshot.timestamp_utc}` : '';
  const clone = document.querySelector('#stage .anatomy').cloneNode(true);
  clone.querySelector('#zones').remove();
  clone.querySelector('#response').removeAttribute('id');
  clone.querySelector('.hammer-strike')?.remove();
  $('resultAnatomy').replaceChildren(clone);
  renderVirtualTrace();
  $('alertSummary').hidden = caregiverAlert === 'baseline';
  if (caregiverAlert !== 'baseline') {
    const status = caregiverAlert === 'acknowledged' ? 'Acknowledged' : 'Awaiting acknowledgement';
    $('alertSummaryState').textContent = `${status} · ${selected.name} · ${selected.segment}`;
    $('alertSummarySource').textContent = $('alertSource').textContent;
  }
}

function setConnection(label, tone, message) {
  $('connectionBadge').textContent = label;
  $('connectionBadge').dataset.tone = tone;
  if ($('connection').textContent !== message) $('connection').textContent = message;
}

function disconnect() {
  connectionController?.abort();
  connectionController = null;
  clearTimeout(pollTimer);
  refreshMediaButtons();
  $('connect').textContent = 'Connect to local inference';
  $('backendTime').textContent = '';
  $('backendSource').hidden = true;
  setConnection('Disconnected', 'neutral', 'Connect here when the optional live multimodal service is running.');
  renderModels('liveModels', null);
  renderFusion('liveFusion', null);
}

async function poll(controller, failures = 0) {
  let problem = 'The live multimodal service is unreachable.';
  try {
    const response = await fetch('/api/state', {
      cache: 'no-store',
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(3500)]),
    });
    if (!response.ok) {
      const details = await response.json().catch(() => null);
      if (typeof details?.error === 'string') problem = details.error;
      throw new Error(`HTTP ${response.status}`);
    }
    const state = await response.json();
    if (controller.signal.aborted) return;
    failures = 0;
    snapshot = state;
    const source = response.headers.get('X-NeuroTwin-Live-Source');
    const modeLabel = source === 'preview' ? 'Backend preview · no device data' :
      source === 'devices' ? 'Local device backend' : 'External local backend';
    $('backendSource').hidden = false;
    $('backendSource').textContent = modeLabel;
    const message = source === 'preview' ? 'Backend connection verified. Start device mode for live inputs.' :
      state.note || 'Receiving local multimodal observations.';
    setConnection('Connected', 'good', message);
    $('backendTime').textContent = `Backend timestamp · ${state.timestamp_utc}`;
    renderModels('liveModels', state);
    renderFusion('liveFusion', state);
  } catch {
    if (controller.signal.aborted) return;
    failures += 1;
    snapshot = null;
    setConnection('Unavailable', 'warn', `${problem} Virtual replay is still available. Retrying…`);
    $('backendTime').textContent = '';
    $('backendSource').hidden = true;
    renderModels('liveModels', null);
    renderFusion('liveFusion', null);
  }
  if (!controller.signal.aborted) {
    const delay = failures ? Math.min(8000, 1000 * 2 ** (failures - 1)) : 500;
    pollTimer = setTimeout(() => poll(controller, failures), delay);
  }
}

function toggleConnection() {
  if (connectionController) {
    disconnect();
    return;
  }
  stopMedia();
  snapshot = null;
  connectionController = new AbortController();
  refreshMediaButtons();
  $('connect').textContent = 'Disconnect';
  setConnection('Connecting', 'neutral', 'Waiting for a response from the local service…');
  poll(connectionController);
}

function stopAlertSpeech() {
  if (!alertSpeech) return;
  alertSpeech = null;
  window.speechSynthesis.cancel();
}

function playAlertSpeech() {
  stopAlertSpeech();
  const status = $('voiceStatus');
  const fallback = 'Voice unavailable. Read the alert above.';
  if (!window.speechSynthesis || !window.SpeechSynthesisUtterance) {
    status.textContent = fallback;
    return;
  }

  const speech = new SpeechSynthesisUtterance(
    `Simulated caregiver alert. The virtual stimulus was recorded at the ${selected.name.toLowerCase()}. Please check in with the patient and confirm what they need.`,
  );
  speech.lang = 'en';
  speech.onstart = () => {
    if (alertSpeech === speech) status.textContent = 'Playing voice alert.';
  };
  speech.onend = () => {
    if (alertSpeech !== speech) return;
    alertSpeech = null;
    status.textContent = '';
  };
  speech.onerror = () => {
    if (alertSpeech !== speech) return;
    alertSpeech = null;
    status.textContent = fallback;
  };

  alertSpeech = speech;
  status.textContent = 'Starting voice alert…';
  try {
    window.speechSynthesis.speak(speech);
  } catch {
    alertSpeech = null;
    status.textContent = fallback;
  }
}

function renderCaregiverAlert() {
  const active = caregiverAlert === 'active';
  const baseline = caregiverAlert === 'baseline';
  $('patientMonitor').dataset.alert = caregiverAlert;
  $('caregiverAlert').dataset.state = caregiverAlert;
  $('caregiverAlert').hidden = baseline;
  const idleLabel = replayWithheld ? 'No decision' : 'Baseline';
  $('monitorStatus').textContent = baseline ? idleLabel : active ? 'Simulated alert' : 'Acknowledged';
  const idleTone = replayWithheld ? 'warn' : 'good';
  $('monitorStatus').dataset.tone = baseline ? idleTone : active ? 'alert' : 'neutral';
  $('simulateAlert').hidden = !baseline;
  $('runBaseline').hidden = !baseline;
  $('simulateAlert').disabled = Boolean(virtualRequest);
  $('runBaseline').disabled = Boolean(virtualRequest);
  $('acknowledgeAlert').hidden = !active;
  $('replayAlert').hidden = !active;
}

function clearCaregiverAlert() {
  cancelVirtualRequest();
  stopAlertSpeech();
  virtualSignal = null;
  nstfTraces.clear();
  $('replayPhase').textContent = 'Awaiting run';
  $('baselineEvidence').textContent = 'Pending';
  $('stimulusEvidence').textContent = 'Pending';
  setSpinalHandoff('');
  setRehearsalStatus('');
  $('virtualSignalStatus').textContent = '';
  caregiverAlert = 'baseline';
  replayWithheld = false;
  $('alertTrigger').textContent = '';
  $('alertSource').textContent = '';
  $('voiceStatus').textContent = '';
  renderCaregiverAlert();
}

function cancelVirtualRequest() {
  if (!virtualRequest) return;
  virtualRequest.abort();
  virtualRequest = null;
  if (spinalHandoff.endsWith('Checking inference service…')) {
    setSpinalHandoff('Synthetic spinal replay · Inference check interrupted');
  }
  if (!virtualSignal) $('virtualSignalStatus').textContent = '';
  $('replayPhase').textContent = 'Interrupted';
  if (rehearsalStatus && !rehearsalStatus.startsWith('Rehearsal complete')) {
    setRehearsalStatus('Rehearsal interrupted.');
  }
  renderCaregiverAlert();
}

function describeVirtualSignal(signal) {
  const scenario = signal.scenario === 'baseline' ? 'Baseline control' : 'Virtual stimulus';
  const outcome = signal.event_detected ? 'Event detected' : 'No event';
  return `Demo CNN trace · ${outcome} · ${scenario} · ${signal.gain}× gain · Score ${signal.score.toFixed(3)} / cutoff ${signal.cutoff.toFixed(2)}`;
}

function renderNstfTrace() {
  const baseline = nstfTraces.get('baseline');
  const stimulus = nstfTraces.get('stimulus');
  const trace = stimulus || baseline;
  $('nstfTrace').hidden = !trace;
  if (!trace) return false;
  const traces = [baseline, stimulus].filter(Boolean);
  const scale = Math.max(1, Math.ceil(Math.max(...traces.flatMap(
    ({ samples }) => samples.map(Math.abs),
  ))));
  $('nstfTraceLabel').textContent = `${trace.channel} · Synthetic NSTF input · 1,000 Hz · µV`;
  $('nstfOnsetLabel').textContent = stimulus ? 'Stimulus onset' : 'Reference onset';
  $('nstfTraceHigh').textContent = `+${scale}`;
  $('nstfTraceLow').textContent = `−${scale}`;
  for (const [series, name] of [[baseline, 'Baseline'], [stimulus, 'Stimulus']]) {
    const points = series?.samples.map((sample, index) => {
      const x = 38 + 362 * index / 500;
      const y = 74 - 54 * sample / scale;
      return `${x.toFixed(2)} ${y.toFixed(2)}`;
    });
    $(`nstf${name}Path`).setAttribute('d', points ? `M${points.join(' L')}` : '');
    $(`nstf${name}Legend`).hidden = !series;
  }
  return true;
}

function renderVirtualTrace() {
  const hasNstfTrace = renderNstfTrace();
  $('virtualTrace').hidden = !virtualSignal || hasNstfTrace;
  $('spinalHandoffResult').textContent = spinalHandoff;
  $('rehearsalResult').textContent = rehearsalStatus;
  $('rehearsalResult').hidden = !rehearsalStatus;
  $('virtualResult').textContent = hasNstfTrace
    ? 'One channel from the 37-channel window submitted to NSTF.'
    : virtualSignal ? describeVirtualSignal(virtualSignal) : 'Run a virtual signal test to capture a trace.';
  if (!virtualSignal || hasNstfTrace) return;

  for (const [id, samples] of [['inputTrace', virtualSignal.input], ['amplifiedTrace', virtualSignal.amplified]]) {
    const points = samples.map((sample, index) => {
      const x = (320 * index / (samples.length - 1)).toFixed(2);
      const y = (50 - 44 * sample).toFixed(2);
      return `${x} ${y}`;
    });
    $(id).setAttribute('d', `M${points.join(' L')}`);
  }
}

function setSpinalHandoff(message) {
  spinalHandoff = message;
  $('spinalHandoff').textContent = message;
}

async function checkSpinalHandoff(controller, scenario) {
  const label = 'Synthetic spinal replay · 37 channels × 500 samples';
  setSpinalHandoff(`${label} · Checking inference service…`);
  try {
    const response = await fetch('/api/spinal/replay', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scenario }),
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(2500)]),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const result = await response.json();
    if (controller.signal.aborted) return;
    if (result.source !== 'synthetic') throw new Error('Unexpected replay source');
    if (result.status === 'available' && Number.isFinite(result.score)) {
      const trace = result.trace;
      if (typeof trace?.channel === 'string' && trace.window_start_ms === -200 &&
          result.sampling_rate_hz === 1000 && result.units === 'uV' &&
          Array.isArray(trace.samples) && trace.samples.length === 500 &&
          trace.samples.every(Number.isFinite)) nstfTraces.set(scenario, trace);
      const score = `Experimental response score ${result.score.toFixed(3)}`;
      if (typeof result.event_detected !== 'boolean' || !Number.isFinite(result.decision_threshold)) {
        setSpinalHandoff(`${label} · ${score} · No alert decision supplied`);
        return null;
      }
      const outcome = result.event_detected ? 'Event detected' : 'No event';
      setSpinalHandoff(`${label} · ${score} · ${outcome} · NSTF cutoff ${result.decision_threshold.toFixed(2)}`);
      return { detected: result.event_detected, source: 'NSTF replay', score: result.score };
    }
    if (result.status === 'abstained') {
      setSpinalHandoff(`${label} · Model abstained · No alert issued`);
      return null;
    }
    if (result.status === 'unavailable' &&
        [undefined, 'endpoint_unavailable', 'service_unavailable'].includes(result.reason)) {
      setSpinalHandoff(`${label} · NSTF unavailable · Using demo CNN`);
      return { detected: virtualSignal.event_detected, source: 'Demo CNN fallback', score: virtualSignal.score };
    }
    setSpinalHandoff(`${label} · Incompatible response · No alert issued`);
    return null;
  } catch {
    if (!controller.signal.aborted) {
      setSpinalHandoff(`${label} · Replay bridge error · No alert issued`);
    }
    return null;
  }
}

function setRehearsalStatus(message) {
  rehearsalStatus = message;
  $('rehearsalStatus').textContent = message;
  $('rehearsalStatus').hidden = !message;
}

function waitForRehearsalFrame(milliseconds, signal) {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    function stop() {
      clearTimeout(timer);
      reject(signal.reason);
    }
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', stop);
      resolve();
    }, milliseconds);
    signal.addEventListener('abort', stop, { once: true });
  });
}

function recordReplayDecision(scenario, decision) {
  const label = decision?.detected ? 'Event detected' : 'No event';
  $(evidenceNodes[scenario]).textContent = decision
    ? `${label} · ${decision.score.toFixed(3)}`
    : 'No decision';
}

async function evaluateVirtualSignal(scenario, controller, rehearsal) {
  $('replayPhase').textContent = scenario === 'baseline' ? 'Sampling baseline' : 'Capturing stimulus';
  $(evidenceNodes[scenario]).textContent = 'Sampling…';
  $('virtualSignalStatus').textContent = '';
  if (rehearsal) await waitForRehearsalFrame(scenario === 'baseline' ? 1500 : 1000, controller.signal);
  $('replayPhase').textContent = 'Running inference';
  $(evidenceNodes[scenario]).textContent = 'In progress…';
  const response = await fetch('/api/virtual-signal', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ scenario }),
    signal: AbortSignal.any([controller.signal, AbortSignal.timeout(3000)]),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const signal = await response.json();
  if (controller.signal.aborted) return null;
  if (signal.source !== 'synthetic' || signal.scenario !== scenario ||
      typeof signal.event_detected !== 'boolean' ||
      !Number.isFinite(signal.score) || !Number.isFinite(signal.cutoff) ||
      ![signal.input, signal.amplified].every(samples =>
        Array.isArray(samples) && samples.length > 1 && samples.every(Number.isFinite))) {
    throw new Error('Invalid synthetic signal response');
  }

  virtualSignal = signal;
  const decision = await checkSpinalHandoff(controller, scenario);
  if (controller.signal.aborted) return null;
  if (decision?.source !== 'NSTF replay') $('virtualSignalStatus').textContent = describeVirtualSignal(signal);
  recordReplayDecision(scenario, decision);
  return decision;
}

async function runVirtualSignal(scenario, rehearsal = false) {
  if (!selected || virtualRequest) return;
  clearCaregiverAlert();
  if (step !== 3) go(3);

  const controller = new AbortController();
  virtualRequest = controller;
  renderCaregiverAlert();
  try {
    let baseline;
    if (rehearsal) {
      setRehearsalStatus('Rehearsal · Checking the baseline control…');
      baseline = await evaluateVirtualSignal('baseline', controller, true);
      if (controller.signal.aborted) return;
      if (!baseline || baseline.detected) {
        replayWithheld = true;
        $('replayPhase').textContent = 'Baseline check stopped';
        setRehearsalStatus(baseline
          ? 'Rehearsal stopped · The baseline control produced an event.'
          : 'Rehearsal stopped · The baseline control returned no decision.');
        return;
      }
      setRehearsalStatus('Rehearsal · Baseline stayed quiet. Running the stimulus…');
      setSpinalHandoff('');
    }

    const decision = await evaluateVirtualSignal(scenario, controller, rehearsal);
    if (controller.signal.aborted) return;
    replayWithheld = !decision;
    $('replayPhase').textContent = !decision ? 'Decision withheld' : decision.detected ? 'Event detected' : 'Monitoring';
    if (rehearsal) {
      if (decision?.source !== baseline.source) {
        replayWithheld = true;
        $('replayPhase').textContent = 'Decision withheld';
        setRehearsalStatus('Rehearsal stopped · The stimulus did not return a decision from the baseline model.');
        return;
      }
      const outcome = decision.detected ? 'Rehearsal complete' : 'Rehearsal failed · No stimulus event';
      setRehearsalStatus(`${outcome} · ${decision.source} · Baseline ${baseline.score.toFixed(3)} · Stimulus ${decision.score.toFixed(3)}`);
    }
    if (decision?.detected) {
      caregiverAlert = 'active';
      $('alertSource').textContent = `${decision.source} detected an event in the synthetic signal.`;
      $('alertTrigger').textContent = `${selected.name} · ${selected.segment}`;
      renderCaregiverAlert();
      $('acknowledgeAlert').focus({ preventScroll: true });
      playAlertSpeech();
    }
  } catch {
    if (!controller.signal.aborted) {
      replayWithheld = true;
      $('replayPhase').textContent = 'Signal test failed';
      $('virtualSignalStatus').textContent = 'The virtual signal test failed. Restart the frontend server or try again.';
      if (rehearsal) setRehearsalStatus('Rehearsal stopped · The signal test failed.');
    }
  } finally {
    if (virtualRequest === controller) {
      virtualRequest = null;
      renderCaregiverAlert();
    }
  }
}

function acknowledgeAlert() {
  if (caregiverAlert !== 'active') return;
  stopAlertSpeech();
  caregiverAlert = 'acknowledged';
  $('replayPhase').textContent = 'Caregiver acknowledged';
  renderCaregiverAlert();
  $('voiceStatus').textContent = 'Alert acknowledged.';
}

function drawMonitor(time) {
  const seconds = monitorTime === null ? 0 : (time - monitorTime) / 1000;
  monitorTime = time;
  virtualMonitor.advance(seconds);
  virtualMonitor.draw($('monitor'));
  if (time - monitorReadTime >= 1000) {
    monitorReadTime = time;
    const readings = virtualMonitor.readings();
    $('vitalPulse').textContent = readings.pulse;
    $('vitalSpo2').textContent = readings.spo2;
    $('vitalRespiration').textContent = readings.respiration;
    $('vitalPressure').textContent = readings.pressure;
    $('vitalTemperature').textContent = readings.temperature;
  }
  monitorFrame = requestAnimationFrame(drawMonitor);
}

$('hammer').addEventListener('click', () => setHammer(!armed));
$('reset').addEventListener('click', reset);
$('restart').addEventListener('click', reset);
$('nextStim').addEventListener('click', () => go(1));
$('capture').addEventListener('click', startMedia);
$('stop').addEventListener('click', stopMedia);
$('connect').addEventListener('click', toggleConnection);
for (const id of ['openLiveHome', 'openLiveFromReplay']) {
  $(id).addEventListener('click', () => {
    go(3, { live: true });
    if (!connectionController) toggleConnection();
  });
}
$('runVirtualSignal').addEventListener('click', () => runVirtualSignal('stimulus'));
$('runRehearsal').addEventListener('click', () => runVirtualSignal('stimulus', true));
$('simulateAlert').addEventListener('click', () => runVirtualSignal('stimulus'));
$('runBaseline').addEventListener('click', () => runVirtualSignal('baseline'));
$('acknowledgeAlert').addEventListener('click', acknowledgeAlert);
$('replayAlert').addEventListener('click', playAlertSpeech);
document.querySelectorAll('[data-go]').forEach((button) => {
  button.addEventListener('click', () => go(Number(button.dataset.go)));
});
window.addEventListener('pagehide', () => {
  cancelVirtualRequest();
  stopAlertSpeech();
  stopMedia();
  disconnect();
});
renderModels('liveModels', null);
renderFusion('liveFusion', null);
go(new URLSearchParams(window.location.search).get('view') === 'replay' ? 0 : -1);
