import './style.css';
import { DEFAULT_EVOLUTION_OPTIONS, GenerationStats } from './evolution';
import { Genome, createActivationSnapshot, createRandomGenome } from './nn';
import { renderChart, renderNetwork, renderSimulation } from './render';
import {
  Ball,
  DEFAULT_CONFIG,
  SimConfig,
  SimMode,
  TickMetrics,
  createBalls,
  createTagState,
  mulberry32,
  stepSimulation,
} from './sim';
import type { WorkerInMessage, WorkerOutMessage } from './trainer.worker';

const simCanvas = document.getElementById('sim-canvas') as HTMLCanvasElement;
const simCtx = simCanvas.getContext('2d')!;
const chartCanvas = document.getElementById('chart-canvas') as HTMLCanvasElement;
const chartCtx = chartCanvas.getContext('2d')!;
const nnCanvas = document.getElementById('nn-canvas') as HTMLCanvasElement;
const nnCtx = nnCanvas.getContext('2d')!;

const btnPlay = document.getElementById('btn-play') as HTMLButtonElement;
const btnNextGen = document.getElementById('btn-next-gen') as HTMLButtonElement;
const btnNewLayout = document.getElementById('btn-new-layout') as HTMLButtonElement;
const btnReset = document.getElementById('btn-reset') as HTMLButtonElement;
const btnDefaults = document.getElementById('btn-defaults') as HTMLButtonElement;
const modeSpreadBtn = document.getElementById('mode-spread') as HTMLButtonElement;
const modeTagBtn = document.getElementById('mode-tag') as HTMLButtonElement;
const modeSubtitle = document.getElementById('mode-subtitle') as HTMLParagraphElement;
const taggerControl = document.getElementById('tagger-control') as HTMLLabelElement;
const taggerInput = document.getElementById('tagger-input') as HTMLInputElement;
const taggerVal = document.getElementById('tagger-val') as HTMLSpanElement;
const speedSelect = document.getElementById('speed-select') as HTMLSelectElement;
const toggleDebug = document.getElementById('toggle-debug') as HTMLInputElement;

const ballCountInput = document.getElementById('ball-count') as HTMLInputElement;
const ballCountNum = document.getElementById('ball-count-num') as HTMLInputElement;
const nnTitle = document.getElementById('nn-title') as HTMLHeadingElement;
const radiusInput = document.getElementById('radius-input') as HTMLInputElement;
const radiusVal = document.getElementById('radius-val') as HTMLSpanElement;
const forceInput = document.getElementById('force-input') as HTMLInputElement;
const forceVal = document.getElementById('force-val') as HTMLSpanElement;
const massInput = document.getElementById('mass-input') as HTMLInputElement;
const massVal = document.getElementById('mass-val') as HTMLSpanElement;
const dragInput = document.getElementById('drag-input') as HTMLInputElement;
const dragVal = document.getElementById('drag-val') as HTMLSpanElement;
const turnInput = document.getElementById('turn-input') as HTMLInputElement;
const turnVal = document.getElementById('turn-val') as HTMLSpanElement;
const mutScaleInput = document.getElementById('mut-scale-input') as HTMLInputElement;
const mutScaleVal = document.getElementById('mut-scale-val') as HTMLSpanElement;
const mutRateInput = document.getElementById('mut-rate-input') as HTMLInputElement;
const mutRateVal = document.getElementById('mut-rate-val') as HTMLSpanElement;
const calcMaxSpeed = document.getElementById('calc-max-speed') as HTMLSpanElement;

const statGen = document.getElementById('stat-gen') as HTMLSpanElement;
const statBestLabel = document.getElementById('stat-best-label') as HTMLSpanElement;
const statAvgLabel = document.getElementById('stat-avg-label') as HTMLSpanElement;
const statNowLabel = document.getElementById('stat-now-label') as HTMLSpanElement;
const statBest = document.getElementById('stat-best') as HTMLSpanElement;
const statAvg = document.getElementById('stat-avg') as HTMLSpanElement;
const statNow = document.getElementById('stat-now') as HTMLSpanElement;
const chartLegend = document.getElementById('chart-legend') as HTMLDivElement;

let config: SimConfig = { ...DEFAULT_CONFIG };
let displaySeed = 12345;
let displayBalls: Ball[] = createBalls(config, displaySeed);
const displayTagState = createTagState();
const displayMetrics: TickMetrics = {
  meanGap: 0,
  taggerProxSum: 0,
  taggerTicks: 0,
  runnerGapSum: 0,
  runnerTicks: 0,
  tagsThisTick: 0,
};
let totalTagsInGame = 0;
let selectedBallIndex = 0;
let currentGap = 0;
let running = true;
const snapshot = createActivationSnapshot();

// Latest best genome(s) received from the training Web Worker
let bestGenome: Genome = createRandomGenome(mulberry32(42));
let bestTaggerGenome: Genome = createRandomGenome(mulberry32(1337));
let generation = 0;
let bestFitness = 0;
let avgFitness = 0;
let bestTaggerFitness = 0;
let history: GenerationStats[] = [];

const worker = new Worker(new URL('./trainer.worker.ts', import.meta.url), {
  type: 'module',
});

function postToWorker(msg: WorkerInMessage): void {
  worker.postMessage(msg);
}

worker.onmessage = (ev: MessageEvent<WorkerOutMessage>) => {
  const msg = ev.data;
  if (msg.type === 'generation' && msg.mode === config.mode) {
    generation = msg.generation;
    bestFitness = msg.bestFitness;
    avgFitness = msg.avgFitness;
    bestGenome = { weights: msg.bestWeights };
    if (msg.bestTaggerWeights) {
      bestTaggerGenome = { weights: msg.bestTaggerWeights };
    }
    if (msg.bestTaggerFitness !== undefined) {
      bestTaggerFitness = msg.bestTaggerFitness;
    }
    history = msg.history;
    updateStatsUI();
    renderChart(chartCtx, history);
  }
};

function syncTurboState(): void {
  postToWorker({
    type: 'setTurbo',
    enabled: running && speedSelect.value === 'turbo',
  });
}

function updateSelectedTitle(): void {
  if (config.mode === 'tag') {
    const b = displayBalls[selectedBallIndex];
    const role = b && b.isTagger ? 'tikker' : 'vluchter';
    nnTitle.textContent = `Brein van bal #${selectedBallIndex} · ${role}`;
  } else {
    nnTitle.textContent = `Brein van bal #${selectedBallIndex}`;
  }
}

function updateStatsUI(): void {
  statGen.textContent = String(generation);
  if (config.mode === 'tag') {
    statBestLabel.textContent = 'Beste vluchter';
    statAvgLabel.textContent = 'Beste tikker';
    statNowLabel.textContent = 'Tikken (dit spel)';
    statBest.textContent = bestFitness.toFixed(1);
    statAvg.textContent = bestTaggerFitness.toFixed(1);
    statNow.textContent = String(totalTagsInGame);
  } else {
    statBestLabel.textContent = 'Beste fitness';
    statAvgLabel.textContent = 'Gem. fitness';
    statNowLabel.textContent = 'Huidige afstand';
    statBest.textContent = `${bestFitness.toFixed(1)} px`;
    statAvg.textContent = `${avgFitness.toFixed(1)} px`;
    statNow.textContent = `${currentGap.toFixed(1)} px`;
  }
}

function updateModeUI(): void {
  const isTag = config.mode === 'tag';
  modeSpreadBtn.classList.toggle('active', !isTag);
  modeTagBtn.classList.toggle('active', isTag);
  taggerControl.classList.toggle('hidden', !isTag);
  modeSubtitle.textContent = isTag
    ? 'Co-evolutie: rode tikkers jagen op blauwe vluchters. Bij aanraking wisselen ze van rol (zonder kettingreactie).'
    : 'Gedeeld klein neuraal netwerk — doel: zo ver mogelijk bij de dichtstbijzijnde buur vandaan blijven.';
  chartLegend.innerHTML = isTag
    ? '<span class="leg-best">■ Vluchter</span><span class="leg-tagger">■ Tikker</span>'
    : '<span class="leg-best">■ Beste</span><span class="leg-avg">■ Gemiddeld</span>';
  updateSelectedTitle();
  updateStatsUI();
}

function switchMode(newMode: SimMode): void {
  if (config.mode === newMode) return;
  config = { ...config, mode: newMode };
  updateModeUI();
  resetDisplayBalls(true);
  postToWorker({ type: 'setMode', mode: newMode, config });
}

function resetDisplayBalls(newSeed = false): void {
  if (newSeed) {
    displaySeed = Math.floor(Math.random() * 0xffffffff);
  }
  displayBalls = createBalls(config, displaySeed);
  displayTagState.prevContacts.clear();
  displayTagState.currContacts.clear();
  displayTagState.swappedThisTick.clear();
  totalTagsInGame = 0;
  if (selectedBallIndex >= displayBalls.length) {
    selectedBallIndex = 0;
  }
  updateSelectedTitle();
}

simCanvas.addEventListener('click', (ev) => {
  const rect = simCanvas.getBoundingClientRect();
  const scaleX = simCanvas.width / rect.width;
  const scaleY = simCanvas.height / rect.height;
  const mx = (ev.clientX - rect.left) * scaleX;
  const my = (ev.clientY - rect.top) * scaleY;

  let hitIdx = -1;
  let bestDist = Infinity;
  for (let i = 0; i < displayBalls.length; i++) {
    const b = displayBalls[i];
    const d = Math.hypot(mx - b.x, my - b.y);
    if (d <= b.radius + 6 && d < bestDist) {
      bestDist = d;
      hitIdx = i;
    }
  }
  if (hitIdx >= 0) {
    selectedBallIndex = hitIdx;
    updateSelectedTitle();
  }
});

btnPlay.addEventListener('click', () => {
  running = !running;
  btnPlay.textContent = running ? 'Pauze' : 'Start';
  syncTurboState();
});

speedSelect.addEventListener('change', () => {
  syncTurboState();
});

btnNextGen.addEventListener('click', () => {
  postToWorker({ type: 'stepOnce' });
});

btnNewLayout.addEventListener('click', () => {
  resetDisplayBalls(true);
});

btnReset.addEventListener('click', () => {
  postToWorker({ type: 'reset', seed: Date.now() });
  resetDisplayBalls(true);
});

function updateControlLabels(): void {
  const currentMax = Number(ballCountInput.max) || 100;
  if (config.ballCount > currentMax) {
    ballCountInput.max = String(config.ballCount);
  }
  ballCountInput.value = String(config.ballCount);
  ballCountNum.value = String(config.ballCount);

  const maxTaggers = Math.max(1, config.ballCount - 1);
  taggerInput.max = String(maxTaggers);
  const clampedTaggers = Math.max(1, Math.min(maxTaggers, config.taggerCount));
  config.taggerCount = clampedTaggers;
  taggerInput.value = String(clampedTaggers);
  const pct = Math.round((clampedTaggers / config.ballCount) * 100);
  taggerVal.textContent = `${clampedTaggers} (${pct}%)`;

  radiusVal.textContent = `${config.ballRadius} px`;
  forceVal.textContent = String(config.maxForce);
  massVal.textContent = config.mass.toFixed(1);
  dragVal.textContent = config.drag.toFixed(1);
  turnVal.textContent = `${config.maxTurnRate.toFixed(1)} rad/s`;
  mutScaleVal.textContent = Number(mutScaleInput.value).toFixed(2);
  mutRateVal.textContent = `${Math.round(Number(mutRateInput.value) * 100)}%`;
  const maxSpeed = config.maxForce / (config.mass * config.drag);
  calcMaxSpeed.textContent = `${Math.round(maxSpeed)} px/s`;
}

function applyPhysicsToDisplayBalls(): void {
  for (const b of displayBalls) {
    b.radius = config.ballRadius;
    b.mass = config.mass;
  }
}

function setBallCount(raw: number, fromNumberInput: boolean): void {
  const clamped = Math.max(2, Math.round(raw || 2));
  if (fromNumberInput) {
    // Let the number input control the slider's maximum directly (no artificial cap at 100)
    ballCountInput.max = String(clamped);
  }
  // Keep tagger ratio near 50% if it was clamped out of bounds
  const nextTaggers = Math.max(1, Math.min(clamped - 1, Math.round(clamped * 0.5)));
  config = { ...config, ballCount: clamped, taggerCount: nextTaggers };
  postToWorker({ type: 'setConfig', config });
  updateControlLabels();
  resetDisplayBalls(true);
}

modeSpreadBtn.addEventListener('click', () => switchMode('spread'));
modeTagBtn.addEventListener('click', () => switchMode('tag'));

taggerInput.addEventListener('input', () => {
  config = { ...config, taggerCount: Number(taggerInput.value) };
  postToWorker({ type: 'setConfig', config });
  updateControlLabels();
  resetDisplayBalls(true);
});

ballCountInput.addEventListener('input', () => {
  setBallCount(Number(ballCountInput.value), false);
});

ballCountNum.addEventListener('change', () => {
  setBallCount(Number(ballCountNum.value), true);
});

radiusInput.addEventListener('input', () => {
  config = { ...config, ballRadius: Number(radiusInput.value) };
  postToWorker({ type: 'setConfig', config });
  applyPhysicsToDisplayBalls();
  updateControlLabels();
});

forceInput.addEventListener('input', () => {
  config = { ...config, maxForce: Number(forceInput.value) };
  postToWorker({ type: 'setConfig', config });
  updateControlLabels();
});

massInput.addEventListener('input', () => {
  config = { ...config, mass: Number(massInput.value) };
  postToWorker({ type: 'setConfig', config });
  applyPhysicsToDisplayBalls();
  updateControlLabels();
});

dragInput.addEventListener('input', () => {
  config = { ...config, drag: Number(dragInput.value) };
  postToWorker({ type: 'setConfig', config });
  updateControlLabels();
});

turnInput.addEventListener('input', () => {
  config = { ...config, maxTurnRate: Number(turnInput.value) };
  postToWorker({ type: 'setConfig', config });
  updateControlLabels();
});

mutScaleInput.addEventListener('input', () => {
  postToWorker({
    type: 'setMutation',
    rate: Number(mutRateInput.value),
    scale: Number(mutScaleInput.value),
  });
  updateControlLabels();
});

mutRateInput.addEventListener('input', () => {
  postToWorker({
    type: 'setMutation',
    rate: Number(mutRateInput.value),
    scale: Number(mutScaleInput.value),
  });
  updateControlLabels();
});

btnDefaults.addEventListener('click', () => {
  config = { ...DEFAULT_CONFIG, mode: config.mode };
  ballCountInput.max = '100';
  ballCountInput.value = String(config.ballCount);
  ballCountNum.value = String(config.ballCount);
  radiusInput.value = String(config.ballRadius);
  forceInput.value = String(config.maxForce);
  massInput.value = String(config.mass);
  dragInput.value = String(config.drag);
  turnInput.value = String(config.maxTurnRate);
  mutScaleInput.value = String(DEFAULT_EVOLUTION_OPTIONS.mutationScale);
  mutRateInput.value = String(DEFAULT_EVOLUTION_OPTIONS.mutationRate);
  postToWorker({ type: 'setConfig', config });
  postToWorker({
    type: 'setMutation',
    rate: DEFAULT_EVOLUTION_OPTIONS.mutationRate,
    scale: DEFAULT_EVOLUTION_OPTIONS.mutationScale,
  });
  applyPhysicsToDisplayBalls();
  resetDisplayBalls(true);
  updateControlLabels();
});

updateControlLabels();
updateModeUI();
renderChart(chartCtx, history);

// Initialize worker and start background training
postToWorker({
  type: 'init',
  config,
  mutationRate: Number(mutRateInput.value),
  mutationScale: Number(mutScaleInput.value),
});
syncTurboState();

function frame(): void {
  if (running) {
    const steps = speedSelect.value === '4' ? 4 : 1;
    let roleChanged = false;
    const prevSelectedIsTagger = displayBalls[selectedBallIndex]?.isTagger;
    for (let s = 0; s < steps; s++) {
      currentGap = stepSimulation(
        displayBalls,
        config,
        bestGenome,
        snapshot,
        selectedBallIndex,
        bestTaggerGenome,
        displayTagState,
        displayMetrics,
      );
      if (config.mode === 'tag') {
        totalTagsInGame += displayMetrics.tagsThisTick;
      }
    }
    if (config.mode === 'tag') {
      roleChanged = displayBalls[selectedBallIndex]?.isTagger !== prevSelectedIsTagger;
      if (roleChanged) updateSelectedTitle();
      statNow.textContent = String(totalTagsInGame);
    } else {
      statNow.textContent = `${currentGap.toFixed(1)} px`;
    }
  }

  renderSimulation(simCtx, displayBalls, config, toggleDebug.checked, selectedBallIndex);
  renderNetwork(nnCtx, snapshot);

  requestAnimationFrame(frame);
}

requestAnimationFrame(frame);
