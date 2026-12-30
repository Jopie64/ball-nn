import './style.css';
import { DEFAULT_EVOLUTION_OPTIONS, GenerationStats } from './evolution';
import { Genome, createActivationSnapshot, createRandomGenome } from './nn';
import { renderChart, renderNetwork, renderSimulation } from './render';
import { Ball, DEFAULT_CONFIG, SimConfig, createBalls, mulberry32, stepSimulation } from './sim';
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
const statBest = document.getElementById('stat-best') as HTMLSpanElement;
const statAvg = document.getElementById('stat-avg') as HTMLSpanElement;
const statNow = document.getElementById('stat-now') as HTMLSpanElement;

let config: SimConfig = { ...DEFAULT_CONFIG };
let displaySeed = 12345;
let displayBalls: Ball[] = createBalls(config, displaySeed);
let selectedBallIndex = 0;
let currentGap = 0;
let running = true;
const snapshot = createActivationSnapshot();

// Latest best genome received from the training Web Worker
let bestGenome: Genome = createRandomGenome(mulberry32(42));
let generation = 0;
let bestFitness = 0;
let avgFitness = 0;
let history: GenerationStats[] = [];

const worker = new Worker(new URL('./trainer.worker.ts', import.meta.url), {
  type: 'module',
});

function postToWorker(msg: WorkerInMessage): void {
  worker.postMessage(msg);
}

worker.onmessage = (ev: MessageEvent<WorkerOutMessage>) => {
  const msg = ev.data;
  if (msg.type === 'generation') {
    generation = msg.generation;
    bestFitness = msg.bestFitness;
    avgFitness = msg.avgFitness;
    bestGenome = { weights: msg.bestWeights };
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
  nnTitle.textContent = `Brein van bal #${selectedBallIndex}`;
}

function updateStatsUI(): void {
  statGen.textContent = String(generation);
  statBest.textContent = `${bestFitness.toFixed(1)} px`;
  statAvg.textContent = `${avgFitness.toFixed(1)} px`;
  statNow.textContent = `${currentGap.toFixed(1)} px`;
}

function resetDisplayBalls(newSeed = false): void {
  if (newSeed) {
    displaySeed = Math.floor(Math.random() * 0xffffffff);
  }
  displayBalls = createBalls(config, displaySeed);
  if (selectedBallIndex >= displayBalls.length) {
    selectedBallIndex = 0;
    updateSelectedTitle();
  }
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
  config = { ...config, ballCount: clamped };
  postToWorker({ type: 'setConfig', config });
  updateControlLabels();
  resetDisplayBalls(true);
}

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
  config = { ...DEFAULT_CONFIG };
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
updateStatsUI();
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
    for (let s = 0; s < steps; s++) {
      currentGap = stepSimulation(
        displayBalls,
        config,
        bestGenome,
        snapshot,
        selectedBallIndex,
      );
    }
    statNow.textContent = `${currentGap.toFixed(1)} px`;
  }

  renderSimulation(simCtx, displayBalls, config, toggleDebug.checked, selectedBallIndex);
  renderNetwork(nnCtx, snapshot);

  requestAnimationFrame(frame);
}

requestAnimationFrame(frame);
