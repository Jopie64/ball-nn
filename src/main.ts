import './style.css';
import { DEFAULT_EVOLUTION_OPTIONS, Trainer } from './evolution';
import { createActivationSnapshot } from './nn';
import { renderChart, renderNetwork, renderSimulation } from './render';
import { Ball, DEFAULT_CONFIG, SimConfig, createBalls, stepSimulation } from './sim';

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
const ballCountVal = document.getElementById('ball-count-val') as HTMLSpanElement;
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
const trainer = new Trainer(config);
let displaySeed = 12345;
let displayBalls: Ball[] = createBalls(config, displaySeed);
let displayTick = 0;
let currentGap = 0;
let running = true;
const snapshot = createActivationSnapshot();

function updateStatsUI(): void {
  statGen.textContent = String(trainer.generation);
  statBest.textContent = `${trainer.bestFitness.toFixed(1)} px`;
  statAvg.textContent = `${trainer.avgFitness.toFixed(1)} px`;
  statNow.textContent = `${currentGap.toFixed(1)} px`;
}

function resetDisplayBalls(newSeed = false): void {
  if (newSeed) {
    displaySeed = Math.floor(Math.random() * 0xffffffff);
  }
  displayBalls = createBalls(config, displaySeed);
  displayTick = 0;
}

btnPlay.addEventListener('click', () => {
  running = !running;
  btnPlay.textContent = running ? 'Pauze' : 'Start';
});

btnNextGen.addEventListener('click', () => {
  trainer.stepGeneration();
  resetDisplayBalls(false);
  updateStatsUI();
  renderChart(chartCtx, trainer.history);
});

btnNewLayout.addEventListener('click', () => {
  resetDisplayBalls(true);
});

btnReset.addEventListener('click', () => {
  trainer.reset(Date.now());
  resetDisplayBalls(true);
  updateStatsUI();
  renderChart(chartCtx, trainer.history);
});

function updateControlLabels(): void {
  ballCountVal.textContent = String(config.ballCount);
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

ballCountInput.addEventListener('input', () => {
  config = { ...config, ballCount: Number(ballCountInput.value) };
  trainer.setConfig(config);
  updateControlLabels();
  resetDisplayBalls(true);
});

radiusInput.addEventListener('input', () => {
  config = { ...config, ballRadius: Number(radiusInput.value) };
  trainer.setConfig(config);
  applyPhysicsToDisplayBalls();
  updateControlLabels();
});

forceInput.addEventListener('input', () => {
  config = { ...config, maxForce: Number(forceInput.value) };
  trainer.setConfig(config);
  updateControlLabels();
});

massInput.addEventListener('input', () => {
  config = { ...config, mass: Number(massInput.value) };
  trainer.setConfig(config);
  applyPhysicsToDisplayBalls();
  updateControlLabels();
});

dragInput.addEventListener('input', () => {
  config = { ...config, drag: Number(dragInput.value) };
  trainer.setConfig(config);
  updateControlLabels();
});

turnInput.addEventListener('input', () => {
  config = { ...config, maxTurnRate: Number(turnInput.value) };
  trainer.setConfig(config);
  updateControlLabels();
});

mutScaleInput.addEventListener('input', () => {
  trainer.setMutation(Number(mutRateInput.value), Number(mutScaleInput.value));
  updateControlLabels();
});

mutRateInput.addEventListener('input', () => {
  trainer.setMutation(Number(mutRateInput.value), Number(mutScaleInput.value));
  updateControlLabels();
});

btnDefaults.addEventListener('click', () => {
  config = { ...DEFAULT_CONFIG };
  ballCountInput.value = String(config.ballCount);
  radiusInput.value = String(config.ballRadius);
  forceInput.value = String(config.maxForce);
  massInput.value = String(config.mass);
  dragInput.value = String(config.drag);
  turnInput.value = String(config.maxTurnRate);
  mutScaleInput.value = String(DEFAULT_EVOLUTION_OPTIONS.mutationScale);
  mutRateInput.value = String(DEFAULT_EVOLUTION_OPTIONS.mutationRate);
  trainer.setConfig(config);
  trainer.setMutation(
    DEFAULT_EVOLUTION_OPTIONS.mutationRate,
    DEFAULT_EVOLUTION_OPTIONS.mutationScale,
  );
  applyPhysicsToDisplayBalls();
  resetDisplayBalls(true);
  updateControlLabels();
});

updateControlLabels();

// Evaluate initial generation so stats aren't empty
trainer.stepGeneration();
updateStatsUI();
renderChart(chartCtx, trainer.history);

function frame(): void {
  const speed = speedSelect.value;

  if (running) {
    if (speed === 'turbo') {
      trainer.stepGeneration();
      renderChart(chartCtx, trainer.history);
      // Advance preview balls a few ticks per frame so we watch the evolving brain live
      for (let s = 0; s < 2; s++) {
        currentGap = stepSimulation(displayBalls, config, trainer.bestGenome, snapshot);
        displayTick++;
        if (displayTick >= config.episodeTicks) {
          resetDisplayBalls(true);
        }
      }
    } else {
      const steps = Number(speed);
      for (let s = 0; s < steps; s++) {
        currentGap = stepSimulation(displayBalls, config, trainer.bestGenome, snapshot);
        displayTick++;
        if (displayTick >= config.episodeTicks) {
          resetDisplayBalls(true);
        }
      }
    }
    updateStatsUI();
  }

  renderSimulation(simCtx, displayBalls, config, toggleDebug.checked);
  renderNetwork(nnCtx, snapshot);

  requestAnimationFrame(frame);
}

requestAnimationFrame(frame);
