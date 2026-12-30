import './style.css';
import { Trainer } from './evolution';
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
const speedSelect = document.getElementById('speed-select') as HTMLSelectElement;
const ballCountInput = document.getElementById('ball-count') as HTMLInputElement;
const ballCountVal = document.getElementById('ball-count-val') as HTMLSpanElement;
const toggleDebug = document.getElementById('toggle-debug') as HTMLInputElement;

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

ballCountInput.addEventListener('input', () => {
  const count = Number(ballCountInput.value);
  ballCountVal.textContent = String(count);
  config = { ...config, ballCount: count };
  trainer.setConfig(config);
  trainer.reset(Date.now());
  resetDisplayBalls(true);
  updateStatsUI();
  renderChart(chartCtx, trainer.history);
});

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
