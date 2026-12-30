import {
  DEFAULT_EVOLUTION_OPTIONS,
  GenerationStats,
  TagTrainer,
  Trainer,
} from './evolution';
import { DEFAULT_CONFIG, SimConfig, SimMode } from './sim';

export type WorkerInMessage =
  | { type: 'init'; config: SimConfig; mutationRate: number; mutationScale: number }
  | { type: 'setConfig'; config: SimConfig }
  | { type: 'setMode'; mode: SimMode; config: SimConfig }
  | { type: 'setMutation'; rate: number; scale: number }
  | { type: 'setTurbo'; enabled: boolean }
  | { type: 'stepOnce' }
  | { type: 'reset'; seed: number };

export interface WorkerOutMessage {
  type: 'generation';
  mode: SimMode;
  generation: number;
  bestFitness: number;
  avgFitness: number;
  bestWeights: Float32Array;
  bestTaggerWeights?: Float32Array;
  bestTaggerFitness?: number;
  avgTaggerFitness?: number;
  history: GenerationStats[];
}

let mode: SimMode = DEFAULT_CONFIG.mode;
let spreadTrainer = new Trainer({ ...DEFAULT_CONFIG }, { ...DEFAULT_EVOLUTION_OPTIONS });
let tagTrainer = new TagTrainer({ ...DEFAULT_CONFIG, mode: 'tag' }, { ...DEFAULT_EVOLUTION_OPTIONS });
let turbo = false;
let loopTimer: ReturnType<typeof setTimeout> | null = null;

function postResult(): void {
  if (mode === 'tag') {
    const runnerWeights = new Float32Array(tagTrainer.bestRunnerGenome.weights);
    const taggerWeights = new Float32Array(tagTrainer.bestTaggerGenome.weights);
    const msg: WorkerOutMessage = {
      type: 'generation',
      mode: 'tag',
      generation: tagTrainer.generation,
      bestFitness: tagTrainer.bestRunnerFitness,
      avgFitness: tagTrainer.avgRunnerFitness,
      bestWeights: runnerWeights,
      bestTaggerWeights: taggerWeights,
      bestTaggerFitness: tagTrainer.bestTaggerFitness,
      avgTaggerFitness: tagTrainer.avgTaggerFitness,
      history: tagTrainer.history,
    };
    self.postMessage(msg, { transfer: [runnerWeights.buffer, taggerWeights.buffer] });
    return;
  }

  const weightsCopy = new Float32Array(spreadTrainer.bestGenome.weights);
  const msg: WorkerOutMessage = {
    type: 'generation',
    mode: 'spread',
    generation: spreadTrainer.generation,
    bestFitness: spreadTrainer.bestFitness,
    avgFitness: spreadTrainer.avgFitness,
    bestWeights: weightsCopy,
    history: spreadTrainer.history,
  };
  self.postMessage(msg, { transfer: [weightsCopy.buffer] });
}

function stepActive(): void {
  if (mode === 'tag') tagTrainer.stepGeneration();
  else spreadTrainer.stepGeneration();
}

function scheduleNext(): void {
  if (!turbo || loopTimer !== null) return;
  loopTimer = setTimeout(() => {
    loopTimer = null;
    if (!turbo) return;
    stepActive();
    postResult();
    scheduleNext();
  }, 0);
}

function stopLoop(): void {
  if (loopTimer !== null) {
    clearTimeout(loopTimer);
    loopTimer = null;
  }
}

self.onmessage = (ev: MessageEvent<WorkerInMessage>) => {
  const msg = ev.data;
  switch (msg.type) {
    case 'init': {
      stopLoop();
      mode = msg.config.mode;
      const opts = {
        ...DEFAULT_EVOLUTION_OPTIONS,
        mutationRate: msg.mutationRate,
        mutationScale: msg.mutationScale,
      };
      spreadTrainer = new Trainer({ ...msg.config, mode: 'spread' }, opts);
      tagTrainer = new TagTrainer({ ...msg.config, mode: 'tag' }, opts);
      postResult();
      scheduleNext();
      break;
    }
    case 'setMode':
      mode = msg.mode;
      spreadTrainer.setConfig({ ...msg.config, mode: 'spread' });
      tagTrainer.setConfig({ ...msg.config, mode: 'tag' });
      postResult();
      break;
    case 'setConfig':
      spreadTrainer.setConfig({ ...msg.config, mode: 'spread' });
      tagTrainer.setConfig({ ...msg.config, mode: 'tag' });
      break;
    case 'setMutation':
      spreadTrainer.setMutation(msg.rate, msg.scale);
      tagTrainer.setMutation(msg.rate, msg.scale);
      break;
    case 'setTurbo':
      turbo = msg.enabled;
      if (turbo) scheduleNext();
      else stopLoop();
      break;
    case 'stepOnce':
      stepActive();
      postResult();
      break;
    case 'reset':
      if (mode === 'tag') tagTrainer.reset(msg.seed);
      else spreadTrainer.reset(msg.seed);
      postResult();
      break;
  }
};
