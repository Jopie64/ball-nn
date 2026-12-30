import { DEFAULT_EVOLUTION_OPTIONS, GenerationStats, Trainer } from './evolution';
import { DEFAULT_CONFIG, SimConfig } from './sim';

export type WorkerInMessage =
  | { type: 'init'; config: SimConfig; mutationRate: number; mutationScale: number }
  | { type: 'setConfig'; config: SimConfig }
  | { type: 'setMutation'; rate: number; scale: number }
  | { type: 'setTurbo'; enabled: boolean }
  | { type: 'stepOnce' }
  | { type: 'reset'; seed: number };

export interface WorkerOutMessage {
  type: 'generation';
  generation: number;
  bestFitness: number;
  avgFitness: number;
  bestWeights: Float32Array;
  history: GenerationStats[];
}

let trainer = new Trainer({ ...DEFAULT_CONFIG }, { ...DEFAULT_EVOLUTION_OPTIONS });
let turbo = false;
let loopTimer: ReturnType<typeof setTimeout> | null = null;

function postResult(): void {
  const weightsCopy = new Float32Array(trainer.bestGenome.weights);
  const msg: WorkerOutMessage = {
    type: 'generation',
    generation: trainer.generation,
    bestFitness: trainer.bestFitness,
    avgFitness: trainer.avgFitness,
    bestWeights: weightsCopy,
    history: trainer.history,
  };
  self.postMessage(msg, { transfer: [weightsCopy.buffer] });
}

function scheduleNext(): void {
  if (!turbo || loopTimer !== null) return;
  // Yield briefly so incoming control messages (pause/reset/config) are processed promptly
  loopTimer = setTimeout(() => {
    loopTimer = null;
    if (!turbo) return;
    trainer.stepGeneration();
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
    case 'init':
      stopLoop();
      trainer = new Trainer(msg.config, {
        ...DEFAULT_EVOLUTION_OPTIONS,
        mutationRate: msg.mutationRate,
        mutationScale: msg.mutationScale,
      });
      // Compute initial generation immediately so stats aren't empty
      trainer.stepGeneration();
      postResult();
      scheduleNext();
      break;
    case 'setConfig':
      trainer.setConfig(msg.config);
      break;
    case 'setMutation':
      trainer.setMutation(msg.rate, msg.scale);
      break;
    case 'setTurbo':
      turbo = msg.enabled;
      if (turbo) scheduleNext();
      else stopLoop();
      break;
    case 'stepOnce':
      trainer.stepGeneration();
      postResult();
      break;
    case 'reset':
      trainer.reset(msg.seed);
      trainer.stepGeneration();
      postResult();
      break;
  }
};
