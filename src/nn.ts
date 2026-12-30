export const INPUT_SIZE = 7;
export const HIDDEN_SIZE = 10;
export const OUTPUT_SIZE = 2;

export const INPUT_LABELS = [
  'sin(bal)',
  'cos(bal)',
  'nabij bal',
  'sin(muur)',
  'cos(muur)',
  'nabij muur',
  'snelheid',
] as const;

export const OUTPUT_LABELS = ['thrust', 'turn'] as const;

export interface Genome {
  /** Flat weights: W1 (INPUT*HIDDEN), b1 (HIDDEN), W2 (HIDDEN*OUTPUT), b2 (OUTPUT) */
  weights: Float32Array;
}

export interface ActivationSnapshot {
  inputs: Float32Array;
  hidden: Float32Array;
  outputs: Float32Array;
}

export const WEIGHT_COUNT =
  INPUT_SIZE * HIDDEN_SIZE +
  HIDDEN_SIZE +
  HIDDEN_SIZE * OUTPUT_SIZE +
  OUTPUT_SIZE;

function gaussian(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

export function createRandomGenome(rng: () => number): Genome {
  const weights = new Float32Array(WEIGHT_COUNT);
  const scale1 = Math.sqrt(2 / (INPUT_SIZE + HIDDEN_SIZE));
  const scale2 = Math.sqrt(2 / (HIDDEN_SIZE + OUTPUT_SIZE));

  let idx = 0;
  for (let i = 0; i < INPUT_SIZE * HIDDEN_SIZE; i++) {
    weights[idx++] = gaussian(rng) * scale1;
  }
  for (let i = 0; i < HIDDEN_SIZE; i++) {
    weights[idx++] = 0;
  }
  for (let i = 0; i < HIDDEN_SIZE * OUTPUT_SIZE; i++) {
    weights[idx++] = gaussian(rng) * scale2;
  }
  for (let i = 0; i < OUTPUT_SIZE; i++) {
    weights[idx++] = 0;
  }

  return { weights };
}

export function cloneGenome(g: Genome): Genome {
  return { weights: new Float32Array(g.weights) };
}

export function crossoverAndMutate(
  a: Genome,
  b: Genome,
  rng: () => number,
  mutationRate = 0.15,
  mutationScale = 0.35,
): Genome {
  const weights = new Float32Array(WEIGHT_COUNT);
  for (let i = 0; i < WEIGHT_COUNT; i++) {
    let w = rng() < 0.5 ? a.weights[i] : b.weights[i];
    if (rng() < mutationRate) {
      w += gaussian(rng) * mutationScale;
    } else if (rng() < 0.01) {
      // Occasional larger jump to escape local optima
      w += gaussian(rng) * mutationScale * 2.5;
    }
    weights[i] = w;
  }
  return { weights };
}

export function createActivationSnapshot(): ActivationSnapshot {
  return {
    inputs: new Float32Array(INPUT_SIZE),
    hidden: new Float32Array(HIDDEN_SIZE),
    outputs: new Float32Array(OUTPUT_SIZE),
  };
}

export function forward(
  genome: Genome,
  inputs: ArrayLike<number>,
  outHidden?: Float32Array,
  outOutputs?: Float32Array,
): [number, number] {
  const w = genome.weights;
  const h = outHidden ?? new Float32Array(HIDDEN_SIZE);

  const b1Offset = INPUT_SIZE * HIDDEN_SIZE;
  const w2Offset = b1Offset + HIDDEN_SIZE;
  const b2Offset = w2Offset + HIDDEN_SIZE * OUTPUT_SIZE;

  for (let j = 0; j < HIDDEN_SIZE; j++) {
    let sum = w[b1Offset + j];
    const row = j * INPUT_SIZE;
    for (let i = 0; i < INPUT_SIZE; i++) {
      sum += w[row + i] * inputs[i];
    }
    h[j] = Math.tanh(sum);
  }

  let out0 = w[b2Offset];
  let out1 = w[b2Offset + 1];
  for (let j = 0; j < HIDDEN_SIZE; j++) {
    out0 += w[w2Offset + j] * h[j];
    out1 += w[w2Offset + HIDDEN_SIZE + j] * h[j];
  }

  const t0 = Math.tanh(out0);
  const t1 = Math.tanh(out1);
  if (outOutputs) {
    outOutputs[0] = t0;
    outOutputs[1] = t1;
  }
  return [t0, t1];
}
