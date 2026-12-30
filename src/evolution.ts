import {
  Genome,
  cloneGenome,
  createRandomGenome,
  crossoverAndMutate,
} from './nn';
import { SimConfig, evaluateGenome, mulberry32 } from './sim';

export interface GenerationStats {
  gen: number;
  best: number;
  avg: number;
}

export interface EvolutionOptions {
  populationSize: number;
  eliteCount: number;
  scenariosPerGen: number;
  mutationRate: number;
  mutationScale: number;
}

export const DEFAULT_EVOLUTION_OPTIONS: EvolutionOptions = {
  populationSize: 36,
  eliteCount: 4,
  scenariosPerGen: 2,
  mutationRate: 0.16,
  mutationScale: 0.35,
};

export class Trainer {
  private rng: () => number;
  private population: Genome[];
  private fitnesses: number[];
  public generation = 0;
  public bestGenome: Genome;
  public bestFitness = 0;
  public avgFitness = 0;
  public history: GenerationStats[] = [];

  constructor(
    private config: SimConfig,
    private options: EvolutionOptions = DEFAULT_EVOLUTION_OPTIONS,
    seed = 42,
  ) {
    this.rng = mulberry32(seed);
    this.population = Array.from({ length: options.populationSize }, () =>
      createRandomGenome(this.rng),
    );
    this.fitnesses = new Array(options.populationSize).fill(0);
    this.bestGenome = cloneGenome(this.population[0]);
  }

  public setConfig(config: SimConfig): void {
    this.config = config;
  }

  public setMutation(rate: number, scale: number): void {
    this.options = { ...this.options, mutationRate: rate, mutationScale: scale };
  }

  public reset(seed = Date.now()): void {
    this.rng = mulberry32(seed);
    this.population = Array.from({ length: this.options.populationSize }, () =>
      createRandomGenome(this.rng),
    );
    this.fitnesses = new Array(this.options.populationSize).fill(0);
    this.generation = 0;
    this.bestGenome = cloneGenome(this.population[0]);
    this.bestFitness = 0;
    this.avgFitness = 0;
    this.history = [];
  }

  public stepGeneration(): GenerationStats {
    const seeds: number[] = [];
    for (let s = 0; s < this.options.scenariosPerGen; s++) {
      seeds.push(Math.floor(this.rng() * 0xffffffff));
    }

    let sum = 0;
    for (let i = 0; i < this.population.length; i++) {
      const f = evaluateGenome(this.population[i], this.config, seeds);
      this.fitnesses[i] = f;
      sum += f;
    }

    const order = this.population
      .map((_, idx) => idx)
      .sort((a, b) => this.fitnesses[b] - this.fitnesses[a]);

    const bestIdx = order[0];
    this.bestFitness = this.fitnesses[bestIdx];
    this.avgFitness = sum / this.population.length;
    this.bestGenome = cloneGenome(this.population[bestIdx]);

    const stats: GenerationStats = {
      gen: this.generation,
      best: this.bestFitness,
      avg: this.avgFitness,
    };
    this.history.push(stats);
    if (this.history.length > 300) {
      this.history.shift();
    }

    // Build next generation: elites + tournament-selected offspring
    const nextPop: Genome[] = [];
    for (let e = 0; e < this.options.eliteCount; e++) {
      nextPop.push(cloneGenome(this.population[order[e]]));
    }

    while (nextPop.length < this.options.populationSize) {
      const parentA = this.tournamentSelect(3);
      const parentB = this.tournamentSelect(3);
      nextPop.push(
        crossoverAndMutate(
          parentA,
          parentB,
          this.rng,
          this.options.mutationRate,
          this.options.mutationScale,
        ),
      );
    }

    this.population = nextPop;
    this.generation += 1;
    return stats;
  }

  private tournamentSelect(k: number): Genome {
    let bestIdx = Math.floor(this.rng() * this.population.length);
    let bestFit = this.fitnesses[bestIdx];
    for (let i = 1; i < k; i++) {
      const idx = Math.floor(this.rng() * this.population.length);
      if (this.fitnesses[idx] > bestFit) {
        bestFit = this.fitnesses[idx];
        bestIdx = idx;
      }
    }
    return this.population[bestIdx];
  }
}
