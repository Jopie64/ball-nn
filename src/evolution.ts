import {
  Genome,
  cloneGenome,
  createRandomGenome,
  crossoverAndMutate,
} from './nn';
import { SimConfig, evaluateGenome, evaluateTagPair, mulberry32 } from './sim';

export interface GenerationStats {
  gen: number;
  best: number;
  avg: number;
  /** Optional second series used in 'tag' mode (tagger best fitness) */
  taggerBest?: number;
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

export class TagTrainer {
  private rng: () => number;
  private runners: Genome[];
  private taggers: Genome[];
  private runnerFitnesses: number[];
  private taggerFitnesses: number[];
  public generation = 0;
  public bestRunnerGenome: Genome;
  public bestTaggerGenome: Genome;
  public bestRunnerFitness = 0;
  public avgRunnerFitness = 0;
  public bestTaggerFitness = 0;
  public avgTaggerFitness = 0;
  public history: GenerationStats[] = [];

  constructor(
    private config: SimConfig,
    private options: EvolutionOptions = DEFAULT_EVOLUTION_OPTIONS,
    seed = 1337,
  ) {
    this.rng = mulberry32(seed);
    this.runners = Array.from({ length: options.populationSize }, () =>
      createRandomGenome(this.rng),
    );
    this.taggers = Array.from({ length: options.populationSize }, () =>
      createRandomGenome(this.rng),
    );
    this.runnerFitnesses = new Array(options.populationSize).fill(0);
    this.taggerFitnesses = new Array(options.populationSize).fill(0);
    this.bestRunnerGenome = cloneGenome(this.runners[0]);
    this.bestTaggerGenome = cloneGenome(this.taggers[0]);
  }

  public setConfig(config: SimConfig): void {
    this.config = config;
  }

  public setMutation(rate: number, scale: number): void {
    this.options = { ...this.options, mutationRate: rate, mutationScale: scale };
  }

  public reset(seed = Date.now()): void {
    this.rng = mulberry32(seed);
    this.runners = Array.from({ length: this.options.populationSize }, () =>
      createRandomGenome(this.rng),
    );
    this.taggers = Array.from({ length: this.options.populationSize }, () =>
      createRandomGenome(this.rng),
    );
    this.runnerFitnesses = new Array(this.options.populationSize).fill(0);
    this.taggerFitnesses = new Array(this.options.populationSize).fill(0);
    this.generation = 0;
    this.bestRunnerGenome = cloneGenome(this.runners[0]);
    this.bestTaggerGenome = cloneGenome(this.taggers[0]);
    this.bestRunnerFitness = 0;
    this.avgRunnerFitness = 0;
    this.bestTaggerFitness = 0;
    this.avgTaggerFitness = 0;
    this.history = [];
  }

  public stepGeneration(): GenerationStats {
    const seeds: number[] = [];
    for (let s = 0; s < this.options.scenariosPerGen; s++) {
      seeds.push(Math.floor(this.rng() * 0xffffffff));
    }

    const prevBestTagger = cloneGenome(this.bestTaggerGenome);
    const prevBestRunner = cloneGenome(this.bestRunnerGenome);

    let rSum = 0;
    for (let i = 0; i < this.runners.length; i++) {
      const { runnerFitness } = evaluateTagPair(
        this.runners[i],
        prevBestTagger,
        this.config,
        seeds,
      );
      this.runnerFitnesses[i] = runnerFitness;
      rSum += runnerFitness;
    }

    let tSum = 0;
    for (let i = 0; i < this.taggers.length; i++) {
      const { taggerFitness } = evaluateTagPair(
        prevBestRunner,
        this.taggers[i],
        this.config,
        seeds,
      );
      this.taggerFitnesses[i] = taggerFitness;
      tSum += taggerFitness;
    }

    const rOrder = this.runners
      .map((_, idx) => idx)
      .sort((a, b) => this.runnerFitnesses[b] - this.runnerFitnesses[a]);
    const tOrder = this.taggers
      .map((_, idx) => idx)
      .sort((a, b) => this.taggerFitnesses[b] - this.taggerFitnesses[a]);

    this.bestRunnerFitness = this.runnerFitnesses[rOrder[0]];
    this.avgRunnerFitness = rSum / this.runners.length;
    this.bestRunnerGenome = cloneGenome(this.runners[rOrder[0]]);

    this.bestTaggerFitness = this.taggerFitnesses[tOrder[0]];
    this.avgTaggerFitness = tSum / this.taggers.length;
    this.bestTaggerGenome = cloneGenome(this.taggers[tOrder[0]]);

    const stats: GenerationStats = {
      gen: this.generation,
      best: this.bestRunnerFitness,
      avg: this.avgRunnerFitness,
      taggerBest: this.bestTaggerFitness,
    };
    this.history.push(stats);
    if (this.history.length > 300) {
      this.history.shift();
    }

    this.runners = this.evolvePop(this.runners, this.runnerFitnesses, rOrder);
    this.taggers = this.evolvePop(this.taggers, this.taggerFitnesses, tOrder);
    this.generation += 1;
    return stats;
  }

  private evolvePop(pop: Genome[], fits: number[], order: number[]): Genome[] {
    const nextPop: Genome[] = [];
    for (let e = 0; e < this.options.eliteCount; e++) {
      nextPop.push(cloneGenome(pop[order[e]]));
    }
    while (nextPop.length < this.options.populationSize) {
      const a = this.tournamentSelectPop(pop, fits, 3);
      const b = this.tournamentSelectPop(pop, fits, 3);
      nextPop.push(
        crossoverAndMutate(
          a,
          b,
          this.rng,
          this.options.mutationRate,
          this.options.mutationScale,
        ),
      );
    }
    return nextPop;
  }

  private tournamentSelectPop(pop: Genome[], fits: number[], k: number): Genome {
    let bestIdx = Math.floor(this.rng() * pop.length);
    let bestFit = fits[bestIdx];
    for (let i = 1; i < k; i++) {
      const idx = Math.floor(this.rng() * pop.length);
      if (fits[idx] > bestFit) {
        bestFit = fits[idx];
        bestIdx = idx;
      }
    }
    return pop[bestIdx];
  }
}
