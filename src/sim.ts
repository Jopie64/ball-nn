import { ActivationSnapshot, INPUT_SIZE, forward } from './nn';

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export type SimMode = 'spread' | 'tag';

export interface SimConfig {
  mode: SimMode;
  width: number;
  height: number;
  ballCount: number;
  /** Number of taggers in 'tag' mode (clamped to [1, ballCount - 1]) */
  taggerCount: number;
  ballRadius: number;
  mass: number;
  /** Maximum thrust force in px·mass / s² */
  maxForce: number;
  /** Linear drag coefficient (1/s). Terminal speed = maxForce / (mass * drag). */
  drag: number;
  /** Maximum turn speed in rad/s */
  maxTurnRate: number;
  /** Wall/ball collision restitution (0 = inelastic, 1 = bouncy) */
  restitution: number;
  /** Fixed simulation timestep in seconds */
  dt: number;
  /** Ticks per fitness evaluation episode */
  episodeTicks: number;
}

export const DEFAULT_CONFIG: SimConfig = {
  mode: 'spread',
  width: 720,
  height: 540,
  ballCount: 6,
  taggerCount: 3,
  ballRadius: 18,
  mass: 1,
  maxForce: 480,
  drag: 2.2,
  maxTurnRate: 4.5,
  restitution: 0.65,
  dt: 1 / 60,
  episodeTicks: 600,
};

export interface Ball {
  x: number;
  y: number;
  vx: number;
  vy: number;
  angle: number;
  radius: number;
  mass: number;
  thrust: number;
  turn: number;
  isTagger: boolean;
  nearestIndex: number;
  /** Center-to-center distance minus both radii (surface gap, >= 0) */
  nearestGap: number;
  /** Nearest wall gap (distance from edge to wall) */
  wallGap: number;
  color: string;
}

export interface TagState {
  prevContacts: Set<number>;
  currContacts: Set<number>;
  swappedThisTick: Set<number>;
}

export function createTagState(): TagState {
  return {
    prevContacts: new Set<number>(),
    currContacts: new Set<number>(),
    swappedThisTick: new Set<number>(),
  };
}

export interface TickMetrics {
  meanGap: number;
  taggerProxSum: number;
  taggerTicks: number;
  runnerGapSum: number;
  runnerTicks: number;
  tagsThisTick: number;
}

const BALL_PALETTE = [
  '#38bdf8',
  '#a78bfa',
  '#fb7185',
  '#34d399',
  '#fbbf24',
  '#f472b6',
  '#60a5fa',
  '#4ade80',
  '#f97316',
  '#2dd4bf',
  '#c084fc',
  '#facc15',
];

export function createBalls(config: SimConfig, seed: number): Ball[] {
  const rng = mulberry32(seed);
  const balls: Ball[] = [];
  const margin = config.ballRadius + 12;

  const clampedTaggers =
    config.mode === 'tag' && config.ballCount >= 2
      ? Math.max(1, Math.min(config.ballCount - 1, config.taggerCount))
      : 0;

  for (let i = 0; i < config.ballCount; i++) {
    let x = config.width * 0.5;
    let y = config.height * 0.5;

    // Rejection-sample non-overlapping start positions
    for (let attempt = 0; attempt < 200; attempt++) {
      const cx = margin + rng() * (config.width - margin * 2);
      const cy = margin + rng() * (config.height - margin * 2);
      let ok = true;
      for (const other of balls) {
        const dx = cx - other.x;
        const dy = cy - other.y;
        const minDist = config.ballRadius * 2 + 4;
        if (dx * dx + dy * dy < minDist * minDist) {
          ok = false;
          break;
        }
      }
      x = cx;
      y = cy;
      if (ok) break;
    }

    balls.push({
      x,
      y,
      vx: 0,
      vy: 0,
      angle: rng() * Math.PI * 2,
      radius: config.ballRadius,
      mass: config.mass,
      thrust: 0,
      turn: 0,
      isTagger: i < clampedTaggers,
      nearestIndex: -1,
      nearestGap: 0,
      wallGap: 0,
      color: BALL_PALETTE[i % BALL_PALETTE.length],
    });
  }

  updateNearestMetrics(balls, config);
  return balls;
}

function updateNearestMetrics(balls: Ball[], config: SimConfig): void {
  const n = balls.length;
  const tagMode = config.mode === 'tag';
  for (let i = 0; i < n; i++) {
    const a = balls[i];
    let bestIdx = -1;
    let bestGap = Infinity;

    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const b = balls[j];
      if (tagMode && b.isTagger === a.isTagger) continue;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.hypot(dx, dy);
      const gap = Math.max(0, dist - a.radius - b.radius);
      if (gap < bestGap) {
        bestGap = gap;
        bestIdx = j;
      }
    }

    a.nearestIndex = bestIdx;
    a.nearestGap = bestIdx === -1 ? 0 : bestGap;

    const dLeft = a.x - a.radius;
    const dRight = config.width - a.radius - a.x;
    const dTop = a.y - a.radius;
    const dBottom = config.height - a.radius - a.y;
    a.wallGap = Math.max(0, Math.min(dLeft, dRight, dTop, dBottom));
  }
}

function computeInputs(
  ball: Ball,
  balls: Ball[],
  config: SimConfig,
  out: Float32Array,
): void {
  const cosH = Math.cos(ball.angle);
  const sinH = Math.sin(ball.angle);
  const diag = Math.hypot(config.width, config.height);
  const halfMin = Math.min(config.width, config.height) * 0.5;
  const maxSpeed = config.maxForce / (ball.mass * config.drag);

  // Nearest ball (egocentric)
  if (ball.nearestIndex >= 0) {
    const other = balls[ball.nearestIndex];
    const dx = other.x - ball.x;
    const dy = other.y - ball.y;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len;
    const uy = dy / len;
    // Rotate world unit vector into ball's local frame
    const localForward = ux * cosH + uy * sinH;
    const localSide = -ux * sinH + uy * cosH;
    out[0] = localSide; // sin(relAngle)
    out[1] = localForward; // cos(relAngle)
    out[2] = 1 - Math.min(1, ball.nearestGap / (diag * 0.6));
  } else {
    out[0] = 0;
    out[1] = 1;
    out[2] = 0;
  }

  // Nearest wall direction (world vector pointing toward the wall)
  const dLeft = ball.x - ball.radius;
  const dRight = config.width - ball.radius - ball.x;
  const dTop = ball.y - ball.radius;
  const dBottom = config.height - ball.radius - ball.y;
  const minWall = Math.min(dLeft, dRight, dTop, dBottom);

  let wx = 0;
  let wy = 0;
  if (minWall === dLeft) wx = -1;
  else if (minWall === dRight) wx = 1;
  else if (minWall === dTop) wy = -1;
  else wy = 1;

  out[3] = -wx * sinH + wy * cosH; // sin(relAngle to wall)
  out[4] = wx * cosH + wy * sinH; // cos(relAngle to wall)
  out[5] = 1 - Math.min(1, Math.max(0, minWall) / halfMin);

  // Forward velocity component relative to terminal speed
  const forwardSpeed = ball.vx * cosH + ball.vy * sinH;
  out[6] = Math.max(-1, Math.min(1, forwardSpeed / (maxSpeed || 1)));
}

const scratchInputs = new Float32Array(INPUT_SIZE);

export function stepSimulation(
  balls: Ball[],
  config: SimConfig,
  genome: Parameters<typeof forward>[0],
  snapshot?: ActivationSnapshot,
  selectedIndex = 0,
  taggerGenome?: Parameters<typeof forward>[0],
  tagState?: TagState,
  outMetrics?: TickMetrics,
): number {
  const { dt, maxForce, drag, maxTurnRate, restitution, width, height, mode } = config;
  const tagMode = mode === 'tag' && !!taggerGenome;
  const n = balls.length;

  // 1. Sense & think (simultaneous using current tick state)
  for (let i = 0; i < n; i++) {
    const ball = balls[i];
    const isSnap = snapshot && i === selectedIndex;
    const inp = isSnap ? snapshot.inputs : scratchInputs;
    computeInputs(ball, balls, config, inp);
    const activeGenome = tagMode && ball.isTagger ? taggerGenome! : genome;
    const [thrust, turn] = isSnap
      ? forward(activeGenome, inp, snapshot.hidden, snapshot.outputs)
      : forward(activeGenome, inp);
    ball.thrust = thrust;
    ball.turn = turn;
  }

  // 2. Apply forces, drag, rotation and integrate
  const damping = Math.max(0, 1 - drag * dt);
  for (let i = 0; i < n; i++) {
    const b = balls[i];
    b.angle += b.turn * maxTurnRate * dt;
    const fx = Math.cos(b.angle) * b.thrust * maxForce;
    const fy = Math.sin(b.angle) * b.thrust * maxForce;
    b.vx = (b.vx + (fx / b.mass) * dt) * damping;
    b.vy = (b.vy + (fy / b.mass) * dt) * damping;
    b.x += b.vx * dt;
    b.y += b.vy * dt;
  }

  // 3. Ball-ball overlap separation, elastic impulse & edge-triggered tag role swap
  let tagsThisTick = 0;
  if (tagMode && tagState) {
    tagState.currContacts.clear();
    tagState.swappedThisTick.clear();
  }

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const a = balls[i];
      const b = balls[j];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const minDist = a.radius + b.radius;
      const distSq = dx * dx + dy * dy;

      // Slight contact tolerance so resting/touching pairs don't flicker
      if (tagMode && tagState && distSq <= (minDist + 1.5) * (minDist + 1.5)) {
        const pairKey = i * 65536 + j;
        tagState.currContacts.add(pairKey);
        if (
          a.isTagger !== b.isTagger &&
          !tagState.prevContacts.has(pairKey) &&
          !tagState.swappedThisTick.has(i) &&
          !tagState.swappedThisTick.has(j)
        ) {
          a.isTagger = !a.isTagger;
          b.isTagger = !b.isTagger;
          tagState.swappedThisTick.add(i);
          tagState.swappedThisTick.add(j);
          tagsThisTick++;
        }
      }

      if (distSq < minDist * minDist) {
        let dist = Math.sqrt(distSq);
        let nx = 1;
        let ny = 0;
        if (dist > 1e-6) {
          nx = dx / dist;
          ny = dy / dist;
        } else {
          dist = 0;
        }

        const invMassA = 1 / a.mass;
        const invMassB = 1 / b.mass;
        const invMassSum = invMassA + invMassB;

        const overlap = minDist - dist;
        const corr = overlap / invMassSum;
        a.x -= nx * corr * invMassA;
        a.y -= ny * corr * invMassA;
        b.x += nx * corr * invMassB;
        b.y += ny * corr * invMassB;

        const rvx = b.vx - a.vx;
        const rvy = b.vy - a.vy;
        const velAlongNormal = rvx * nx + rvy * ny;
        if (velAlongNormal < 0) {
          const impulse = (-(1 + restitution) * velAlongNormal) / invMassSum;
          a.vx -= impulse * nx * invMassA;
          a.vy -= impulse * ny * invMassA;
          b.vx += impulse * nx * invMassB;
          b.vy += impulse * ny * invMassB;
        }
      }
    }
  }

  if (tagMode && tagState) {
    const tmp = tagState.prevContacts;
    tagState.prevContacts = tagState.currContacts;
    tagState.currContacts = tmp;
  }

  // 4. Keep balls strictly inside field boundaries
  for (let i = 0; i < n; i++) {
    const b = balls[i];
    if (b.x < b.radius) {
      b.x = b.radius;
      if (b.vx < 0) b.vx = -b.vx * restitution;
    } else if (b.x > width - b.radius) {
      b.x = width - b.radius;
      if (b.vx > 0) b.vx = -b.vx * restitution;
    }
    if (b.y < b.radius) {
      b.y = b.radius;
      if (b.vy < 0) b.vy = -b.vy * restitution;
    } else if (b.y > height - b.radius) {
      b.y = height - b.radius;
      if (b.vy > 0) b.vy = -b.vy * restitution;
    }
  }

  // 5. Update nearest-neighbor distances and return mean gap for this tick
  updateNearestMetrics(balls, config);
  if (n < 2) return 0;

  let gapSum = 0;
  let taggerProxSum = 0;
  let taggerTicks = 0;
  let runnerGapSum = 0;
  let runnerTicks = 0;
  const maxRef = Math.hypot(width, height) * 0.6;

  for (let i = 0; i < n; i++) {
    const b = balls[i];
    gapSum += b.nearestGap;
    if (b.isTagger) {
      taggerProxSum += Math.max(0, maxRef - b.nearestGap);
      taggerTicks++;
    } else {
      runnerGapSum += b.nearestGap;
      runnerTicks++;
    }
  }

  const meanGap = gapSum / n;
  if (outMetrics) {
    outMetrics.meanGap = meanGap;
    outMetrics.taggerProxSum = taggerProxSum;
    outMetrics.taggerTicks = taggerTicks;
    outMetrics.runnerGapSum = runnerGapSum;
    outMetrics.runnerTicks = runnerTicks;
    outMetrics.tagsThisTick = tagsThisTick;
  }
  return meanGap;
}

export function evaluateGenome(
  genome: Parameters<typeof forward>[0],
  config: SimConfig,
  seeds: readonly number[],
): number {
  let total = 0;
  for (const seed of seeds) {
    const balls = createBalls(config, seed);
    let episodeSum = 0;
    for (let t = 0; t < config.episodeTicks; t++) {
      episodeSum += stepSimulation(balls, config, genome);
    }
    total += episodeSum / config.episodeTicks;
  }
  return total / seeds.length;
}

export function evaluateTagPair(
  runnerGenome: Parameters<typeof forward>[0],
  taggerGenome: Parameters<typeof forward>[0],
  config: SimConfig,
  seeds: readonly number[],
): { runnerFitness: number; taggerFitness: number } {
  const tagState = createTagState();
  const metrics: TickMetrics = {
    meanGap: 0,
    taggerProxSum: 0,
    taggerTicks: 0,
    runnerGapSum: 0,
    runnerTicks: 0,
    tagsThisTick: 0,
  };

  let runnerTotal = 0;
  let taggerTotal = 0;
  const tagBonusPerEvent = 120 / Math.max(1, config.ballCount);

  for (const seed of seeds) {
    const balls = createBalls(config, seed);
    tagState.prevContacts.clear();
    tagState.currContacts.clear();
    tagState.swappedThisTick.clear();

    let tProxSum = 0;
    let tTicks = 0;
    let rGapSum = 0;
    let rTicks = 0;
    let tags = 0;

    for (let t = 0; t < config.episodeTicks; t++) {
      stepSimulation(
        balls,
        config,
        runnerGenome,
        undefined,
        0,
        taggerGenome,
        tagState,
        metrics,
      );
      tProxSum += metrics.taggerProxSum;
      tTicks += metrics.taggerTicks;
      rGapSum += metrics.runnerGapSum;
      rTicks += metrics.runnerTicks;
      tags += metrics.tagsThisTick;
    }

    const rAvg = rTicks > 0 ? rGapSum / rTicks : 0;
    const tAvg = tTicks > 0 ? tProxSum / tTicks : 0;
    runnerTotal += rAvg - tags * tagBonusPerEvent;
    taggerTotal += tAvg + tags * tagBonusPerEvent;
  }

  return {
    runnerFitness: runnerTotal / seeds.length,
    taggerFitness: taggerTotal / seeds.length,
  };
}
