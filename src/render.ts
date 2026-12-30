import {
  ActivationSnapshot,
  HIDDEN_SIZE,
  INPUT_LABELS,
  INPUT_SIZE,
  OUTPUT_LABELS,
  OUTPUT_SIZE,
} from './nn';
import { GenerationStats } from './evolution';
import { Ball, SimConfig } from './sim';

export function renderSimulation(
  ctx: CanvasRenderingContext2D,
  balls: Ball[],
  config: SimConfig,
  showDebug: boolean,
  selectedIndex = 0,
): void {
  const { width, height } = config;

  // Background
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, width, height);

  // Subtle grid
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
  ctx.lineWidth = 1;
  const gridStep = 45;
  ctx.beginPath();
  for (let x = gridStep; x < width; x += gridStep) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
  }
  for (let y = gridStep; y < height; y += gridStep) {
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
  }
  ctx.stroke();

  // Debug: lines to nearest neighbor
  if (showDebug) {
    for (let i = 0; i < balls.length; i++) {
      const b = balls[i];
      if (b.nearestIndex < 0) continue;
      const other = balls[b.nearestIndex];
      const closeness = Math.max(0, Math.min(1, 1 - b.nearestGap / 220));
      const r = Math.round(60 + closeness * 195);
      const g = Math.round(210 - closeness * 150);
      ctx.strokeStyle = `rgba(${r}, ${g}, 90, 0.45)`;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(b.x, b.y);
      ctx.lineTo(other.x, other.y);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  // Balls
  for (let i = 0; i < balls.length; i++) {
    const b = balls[i];
    const cosH = Math.cos(b.angle);
    const sinH = Math.sin(b.angle);

    // Debug: thrust indicator
    if (showDebug && Math.abs(b.thrust) > 0.05) {
      const len = b.thrust * (b.radius + 18);
      ctx.strokeStyle = b.thrust > 0 ? '#38bdf8' : '#fb7185';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(b.x + cosH * b.radius, b.y + sinH * b.radius);
      ctx.lineTo(b.x + cosH * (b.radius + Math.abs(len) * 0.6) * Math.sign(b.thrust), b.y + sinH * (b.radius + Math.abs(len) * 0.6) * Math.sign(b.thrust));
      ctx.stroke();
    }

    // Body — uniform color per role, subtle highlight tint for selected ball
    const isSelected = i === selectedIndex;
    const isTagger = config.mode === 'tag' && b.isTagger;
    ctx.beginPath();
    ctx.arc(b.x, b.y, b.radius, 0, Math.PI * 2);
    if (isTagger) {
      ctx.fillStyle = isSelected ? '#fca5a5' : '#ef4444';
    } else {
      ctx.fillStyle = isSelected ? '#7dd3fc' : '#38bdf8';
    }
    ctx.fill();

    ctx.lineWidth = isSelected ? 2.5 : 1.5;
    ctx.strokeStyle = isSelected ? '#ffffff' : 'rgba(15, 23, 42, 0.65)';
    ctx.stroke();

    // Eye showing look direction
    const eyeDist = b.radius * 0.48;
    const eyeX = b.x + cosH * eyeDist;
    const eyeY = b.y + sinH * eyeDist;
    const eyeRadius = b.radius * 0.34;

    ctx.beginPath();
    ctx.arc(eyeX, eyeY, eyeRadius, 0, Math.PI * 2);
    ctx.fillStyle = '#f8fafc';
    ctx.fill();

    const pupilX = eyeX + cosH * (eyeRadius * 0.35);
    const pupilY = eyeY + sinH * (eyeRadius * 0.35);
    ctx.beginPath();
    ctx.arc(pupilX, pupilY, eyeRadius * 0.48, 0, Math.PI * 2);
    ctx.fillStyle = '#0f172a';
    ctx.fill();
  }
}

export function renderChart(
  ctx: CanvasRenderingContext2D,
  history: GenerationStats[],
): void {
  const { width, height } = ctx.canvas;
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, width, height);

  const padL = 36;
  const padR = 10;
  const padT = 10;
  const padB = 20;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  if (history.length === 0) {
    ctx.fillStyle = '#64748b';
    ctx.font = '12px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Wacht op eerste generatie…', width / 2, height / 2);
    return;
  }

  let minVal = 0;
  let maxVal = 50;
  for (const h of history) {
    if (h.best > maxVal) maxVal = h.best;
    if (h.taggerBest !== undefined && h.taggerBest > maxVal) maxVal = h.taggerBest;
    if (h.best < minVal) minVal = h.best;
    if (h.avg < minVal) minVal = h.avg;
    if (h.taggerBest !== undefined && h.taggerBest < minVal) minVal = h.taggerBest;
  }
  maxVal = Math.ceil(maxVal / 25) * 25;
  minVal = Math.floor(minVal / 25) * 25;
  const range = Math.max(25, maxVal - minVal);

  const toX = (i: number) =>
    history.length === 1
      ? padL + plotW * 0.5
      : padL + (i / (history.length - 1)) * plotW;
  const toY = (v: number) => padT + plotH - ((v - minVal) / range) * plotH;

  // Y labels
  ctx.fillStyle = '#94a3b8';
  ctx.font = '10px system-ui, sans-serif';
  ctx.textAlign = 'right';
  ctx.fillText(`${maxVal}`, padL - 4, padT + 8);
  ctx.fillText(`${minVal}`, padL - 4, padT + plotH);

  const hasTagger = history.some((h) => h.taggerBest !== undefined);

  if (!hasTagger) {
    // Avg line in spread mode
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    history.forEach((h, i) => {
      const x = toX(i);
      const y = toY(h.avg);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Best / runner line
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2;
  ctx.beginPath();
  history.forEach((h, i) => {
    const x = toX(i);
    const y = toY(h.best);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Tagger best line in tag mode
  if (hasTagger) {
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 2;
    ctx.beginPath();
    let started = false;
    history.forEach((h, i) => {
      if (h.taggerBest === undefined) return;
      const x = toX(i);
      const y = toY(h.taggerBest);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.stroke();
  }
}

function activationColor(v: number): string {
  const c = Math.max(-1, Math.min(1, v));
  if (c >= 0) {
    const a = 0.25 + c * 0.75;
    return `rgba(56, 189, 248, ${a.toFixed(2)})`;
  } else {
    const a = 0.25 + -c * 0.75;
    return `rgba(251, 113, 133, ${a.toFixed(2)})`;
  }
}

export function renderNetwork(
  ctx: CanvasRenderingContext2D,
  snap: ActivationSnapshot,
): void {
  const { width, height } = ctx.canvas;
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, width, height);

  const colX = [86, width * 0.54, width - 66];
  const nodeY = (count: number, idx: number) =>
    22 + ((height - 44) * idx) / Math.max(1, count - 1);

  // Subtle connections
  ctx.lineWidth = 0.8;
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
  for (let i = 0; i < INPUT_SIZE; i++) {
    for (let j = 0; j < HIDDEN_SIZE; j++) {
      ctx.beginPath();
      ctx.moveTo(colX[0], nodeY(INPUT_SIZE, i));
      ctx.lineTo(colX[1], nodeY(HIDDEN_SIZE, j));
      ctx.stroke();
    }
  }
  for (let j = 0; j < HIDDEN_SIZE; j++) {
    for (let k = 0; k < OUTPUT_SIZE; k++) {
      ctx.beginPath();
      ctx.moveTo(colX[1], nodeY(HIDDEN_SIZE, j));
      ctx.lineTo(colX[2], nodeY(OUTPUT_SIZE, k));
      ctx.stroke();
    }
  }

  ctx.font = '10px system-ui, sans-serif';

  // Input nodes
  for (let i = 0; i < INPUT_SIZE; i++) {
    const x = colX[0];
    const y = nodeY(INPUT_SIZE, i);
    const v = snap.inputs[i];
    ctx.beginPath();
    ctx.arc(x, y, 6.5, 0, Math.PI * 2);
    ctx.fillStyle = activationColor(v);
    ctx.fill();
    ctx.strokeStyle = '#475569';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = '#cbd5e1';
    ctx.textAlign = 'right';
    ctx.fillText(INPUT_LABELS[i], x - 11, y + 3);
  }

  // Hidden nodes
  for (let j = 0; j < HIDDEN_SIZE; j++) {
    const x = colX[1];
    const y = nodeY(HIDDEN_SIZE, j);
    ctx.beginPath();
    ctx.arc(x, y, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = activationColor(snap.hidden[j]);
    ctx.fill();
    ctx.strokeStyle = '#475569';
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  // Output nodes
  for (let k = 0; k < OUTPUT_SIZE; k++) {
    const x = colX[2];
    const y = nodeY(OUTPUT_SIZE, k);
    const v = snap.outputs[k];
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, Math.PI * 2);
    ctx.fillStyle = activationColor(v);
    ctx.fill();
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.fillStyle = '#f1f5f9';
    ctx.textAlign = 'left';
    ctx.fillText(`${OUTPUT_LABELS[k]} ${v.toFixed(2)}`, x + 12, y + 3);
  }
}
