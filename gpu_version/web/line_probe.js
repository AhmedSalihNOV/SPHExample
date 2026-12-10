// Interactive Shift + LMB Line Profile Measurement Tool
// Samples exact Shepard-normalized SPH fields along a user-dragged world-space
// line segment and renders an opaque floating profile graph directly above it.

import {
  evaluateKernelProbe,
  projectWorldToScreen,
} from "./kernel_probe.js";

export const LINE_PROBE_PROPERTIES = [
  { key: "speed",      label: "Speed ‖v‖",        short: "‖v‖",   unit: "m/s",   color: "#38bdf8" },
  { key: "pressure",   label: "Pressure P",       short: "P",     unit: "Pa",    color: "#f59e0b" },
  { key: "density",    label: "Density ρ",        short: "ρ",     unit: "kg/m³", color: "#22c55e" },
  { key: "vx",         label: "Velocity X",       short: "vₓ",    unit: "m/s",   color: "#60a5fa" },
  { key: "vy",         label: "Velocity Y",       short: "vᵧ",    unit: "m/s",   color: "#a78bfa" },
  { key: "vz",         label: "Velocity Z",       short: "v_z",   unit: "m/s",   color: "#f472b6" },
  { key: "vorticity",  label: "Vorticity ω",      short: "ω",     unit: "1/s",   color: "#fb7185" },
  { key: "divergence", label: "Divergence ∇·v",   short: "∇·v",   unit: "1/s",   color: "#34d399" },
  { key: "shepardSum", label: "Completeness ΣWV", short: "ΣWV",   unit: "",      color: "#cbd5e1" },
];

export function getLinePropertyMeta(propKey) {
  return LINE_PROBE_PROPERTIES.find((p) => p.key === propKey) || LINE_PROBE_PROPERTIES[0];
}

export function extractProbeProperty(sample, propKey) {
  if (!sample) return NaN;
  switch (propKey) {
    case "speed":      return sample.speed;
    case "pressure":   return sample.pressure;
    case "density":    return sample.density;
    case "vx":         return sample.velocity ? sample.velocity[0] : NaN;
    case "vy":         return sample.velocity ? sample.velocity[1] : NaN;
    case "vz":         return sample.velocity ? sample.velocity[2] : NaN;
    case "vorticity":  return sample.vorticity;
    case "divergence": return sample.divergence;
    case "shepardSum": return sample.shepardSum;
    default:           return sample.speed;
  }
}

function formatCompact(v) {
  if (!Number.isFinite(v)) return "--";
  const av = Math.abs(v);
  if (av === 0) return "0";
  if (av >= 1e5 || (av > 0 && av < 1e-3)) return v.toExponential(2);
  if (av >= 1000) return v.toFixed(1);
  if (av >= 10) return v.toFixed(2);
  return v.toFixed(3);
}

/**
 * Evaluate an SPH property profile along the world-space line segment [startPos, endPos].
 */
export function evaluateLineProfile(frame, simInit, startPos, endPos, options = {}) {
  const sampleCount = Math.max(8, Math.min(256, Math.round(options.sampleCount || 72)));
  const propKey = options.property || "speed";
  const fluidOnly = options.fluidOnly !== undefined ? Boolean(options.fluidOnly) : true;
  const supportScale = options.supportScale || 1.0;

  const ax = startPos[0] || 0;
  const ay = startPos[1] || 0;
  const az = startPos[2] || 0;
  const bx = endPos[0] || 0;
  const by = endPos[1] || 0;
  const bz = endPos[2] || 0;

  const dx = bx - ax;
  const dy = by - ay;
  const dz = bz - az;
  const length = Math.hypot(dx, dy, dz);

  const sValues = new Float64Array(sampleCount);
  const values = new Float64Array(sampleCount);
  const valid = new Uint8Array(sampleCount);
  const samples = new Array(sampleCount);

  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let validCount = 0;

  for (let i = 0; i < sampleCount; i++) {
    const t = sampleCount > 1 ? i / (sampleCount - 1) : 0;
    const pos = [ax + t * dx, ay + t * dy, az + t * dz];
    sValues[i] = t * length;

    const res = evaluateKernelProbe(frame, simInit, pos, { fluidOnly, supportScale });
    samples[i] = res;

    const isFluidSample =
      res &&
      res.neighborCount > 0 &&
      (propKey === "shepardSum" || res.shepardSum >= 0.05);

    const v = isFluidSample ? extractProbeProperty(res, propKey) : NaN;
    if (isFluidSample && Number.isFinite(v)) {
      values[i] = v;
      valid[i] = 1;
      if (v < min) min = v;
      if (v > max) max = v;
      sum += v;
      validCount++;
    } else {
      values[i] = NaN;
      valid[i] = 0;
    }
  }

  return {
    startPos: [ax, ay, az],
    endPos: [bx, by, bz],
    length,
    property: propKey,
    samples,
    sValues,
    values,
    valid,
    min: validCount > 0 ? min : NaN,
    max: validCount > 0 ? max : NaN,
    mean: validCount > 0 ? sum / validCount : NaN,
    validCount,
    sampleCount,
  };
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const rr = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.lineTo(x + w - rr, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
  ctx.lineTo(x + w, y + h - rr);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
  ctx.lineTo(x + rr, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
  ctx.lineTo(x, y + rr);
  ctx.quadraticCurveTo(x, y, x + rr, y);
  ctx.closePath();
}

export class LineProbeController {
  constructor(opts = {}) {
    this.onChange = opts.onChange || (() => {});
    this.toolbarEl = opts.toolbarEl || null;
    this.propSelectEl = opts.propSelectEl || null;
    this.clearBtnEl = opts.clearBtnEl || null;

    this.active = false;
    this.dragging = false;
    this.startPos = null;
    this.endPos = null;
    this.property = "speed";
    this.fluidOnly = true;
    this.supportScale = 1.0;
    this.profile = null;
    this._lastFrame = null;
    this._lastSimInit = null;

    if (this.propSelectEl) {
      this.propSelectEl.addEventListener("change", (e) => {
        this.setProperty(e.target.value);
      });
    }
    if (this.clearBtnEl) {
      this.clearBtnEl.addEventListener("click", () => {
        this.clear();
      });
    }
  }

  hasLine() {
    return this.active && this.startPos !== null && this.endPos !== null;
  }

  startDrag(worldPos, frame, simInit) {
    this.active = true;
    this.dragging = true;
    this.startPos = [worldPos[0] || 0, worldPos[1] || 0, worldPos[2] || 0];
    this.endPos = [...this.startPos];
    this._lastFrame = frame;
    this._lastSimInit = simInit;
    this.profile = null;
    this._syncToolbarVisibility();
    this.onChange();
  }

  updateDrag(worldPos, frame, simInit) {
    if (!this.dragging || !this.startPos) return;
    this.endPos = [worldPos[0] || 0, worldPos[1] || 0, worldPos[2] || 0];
    this._lastFrame = frame;
    this._lastSimInit = simInit;
    if (frame) {
      this.profile = evaluateLineProfile(frame, simInit, this.startPos, this.endPos, {
        property: this.property,
        fluidOnly: this.fluidOnly,
        supportScale: this.supportScale,
        sampleCount: 56,
      });
    }
    this._syncToolbarVisibility();
    this.onChange();
  }

  endDrag(frame, simInit) {
    if (!this.dragging) return;
    this.dragging = false;
    this._lastFrame = frame || this._lastFrame;
    this._lastSimInit = simInit || this._lastSimInit;
    if (this.startPos && this.endPos && this._lastFrame) {
      const len = Math.hypot(
        this.endPos[0] - this.startPos[0],
        this.endPos[1] - this.startPos[1],
        this.endPos[2] - this.startPos[2]
      );
      if (len < 1e-9) {
        this.clear();
        return;
      }
      this.profile = evaluateLineProfile(
        this._lastFrame,
        this._lastSimInit,
        this.startPos,
        this.endPos,
        {
          property: this.property,
          fluidOnly: this.fluidOnly,
          supportScale: this.supportScale,
          sampleCount: 96,
        }
      );
    }
    this._syncToolbarVisibility();
    this.onChange();
  }

  setProperty(propKey) {
    this.property = propKey;
    if (this.propSelectEl && this.propSelectEl.value !== propKey) {
      this.propSelectEl.value = propKey;
    }
    if (this.hasLine() && this._lastFrame) {
      this.reevaluate(this._lastFrame, this._lastSimInit);
    } else {
      this.onChange();
    }
  }

  setFluidOnly(fluidOnly) {
    this.fluidOnly = Boolean(fluidOnly);
    if (this.hasLine() && this._lastFrame) {
      this.reevaluate(this._lastFrame, this._lastSimInit);
    }
  }

  reevaluate(frame, simInit) {
    this._lastFrame = frame;
    this._lastSimInit = simInit;
    if (!this.hasLine() || !frame) return;
    this.profile = evaluateLineProfile(frame, simInit, this.startPos, this.endPos, {
      property: this.property,
      fluidOnly: this.fluidOnly,
      supportScale: this.supportScale,
      sampleCount: this.dragging ? 56 : 96,
    });
    this._syncToolbarVisibility();
    this.onChange();
  }

  clear() {
    this.active = false;
    this.dragging = false;
    this.startPos = null;
    this.endPos = null;
    this.profile = null;
    this._syncToolbarVisibility();
    this.onChange();
  }

  _syncToolbarVisibility() {
    if (!this.toolbarEl) return;
    if (this.hasLine() && this.profile && this.profile.length > 1e-9) {
      this.toolbarEl.classList.remove("hidden");
    } else {
      this.toolbarEl.classList.add("hidden");
    }
  }

  drawCanvas2D(ctx, viewProj, cssW, cssH) {
    if (!this.hasLine()) {
      this._syncToolbarVisibility();
      return;
    }

    const pA = projectWorldToScreen(this.startPos, viewProj, cssW, cssH);
    const pB = projectWorldToScreen(this.endPos, viewProj, cssW, cssH);
    if (!pA.visible && !pB.visible) return;

    const meta = getLinePropertyMeta(this.property);
    const accent = meta.color;

    // 1. Draw world-space measurement line with subtle dark halo + accent stroke
    ctx.save();
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(pA.x, pA.y);
    ctx.lineTo(pB.x, pB.y);
    ctx.strokeStyle = "rgba(5, 10, 18, 0.85)";
    ctx.lineWidth = 5;
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(pA.x, pA.y);
    ctx.lineTo(pB.x, pB.y);
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2.25;
    ctx.stroke();

    // Tick marks along the line at 25%, 50%, 75%
    const segDx = pB.x - pA.x;
    const segDy = pB.y - pA.y;
    const segPx = Math.hypot(segDx, segDy);
    if (segPx > 32) {
      const nx = -segDy / segPx;
      const ny = segDx / segPx;
      ctx.strokeStyle = "rgba(230, 237, 247, 0.8)";
      ctx.lineWidth = 1.25;
      for (const f of [0.25, 0.5, 0.75]) {
        const tx = pA.x + f * segDx;
        const ty = pA.y + f * segDy;
        const tickLen = f === 0.5 ? 5 : 3.5;
        ctx.beginPath();
        ctx.moveTo(tx - nx * tickLen, ty - ny * tickLen);
        ctx.lineTo(tx + nx * tickLen, ty + ny * tickLen);
        ctx.stroke();
      }
    }

    // Endpoints A and B
    for (const [pt, tag] of [[pA, "A"], [pB, "B"]]) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 5, 0, Math.PI * 2);
      ctx.fillStyle = "#0b1019";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = accent;
      ctx.stroke();

      ctx.font = "600 10px 'Cascadia Code', Consolas, monospace";
      ctx.fillStyle = "#e6edf7";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(tag, pt.x, pt.y - 7);
    }

    // 2. Opaque floating profile graph positioned above the line midpoint
    const prof = this.profile;
    if (!prof || !(prof.length > 1e-9)) {
      ctx.restore();
      return;
    }

    const cardW = Math.min(340, Math.max(230, cssW - 24));
    const cardH = 166;
    const midX = 0.5 * (pA.x + pB.x);
    const topY = Math.min(pA.y, pB.y);
    const botY = Math.max(pA.y, pB.y);

    const margin = 12;
    const gap = 18;
    let cardX = midX - cardW * 0.5;
    cardX = Math.max(margin, Math.min(cssW - cardW - margin, cardX));

    // Prefer above the line; flip below if there isn't enough room at the top
    let cardY = topY - cardH - gap;
    let placedAbove = true;
    if (cardY < margin + 38) {
      cardY = Math.min(cssH - cardH - margin, botY + gap);
      placedAbove = false;
    }
    cardY = Math.max(margin, Math.min(cssH - cardH - margin, cardY));

    // Leader line from line midpoint to the opaque graph card
    const anchorX = Math.max(cardX + 16, Math.min(cardX + cardW - 16, midX));
    const anchorY = placedAbove ? cardY + cardH : cardY;
    const midY = 0.5 * (pA.y + pB.y);
    ctx.beginPath();
    ctx.setLineDash([4, 3]);
    ctx.moveTo(midX, midY);
    ctx.lineTo(anchorX, anchorY);
    ctx.strokeStyle = "rgba(142, 160, 187, 0.75)";
    ctx.lineWidth = 1.25;
    ctx.stroke();
    ctx.setLineDash([]);

    // Opaque card background with drop shadow
    ctx.save();
    ctx.shadowColor = "rgba(0, 0, 0, 0.55)";
    ctx.shadowBlur = 16;
    ctx.shadowOffsetY = 6;
    drawRoundedRect(ctx, cardX, cardY, cardW, cardH, 8);
    ctx.fillStyle = "#0e1522"; // Solid opaque background
    ctx.fill();
    ctx.restore();

    drawRoundedRect(ctx, cardX, cardY, cardW, cardH, 8);
    ctx.strokeStyle = "#2b3b57";
    ctx.lineWidth = 1.25;
    ctx.stroke();

    // Card header
    const padL = 48;
    const padR = 14;
    const padT = 36;
    const padB = 26;
    const plotX = cardX + padL;
    const plotY = cardY + padT;
    const plotW = cardW - padL - padR;
    const plotH = cardH - padT - padB;

    ctx.font = "600 11.5px 'Segoe UI', system-ui, sans-serif";
    ctx.fillStyle = "#e6edf7";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const unitSuffix = meta.unit ? ` (${meta.unit})` : "";
    ctx.fillText(`${meta.label}${unitSuffix}`, cardX + 10, cardY + 14);

    ctx.font = "500 10px 'Cascadia Code', Consolas, monospace";
    ctx.fillStyle = "#8ea0bb";
    ctx.textAlign = "right";
    ctx.fillText(`L = ${formatCompact(prof.length)} m`, cardX + cardW - 10, cardY + 14);

    // Subheader stats
    ctx.font = "500 9.5px 'Cascadia Code', Consolas, monospace";
    ctx.fillStyle = "#9fb0ca";
    ctx.textAlign = "left";
    const statsText =
      prof.validCount > 0
        ? `min ${formatCompact(prof.min)} · avg ${formatCompact(prof.mean)} · max ${formatCompact(prof.max)}`
        : "No fluid particles along line";
    ctx.fillText(statsText, cardX + 10, cardY + 27);

    // Opaque plot interior
    ctx.fillStyle = "#090e17";
    ctx.fillRect(plotX, plotY, plotW, plotH);
    ctx.strokeStyle = "#1d293e";
    ctx.lineWidth = 1;
    ctx.strokeRect(plotX, plotY, plotW, plotH);

    // Y range
    let yMin = Number.isFinite(prof.min) ? prof.min : 0;
    let yMax = Number.isFinite(prof.max) ? prof.max : 1;
    if (Math.abs(yMax - yMin) < 1e-12) {
      const pad = Math.max(Math.abs(yMin) * 0.1, 1e-3);
      yMin -= pad;
      yMax += pad;
    } else {
      const pad = (yMax - yMin) * 0.08;
      yMin -= pad;
      yMax += pad;
    }

    // Horizontal gridlines & Y ticks
    ctx.font = "500 9.5px 'Cascadia Code', Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 2; i++) {
      const frac = i / 2;
      const gy = plotY + plotH * (1 - frac);
      const val = yMin + frac * (yMax - yMin);
      ctx.beginPath();
      ctx.moveTo(plotX, gy);
      ctx.lineTo(plotX + plotW, gy);
      ctx.strokeStyle = i === 0 || i === 2 ? "rgba(35, 48, 71, 0.8)" : "rgba(35, 48, 71, 0.5)";
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = "#8ea0bb";
      ctx.fillText(formatCompact(val), plotX - 5, gy);
    }

    // Plot curve segments (breaking across invalid/air regions)
    if (prof.validCount > 0) {
      const n = prof.sampleCount;
      const xOf = (idx) => plotX + (n > 1 ? (idx / (n - 1)) * plotW : 0);
      const yOf = (val) => plotY + plotH * (1 - (val - yMin) / (yMax - yMin));

      let segStart = -1;
      for (let i = 0; i <= n; i++) {
        const isOk = i < n && prof.valid[i] === 1;
        if (isOk && segStart < 0) {
          segStart = i;
        } else if (!isOk && segStart >= 0) {
          const segEnd = i - 1;
          if (segEnd > segStart) {
            // Area fill
            ctx.beginPath();
            ctx.moveTo(xOf(segStart), plotY + plotH);
            for (let k = segStart; k <= segEnd; k++) {
              ctx.lineTo(xOf(k), yOf(prof.values[k]));
            }
            ctx.lineTo(xOf(segEnd), plotY + plotH);
            ctx.closePath();
            ctx.fillStyle = `${accent}2b`;
            ctx.fill();

            // Stroke
            ctx.beginPath();
            for (let k = segStart; k <= segEnd; k++) {
              const px = xOf(k);
              const py = yOf(prof.values[k]);
              if (k === segStart) ctx.moveTo(px, py);
              else ctx.lineTo(px, py);
            }
            ctx.strokeStyle = accent;
            ctx.lineWidth = 2;
            ctx.stroke();
          } else {
            // Single isolated valid point
            ctx.beginPath();
            ctx.arc(xOf(segStart), yOf(prof.values[segStart]), 2.5, 0, Math.PI * 2);
            ctx.fillStyle = accent;
            ctx.fill();
          }
          segStart = -1;
        }
      }
    }

    // X-axis distance labels
    ctx.font = "500 9.5px 'Cascadia Code', Consolas, monospace";
    ctx.fillStyle = "#8ea0bb";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText("0 (A)", plotX, plotY + plotH + 5);
    ctx.textAlign = "center";
    ctx.fillText(`${formatCompact(prof.length * 0.5)} m`, plotX + plotW * 0.5, plotY + plotH + 5);
    ctx.textAlign = "right";
    ctx.fillText(`${formatCompact(prof.length)} m (B)`, plotX + plotW, plotY + plotH + 5);

    ctx.restore();
  }
}
