// Interactive Shift + LMB Multi-Line & Spline Profile Measurement Tool
// Samples exact Shepard-normalized SPH fields along one or more user-drawn
// world-space polylines or Catmull-Rom splines, supports dragging control points
// and inserting/removing points, and renders opaque floating profile graphs.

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

export const LINE_PROBE_COLORS = [
  "#38bdf8",
  "#f59e0b",
  "#22c55e",
  "#a78bfa",
  "#fb7185",
  "#34d399",
  "#f472b6",
  "#60a5fa",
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

function dist3(a, b) {
  return Math.hypot((b[0] || 0) - (a[0] || 0), (b[1] || 0) - (a[1] || 0), (b[2] || 0) - (a[2] || 0));
}

function lerp3(a, b, t) {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

/**
 * Snap targetPos relative to refPos onto the nearest stepDeg increment (default 15°)
 * within the plane defined by planeNormal (defaults to XY plane [0,0,1] in 2D).
 */
export function snapWorldPointToAngle(refPos, targetPos, planeNormal = [0, 0, 1], stepDeg = 15) {
  const rx = refPos[0] || 0;
  const ry = refPos[1] || 0;
  const rz = refPos[2] || 0;
  const dx = (targetPos[0] || 0) - rx;
  const dy = (targetPos[1] || 0) - ry;
  const dz = (targetPos[2] || 0) - rz;

  const nx = planeNormal[0] || 0;
  const ny = planeNormal[1] || 0;
  const nz = planeNormal[2] || 1;
  const nlen = Math.hypot(nx, ny, nz);
  const nn = nlen > 1e-12 ? [nx / nlen, ny / nlen, nz / nlen] : [0, 0, 1];

  // Build orthonormal basis (u, v) in the drag plane.
  // In 2D (normal ~ Z), u = +X and v = +Y so 0° is horizontal and 90° is vertical.
  let ux, uy, uz;
  if (Math.abs(nn[2]) > 0.999) {
    ux = 1; uy = 0; uz = 0;
  } else {
    // Project world up (0, 1, 0) or (0, 0, 1) to form a stable horizontal axis u
    const up = Math.abs(nn[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    // u = normalize(up x nn)
    ux = up[1] * nn[2] - up[2] * nn[1];
    uy = up[2] * nn[0] - up[0] * nn[2];
    uz = up[0] * nn[1] - up[1] * nn[0];
    const ulen = Math.hypot(ux, uy, uz);
    ux /= ulen; uy /= ulen; uz /= ulen;
  }
  // v = nn x u
  const vx = nn[1] * uz - nn[2] * uy;
  const vy = nn[2] * ux - nn[0] * uz;
  const vz = nn[0] * uy - nn[1] * ux;

  const pu = dx * ux + dy * uy + dz * uz;
  const pv = dx * vx + dy * vy + dz * vz;
  const r = Math.hypot(pu, pv);
  if (r < 1e-12) return [rx, ry, rz];

  const stepRad = (stepDeg * Math.PI) / 180;
  const angle = Math.round(Math.atan2(pv, pu) / stepRad) * stepRad;
  const su = r * Math.cos(angle);
  const sv = r * Math.sin(angle);

  return [
    rx + su * ux + sv * vx,
    ry + su * uy + sv * vy,
    rz + su * uz + sv * vz,
  ];
}

/**
 * Evaluate a single centripetal Catmull-Rom spline segment between p1 and p2
 * at parameter u in [0, 1] (alpha = 0.5 avoids cusps and self-intersections).
 */
function evalCentripetalCatmullRom(p0, p1, p2, p3, u) {
  const alpha = 0.5;
  const d01 = Math.max(dist3(p0, p1), 1e-9);
  const d12 = Math.max(dist3(p1, p2), 1e-9);
  const d23 = Math.max(dist3(p2, p3), 1e-9);

  const t0 = 0;
  const t1 = t0 + Math.pow(d01, alpha);
  const t2 = t1 + Math.pow(d12, alpha);
  const t3 = t2 + Math.pow(d23, alpha);

  const t = t1 + u * (t2 - t1);

  const a1 = lerp3(p0, p1, (t - t0) / (t1 - t0));
  const a2 = lerp3(p1, p2, (t - t1) / (t2 - t1));
  const a3 = lerp3(p2, p3, (t - t2) / (t3 - t2));

  const b1 = lerp3(a1, a2, (t - t0) / (t2 - t0));
  const b2 = lerp3(a2, a3, (t - t1) / (t3 - t1));

  return lerp3(b1, b2, (t - t1) / (t2 - t1));
}

/**
 * Build a dense world-space polyline from control points in either
 * "polyline" (piecewise linear) or "spline" (centripetal Catmull-Rom) mode.
 * Also records the world-space midpoint of each control-point segment.
 */
export function buildCurvePolyline(points, mode = "spline", subdivisionsPerSegment = 16) {
  const n = points ? points.length : 0;
  if (n < 2) {
    return { pts: [], segIndices: [], cumLen: [], totalLength: 0, segMidpoints: [] };
  }

  const pts = [];
  const segIndices = [];
  const segMidpoints = [];
  const useSpline = mode === "spline" && n >= 3;
  const sub = useSpline ? Math.max(4, subdivisionsPerSegment) : 1;

  for (let i = 0; i < n - 1; i++) {
    const p1 = points[i];
    const p2 = points[i + 1];
    if (useSpline) {
      const p0 = i === 0
        ? [2 * p1[0] - p2[0], 2 * p1[1] - p2[1], 2 * p1[2] - p2[2]]
        : points[i - 1];
      const p3 = i === n - 2
        ? [2 * p2[0] - p1[0], 2 * p2[1] - p1[1], 2 * p2[2] - p1[2]]
        : points[i + 2];

      segMidpoints.push(evalCentripetalCatmullRom(p0, p1, p2, p3, 0.5));
      for (let k = 0; k < sub; k++) {
        pts.push(evalCentripetalCatmullRom(p0, p1, p2, p3, k / sub));
        segIndices.push(i);
      }
    } else {
      segMidpoints.push(lerp3(p1, p2, 0.5));
      pts.push([p1[0] || 0, p1[1] || 0, p1[2] || 0]);
      segIndices.push(i);
    }
  }
  const last = points[n - 1];
  pts.push([last[0] || 0, last[1] || 0, last[2] || 0]);
  segIndices.push(n - 2);

  const cumLen = new Float64Array(pts.length);
  let totalLength = 0;
  for (let i = 1; i < pts.length; i++) {
    totalLength += dist3(pts[i - 1], pts[i]);
    cumLen[i] = totalLength;
  }

  return { pts, segIndices, cumLen, totalLength, segMidpoints };
}

/**
 * Uniformly resample a dense polyline by arc length.
 */
export function sampleCurveByArcLength(curve, sampleCount) {
  const positions = new Array(sampleCount);
  const sValues = new Float64Array(sampleCount);
  const totalLength = curve.totalLength;
  const pts = curve.pts;
  const cumLen = curve.cumLen;

  if (pts.length === 0) {
    return { positions: [], sValues, length: 0 };
  }
  if (totalLength <= 1e-12 || sampleCount <= 1) {
    for (let i = 0; i < sampleCount; i++) {
      positions[i] = [...pts[0]];
      sValues[i] = 0;
    }
    return { positions, sValues, length: totalLength };
  }

  let seg = 0;
  const lastSeg = pts.length - 2;
  for (let i = 0; i < sampleCount; i++) {
    const targetS = (i / (sampleCount - 1)) * totalLength;
    sValues[i] = targetS;
    while (seg < lastSeg && cumLen[seg + 1] < targetS) {
      seg++;
    }
    const s0 = cumLen[seg];
    const s1 = cumLen[seg + 1];
    const frac = s1 > s0 ? (targetS - s0) / (s1 - s0) : 0;
    positions[i] = lerp3(pts[seg], pts[seg + 1], Math.max(0, Math.min(1, frac)));
  }

  return { positions, sValues, length: totalLength };
}

/**
 * Evaluate an SPH property profile along a multi-point polyline or spline.
 */
export function evaluateCurveProfile(frame, simInit, points, options = {}) {
  const sampleCount = Math.max(8, Math.min(256, Math.round(options.sampleCount || 72)));
  const propKey = options.property || "speed";
  const fluidOnly = options.fluidOnly !== undefined ? Boolean(options.fluidOnly) : true;
  const supportScale = options.supportScale || 1.0;
  const mode = options.mode || "spline";

  const cleanPts = (points || []).map((p) => [p[0] || 0, p[1] || 0, p[2] || 0]);
  const curve = buildCurvePolyline(cleanPts, mode, 16);
  const { positions, sValues, length } = sampleCurveByArcLength(curve, sampleCount);

  const values = new Float64Array(sampleCount);
  const valid = new Uint8Array(sampleCount);
  const samples = new Array(sampleCount);

  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let validCount = 0;

  for (let i = 0; i < sampleCount; i++) {
    const pos = positions[i];
    const res = pos ? evaluateKernelProbe(frame, simInit, pos, { fluidOnly, supportScale }) : null;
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
    points: cleanPts,
    startPos: cleanPts[0] || [0, 0, 0],
    endPos: cleanPts[cleanPts.length - 1] || [0, 0, 0],
    mode,
    curvePts: curve.pts,
    segMidpoints: curve.segMidpoints,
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

/**
 * Evaluate an SPH property profile along a 2-point world-space line segment.
 */
export function evaluateLineProfile(frame, simInit, startPos, endPos, options = {}) {
  return evaluateCurveProfile(frame, simInit, [startPos, endPos], {
    ...options,
    mode: "polyline",
  });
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

function pointLabel(idx) {
  if (idx < 26) return String.fromCharCode(65 + idx);
  return `P${idx + 1}`;
}

function distPointToSeg2D(px, py, ax, ay, bx, by) {
  const dx = bx - ax;
  const dy = by - ay;
  const len2 = dx * dx + dy * dy;
  let t = 0;
  if (len2 > 1e-9) {
    t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2));
  }
  const qx = ax + t * dx;
  const qy = ay + t * dy;
  return { dist: Math.hypot(px - qx, py - qy), t };
}

export class LineProbeController {
  constructor(opts = {}) {
    this.onChange = opts.onChange || (() => {});
    this.toolbarEl = opts.toolbarEl || null;
    this.lineSelectEl = opts.lineSelectEl || null;
    this.propSelectEl = opts.propSelectEl || null;
    this.modeBtnEl = opts.modeBtnEl || null;
    this.deleteBtnEl = opts.deleteBtnEl || null;
    this.clearBtnEl = opts.clearBtnEl || null;

    this.lines = [];
    this.selectedLineId = null;
    this._nextLineNumber = 1;

    this.dragging = false;
    this.dragTarget = null; // { type: "new-line" | "point", lineId, pointIndex }
    this.hoverTarget = null; // { type: "point" | "midpoint" | "segment", lineId, ... }

    this.defaultProperty = "speed";
    this.defaultMode = "spline";
    this.fluidOnly = true;
    this.supportScale = 1.0;
    this._lastFrame = null;
    this._lastSimInit = null;

    if (this.lineSelectEl) {
      this.lineSelectEl.addEventListener("change", (e) => {
        this.selectLine(Number(e.target.value));
      });
    }
    if (this.propSelectEl) {
      this.propSelectEl.addEventListener("change", (e) => {
        this.setProperty(e.target.value);
      });
    }
    if (this.modeBtnEl) {
      this.modeBtnEl.addEventListener("click", () => {
        this.toggleMode();
      });
    }
    if (this.deleteBtnEl) {
      this.deleteBtnEl.addEventListener("click", () => {
        this.deleteSelectedLine();
      });
    }
    if (this.clearBtnEl) {
      this.clearBtnEl.addEventListener("click", () => {
        this.clear();
      });
    }
  }

  hasLine() {
    return this.lines.length > 0;
  }

  getLineById(id) {
    return this.lines.find((l) => l.id === id) || null;
  }

  getSelectedLine() {
    if (this.lines.length === 0) return null;
    return this.getLineById(this.selectedLineId) || this.lines[this.lines.length - 1];
  }

  selectLine(id) {
    const line = this.getLineById(id);
    if (!line) return;
    this.selectedLineId = line.id;
    this._syncToolbar();
    this.onChange();
  }

  _evaluateLine(line, frame, simInit, sampleCount) {
    if (!line || !frame) return;
    line.profile = evaluateCurveProfile(frame, simInit, line.points, {
      property: line.property,
      mode: line.mode,
      fluidOnly: this.fluidOnly,
      supportScale: this.supportScale,
      sampleCount,
    });
  }

  startDrag(worldPos, frame, simInit) {
    const id = this._nextLineNumber++;
    const color = LINE_PROBE_COLORS[(id - 1) % LINE_PROBE_COLORS.length];
    const p = [worldPos[0] || 0, worldPos[1] || 0, worldPos[2] || 0];
    const line = {
      id,
      name: `Line ${id}`,
      points: [p, [...p]],
      mode: this.defaultMode,
      property: this.defaultProperty,
      color,
      profile: null,
      cardPos: null,
      cardSize: null,
      _cardRect: null,
    };
    this.lines.push(line);
    this.selectedLineId = id;
    this.dragging = true;
    this.dragTarget = { type: "new-line", lineId: id, pointIndex: 1 };
    this._lastFrame = frame;
    this._lastSimInit = simInit;
    this._syncToolbar();
    this.onChange();
    return line;
  }

  startPointDrag(lineId, pointIndex, frame, simInit) {
    const line = this.getLineById(lineId);
    if (!line || pointIndex < 0 || pointIndex >= line.points.length) return false;
    this.selectedLineId = lineId;
    this.dragging = true;
    this.dragTarget = { type: "point", lineId, pointIndex };
    this._lastFrame = frame || this._lastFrame;
    this._lastSimInit = simInit || this._lastSimInit;
    this._syncToolbar();
    this.onChange();
    return true;
  }

  startLineDrag(lineId, anchorWorldPos, frame, simInit) {
    const line = this.getLineById(lineId);
    if (!line || line.points.length === 0) return false;
    this.selectedLineId = lineId;
    this.dragging = true;
    this.dragTarget = {
      type: "translate",
      lineId,
      anchor: [anchorWorldPos[0] || 0, anchorWorldPos[1] || 0, anchorWorldPos[2] || 0],
      initialPoints: line.points.map((p) => [p[0] || 0, p[1] || 0, p[2] || 0]),
    };
    this._lastFrame = frame || this._lastFrame;
    this._lastSimInit = simInit || this._lastSimInit;
    this._syncToolbar();
    this.onChange();
    return true;
  }

  startCardDrag(lineId, screenX, screenY) {
    const line = this.getLineById(lineId);
    if (!line || !line._cardRect) return false;
    this.selectedLineId = lineId;
    this.dragging = true;
    this.dragTarget = {
      type: "card",
      lineId,
      offsetX: screenX - line._cardRect.x,
      offsetY: screenY - line._cardRect.y,
    };
    this._syncToolbar();
    this.onChange();
    return true;
  }

  updateCardDrag(screenX, screenY, cssW, cssH) {
    if (!this.dragging || !this.dragTarget || this.dragTarget.type !== "card") return;
    const line = this.getLineById(this.dragTarget.lineId);
    if (!line) return;
    const margin = 12;
    const cardW = line._cardRect ? line._cardRect.w : Math.min(340, Math.max(230, cssW - 24));
    const cardH = line._cardRect ? line._cardRect.h : 166;
    const maxX = Math.max(margin, cssW - cardW - margin);
    const maxY = Math.max(margin, cssH - cardH - margin);
    const x = Math.max(margin, Math.min(maxX, screenX - this.dragTarget.offsetX));
    const y = Math.max(margin, Math.min(maxY, screenY - this.dragTarget.offsetY));
    line.cardPos = { x, y };
    this.onChange();
  }

  startCardResize(lineId, edge, screenX, screenY) {
    const line = this.getLineById(lineId);
    if (!line || !line._cardRect) return false;
    this.selectedLineId = lineId;
    this.dragging = true;
    this.dragTarget = {
      type: "card-resize",
      lineId,
      edge,
      startX: screenX,
      startY: screenY,
      startRect: { ...line._cardRect },
    };
    this._syncToolbar();
    this.onChange();
    return true;
  }

  updateCardResize(screenX, screenY, cssW, cssH) {
    if (!this.dragging || !this.dragTarget || this.dragTarget.type !== "card-resize") return;
    const line = this.getLineById(this.dragTarget.lineId);
    if (!line) return;
    const margin = 12;
    const minW = 220;
    const minH = 130;
    const { edge, startX, startY, startRect } = this.dragTarget;
    const dx = screenX - startX;
    const dy = screenY - startY;

    let x = startRect.x;
    let y = startRect.y;
    let w = startRect.w;
    let h = startRect.h;

    if (edge.includes("e")) {
      const maxW = Math.max(minW, cssW - margin - x);
      w = Math.max(minW, Math.min(maxW, startRect.w + dx));
    }
    if (edge.includes("s")) {
      const maxH = Math.max(minH, cssH - margin - y);
      h = Math.max(minH, Math.min(maxH, startRect.h + dy));
    }
    if (edge.includes("w")) {
      const right = startRect.x + startRect.w;
      const clampedX = Math.max(margin, Math.min(right - minW, startRect.x + dx));
      x = clampedX;
      w = right - clampedX;
    }
    if (edge.includes("n")) {
      const bottom = startRect.y + startRect.h;
      const clampedY = Math.max(margin, Math.min(bottom - minH, startRect.y + dy));
      y = clampedY;
      h = bottom - clampedY;
    }

    line.cardPos = { x, y };
    line.cardSize = { w, h };
    this.onChange();
  }

  resetCardPosition(lineId) {
    const line = this.getLineById(lineId);
    if (!line || (!line.cardPos && !line.cardSize)) return false;
    line.cardPos = null;
    line.cardSize = null;
    this.onChange();
    return true;
  }

  insertPoint(lineId, insertIndex, worldPos, frame, simInit, startDrag = false) {
    const line = this.getLineById(lineId);
    if (!line) return -1;
    const idx = Math.max(1, Math.min(line.points.length, insertIndex));
    const pt = [worldPos[0] || 0, worldPos[1] || 0, worldPos[2] || 0];
    line.points.splice(idx, 0, pt);
    this.selectedLineId = lineId;
    this._lastFrame = frame || this._lastFrame;
    this._lastSimInit = simInit || this._lastSimInit;
    if (startDrag) {
      this.dragging = true;
      this.dragTarget = { type: "point", lineId, pointIndex: idx };
    }
    if (this._lastFrame) {
      this._evaluateLine(line, this._lastFrame, this._lastSimInit, startDrag ? 56 : 96);
    }
    this._syncToolbar();
    this.onChange();
    return idx;
  }

  removePoint(lineId, pointIndex, frame, simInit) {
    const line = this.getLineById(lineId);
    if (!line || line.points.length <= 2) return false;
    if (pointIndex < 0 || pointIndex >= line.points.length) return false;
    line.points.splice(pointIndex, 1);
    this.selectedLineId = lineId;
    this._lastFrame = frame || this._lastFrame;
    this._lastSimInit = simInit || this._lastSimInit;
    if (this._lastFrame) {
      this._evaluateLine(line, this._lastFrame, this._lastSimInit, 96);
    }
    this.hoverTarget = null;
    this._syncToolbar();
    this.onChange();
    return true;
  }

  updateDrag(worldPos, frame, simInit) {
    if (!this.dragging || !this.dragTarget) return;
    const line = this.getLineById(this.dragTarget.lineId);
    if (!line) return;
    if (this.dragTarget.type === "translate") {
      const anchor = this.dragTarget.anchor;
      const dx = (worldPos[0] || 0) - anchor[0];
      const dy = (worldPos[1] || 0) - anchor[1];
      const dz = (worldPos[2] || 0) - anchor[2];
      line.points = this.dragTarget.initialPoints.map((p) => [p[0] + dx, p[1] + dy, p[2] + dz]);
    } else {
      const idx = this.dragTarget.pointIndex;
      if (idx < 0 || idx >= line.points.length) return;
      line.points[idx] = [worldPos[0] || 0, worldPos[1] || 0, worldPos[2] || 0];
    }
    this._lastFrame = frame || this._lastFrame;
    this._lastSimInit = simInit || this._lastSimInit;
    if (this._lastFrame) {
      this._evaluateLine(line, this._lastFrame, this._lastSimInit, 56);
    }
    this._syncToolbar();
    this.onChange();
  }

  endDrag(frame, simInit) {
    if (!this.dragging || !this.dragTarget) return;
    const target = this.dragTarget;
    this.dragging = false;
    this.dragTarget = null;
    if (target.type === "card" || target.type === "card-resize") {
      this._syncToolbar();
      this.onChange();
      return;
    }
    this._lastFrame = frame || this._lastFrame;
    this._lastSimInit = simInit || this._lastSimInit;

    const line = this.getLineById(target.lineId);
    if (line) {
      const curve = buildCurvePolyline(line.points, line.mode, 8);
      if (target.type === "new-line" && curve.totalLength < 1e-9) {
        this.deleteLine(line.id);
        return;
      }
      if (this._lastFrame) {
        this._evaluateLine(line, this._lastFrame, this._lastSimInit, 96);
      }
    }
    this._syncToolbar();
    this.onChange();
  }

  setProperty(propKey) {
    this.defaultProperty = propKey;
    const line = this.getSelectedLine();
    if (line) {
      line.property = propKey;
      if (this._lastFrame) {
        this._evaluateLine(line, this._lastFrame, this._lastSimInit, 96);
      }
    }
    this._syncToolbar();
    this.onChange();
  }

  setMode(mode) {
    const normalized = mode === "polyline" ? "polyline" : "spline";
    this.defaultMode = normalized;
    const line = this.getSelectedLine();
    if (line) {
      line.mode = normalized;
      if (this._lastFrame) {
        this._evaluateLine(line, this._lastFrame, this._lastSimInit, 96);
      }
    }
    this._syncToolbar();
    this.onChange();
  }

  toggleMode() {
    const line = this.getSelectedLine();
    const current = line ? line.mode : this.defaultMode;
    this.setMode(current === "spline" ? "polyline" : "spline");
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
    const count = this.dragging ? 56 : 96;
    for (const line of this.lines) {
      this._evaluateLine(line, frame, simInit, count);
    }
    this._syncToolbar();
    this.onChange();
  }

  deleteLine(id) {
    const idx = this.lines.findIndex((l) => l.id === id);
    if (idx < 0) return false;
    this.lines.splice(idx, 1);
    if (this.selectedLineId === id) {
      this.selectedLineId = this.lines.length > 0 ? this.lines[Math.min(idx, this.lines.length - 1)].id : null;
    }
    if (this.hoverTarget && this.hoverTarget.lineId === id) {
      this.hoverTarget = null;
    }
    this._syncToolbar();
    this.onChange();
    return true;
  }

  deleteSelectedLine() {
    const line = this.getSelectedLine();
    if (!line) return false;
    return this.deleteLine(line.id);
  }

  clear() {
    this.lines = [];
    this.selectedLineId = null;
    this.dragging = false;
    this.dragTarget = null;
    this.hoverTarget = null;
    this._syncToolbar();
    this.onChange();
  }

  setHoverTarget(hit) {
    const prev = this.hoverTarget;
    const same =
      (!prev && !hit) ||
      (prev &&
        hit &&
        prev.type === hit.type &&
        prev.lineId === hit.lineId &&
        prev.pointIndex === hit.pointIndex &&
        prev.segIndex === hit.segIndex &&
        prev.edge === hit.edge);
    if (same) return;
    this.hoverTarget = hit;
    this.onChange();
  }

  /**
   * Hit-test screen coordinates against control points, midpoint '+' handles,
   * and curve segments (checking the selected line first).
   */
  hitTest(screenX, screenY, viewProj, cssW, cssH) {
    if (!this.hasLine()) return null;

    // Order: selected line first, then others in reverse draw order
    const ordered = [];
    const sel = this.getSelectedLine();
    if (sel) ordered.push(sel);
    for (let i = this.lines.length - 1; i >= 0; i--) {
      if (!sel || this.lines[i].id !== sel.id) ordered.push(this.lines[i]);
    }

    // 0. Floating profile graph cards (drawn on top of curves/handles)
    const edgePad = 7;
    const outerPad = 4;
    const gripPad = 14;
    for (const line of ordered) {
      const r = line._cardRect;
      if (!r) continue;
      if (
        screenX >= r.x - outerPad &&
        screenX <= r.x + r.w + outerPad &&
        screenY >= r.y - outerPad &&
        screenY <= r.y + r.h + outerPad
      ) {
        // Bottom-right corner resize grip gets a slightly larger hit target
        if (
          screenX >= r.x + r.w - gripPad &&
          screenY >= r.y + r.h - gripPad
        ) {
          return {
            type: "card-resize",
            lineId: line.id,
            edge: "se",
            cardRect: { ...r },
          };
        }
        const nearL = screenX <= r.x + edgePad;
        const nearR = screenX >= r.x + r.w - edgePad;
        const nearT = screenY <= r.y + edgePad;
        const nearB = screenY >= r.y + r.h - edgePad;
        const edge = `${nearT ? "n" : nearB ? "s" : ""}${nearL ? "w" : nearR ? "e" : ""}`;
        if (edge) {
          return {
            type: "card-resize",
            lineId: line.id,
            edge,
            cardRect: { ...r },
          };
        }
        if (screenX >= r.x && screenX <= r.x + r.w && screenY >= r.y && screenY <= r.y + r.h) {
          return {
            type: "card",
            lineId: line.id,
            cardRect: { ...r },
          };
        }
      }
    }

    // 1. Control point handles (10px radius)
    for (const line of ordered) {
      for (let i = 0; i < line.points.length; i++) {
        const sp = projectWorldToScreen(line.points[i], viewProj, cssW, cssH);
        if (!sp.visible) continue;
        if (Math.hypot(screenX - sp.x, screenY - sp.y) <= 10) {
          return {
            type: "point",
            lineId: line.id,
            pointIndex: i,
            worldPos: [...line.points[i]],
          };
        }
      }
    }

    // 2. Segment midpoint '+' handles (9px radius)
    for (const line of ordered) {
      const curve = buildCurvePolyline(line.points, line.mode, 12);
      for (let s = 0; s < curve.segMidpoints.length; s++) {
        const mp = curve.segMidpoints[s];
        const sp = projectWorldToScreen(mp, viewProj, cssW, cssH);
        if (!sp.visible) continue;
        if (Math.hypot(screenX - sp.x, screenY - sp.y) <= 9) {
          return {
            type: "midpoint",
            lineId: line.id,
            segIndex: s,
            insertIndex: s + 1,
            worldPos: [...mp],
          };
        }
      }
    }

    // 3. Curve segments (8px distance)
    for (const line of ordered) {
      const curve = buildCurvePolyline(line.points, line.mode, 12);
      const pts = curve.pts;
      let bestDist = 8;
      let bestHit = null;
      for (let i = 0; i < pts.length - 1; i++) {
        const a = projectWorldToScreen(pts[i], viewProj, cssW, cssH);
        const b = projectWorldToScreen(pts[i + 1], viewProj, cssW, cssH);
        if (!a.visible && !b.visible) continue;
        const { dist, t } = distPointToSeg2D(screenX, screenY, a.x, a.y, b.x, b.y);
        if (dist < bestDist) {
          bestDist = dist;
          const segIdx = curve.segIndices[i];
          bestHit = {
            type: "segment",
            lineId: line.id,
            segIndex: segIdx,
            insertIndex: segIdx + 1,
            worldPos: lerp3(pts[i], pts[i + 1], t),
          };
        }
      }
      if (bestHit) return bestHit;
    }

    return null;
  }

  _syncToolbar() {
    if (!this.toolbarEl) return;
    const validLines = this.lines.filter((l) => l.profile && l.profile.length > 1e-9);
    if (this.lines.length > 0 && (validLines.length > 0 || this.dragging)) {
      this.toolbarEl.classList.remove("hidden");
    } else {
      this.toolbarEl.classList.add("hidden");
      return;
    }

    const sel = this.getSelectedLine();
    if (this.lineSelectEl) {
      const currentVal = sel ? String(sel.id) : "";
      this.lineSelectEl.innerHTML = "";
      for (const l of this.lines) {
        const opt = document.createElement("option");
        opt.value = String(l.id);
        opt.textContent = `${l.name} (${l.points.length} pts)`;
        if (sel && l.id === sel.id) opt.selected = true;
        this.lineSelectEl.appendChild(opt);
      }
      this.lineSelectEl.value = currentVal;
    }
    if (this.propSelectEl && sel) {
      if (this.propSelectEl.value !== sel.property) {
        this.propSelectEl.value = sel.property;
      }
    }
    if (this.modeBtnEl && sel) {
      const isSpline = sel.mode === "spline";
      this.modeBtnEl.textContent = isSpline ? "Spline" : "Linear";
      this.modeBtnEl.classList.toggle("active", isSpline);
      this.modeBtnEl.title = isSpline
        ? "Smooth Catmull-Rom spline (click for piecewise linear)"
        : "Piecewise linear polyline (click for smooth spline)";
    }
  }

  drawCanvas2D(ctx, viewProj, cssW, cssH) {
    if (!this.hasLine()) {
      this._syncToolbar();
      return;
    }

    const sel = this.getSelectedLine();
    // Draw non-selected lines first, then selected line on top
    const drawOrder = [];
    for (const l of this.lines) {
      if (!sel || l.id !== sel.id) drawOrder.push(l);
    }
    if (sel) drawOrder.push(sel);

    const placedCards = [];
    for (const line of drawOrder) {
      this._drawSingleLine(ctx, line, sel && line.id === sel.id, viewProj, cssW, cssH, placedCards);
    }
  }

  _drawSingleLine(ctx, line, isSelected, viewProj, cssW, cssH, placedCards) {
    const curve = buildCurvePolyline(line.points, line.mode, 16);
    if (curve.pts.length < 2) return;

    const screenCurve = curve.pts.map((p) => projectWorldToScreen(p, viewProj, cssW, cssH));
    if (!screenCurve.some((p) => p.visible)) return;

    const meta = getLinePropertyMeta(line.property);
    const accent = line.color || meta.color;

    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // 1. Draw world-space curve with dark halo + accent stroke
    ctx.beginPath();
    ctx.moveTo(screenCurve[0].x, screenCurve[0].y);
    for (let i = 1; i < screenCurve.length; i++) {
      ctx.lineTo(screenCurve[i].x, screenCurve[i].y);
    }
    ctx.strokeStyle = "rgba(5, 10, 18, 0.85)";
    ctx.lineWidth = isSelected ? 6 : 4.5;
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(screenCurve[0].x, screenCurve[0].y);
    for (let i = 1; i < screenCurve.length; i++) {
      ctx.lineTo(screenCurve[i].x, screenCurve[i].y);
    }
    ctx.strokeStyle = accent;
    ctx.lineWidth = isSelected ? 2.75 : 2.0;
    ctx.stroke();

    // 2. Draw midpoint '+' handles for inserting new control points
    for (let s = 0; s < curve.segMidpoints.length; s++) {
      const mp = projectWorldToScreen(curve.segMidpoints[s], viewProj, cssW, cssH);
      if (!mp.visible) continue;
      const pA = projectWorldToScreen(line.points[s], viewProj, cssW, cssH);
      const pB = projectWorldToScreen(line.points[s + 1], viewProj, cssW, cssH);
      if (Math.hypot(pB.x - pA.x, pB.y - pA.y) < 28) continue;

      const isHoverMid =
        this.hoverTarget &&
        this.hoverTarget.type === "midpoint" &&
        this.hoverTarget.lineId === line.id &&
        this.hoverTarget.segIndex === s;

      if (!isSelected && !isHoverMid) continue;

      const r = isHoverMid ? 6.5 : 5;
      ctx.beginPath();
      ctx.arc(mp.x, mp.y, r, 0, Math.PI * 2);
      ctx.fillStyle = isHoverMid ? accent : "rgba(14, 21, 34, 0.9)";
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = accent;
      ctx.stroke();

      // '+' glyph
      const arm = isHoverMid ? 3 : 2.25;
      ctx.beginPath();
      ctx.moveTo(mp.x - arm, mp.y);
      ctx.lineTo(mp.x + arm, mp.y);
      ctx.moveTo(mp.x, mp.y - arm);
      ctx.lineTo(mp.x, mp.y + arm);
      ctx.strokeStyle = isHoverMid ? "#090e17" : "#e6edf7";
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }

    // 3. Draw control point handles
    for (let i = 0; i < line.points.length; i++) {
      const pt = projectWorldToScreen(line.points[i], viewProj, cssW, cssH);
      if (!pt.visible) continue;

      const isHoverPt =
        this.hoverTarget &&
        this.hoverTarget.type === "point" &&
        this.hoverTarget.lineId === line.id &&
        this.hoverTarget.pointIndex === i;
      const isDragPt =
        this.dragging &&
        this.dragTarget &&
        this.dragTarget.lineId === line.id &&
        this.dragTarget.pointIndex === i;

      const r = isDragPt ? 7 : isHoverPt ? 6.5 : isSelected ? 5.5 : 4.5;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.fillStyle = isDragPt || isHoverPt ? accent : "#0b1019";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = isDragPt || isHoverPt ? "#ffffff" : accent;
      ctx.stroke();

      ctx.font = "600 10px 'Cascadia Code', Consolas, monospace";
      ctx.fillStyle = "#e6edf7";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(pointLabel(i), pt.x, pt.y - r - 2);
    }

    // 4. Opaque floating profile graph card
    const prof = line.profile;
    if (!prof || !(prof.length > 1e-9)) {
      line._cardRect = null;
      ctx.restore();
      return;
    }

    const margin = 12;
    const minCardW = 220;
    const minCardH = 130;
    const maxAvailW = Math.max(minCardW, cssW - 2 * margin);
    const maxAvailH = Math.max(minCardH, cssH - 2 * margin);
    const defaultCardW = Math.min(340, Math.max(230, cssW - 24));
    const defaultCardH = 166;
    const cardW = line.cardSize
      ? Math.max(minCardW, Math.min(maxAvailW, line.cardSize.w))
      : defaultCardW;
    const cardH = line.cardSize
      ? Math.max(minCardH, Math.min(maxAvailH, line.cardSize.h))
      : defaultCardH;
    const midIdx = Math.floor(screenCurve.length * 0.5);
    const midPt = screenCurve[midIdx];

    let topY = Infinity;
    let botY = -Infinity;
    for (const sp of screenCurve) {
      if (sp.y < topY) topY = sp.y;
      if (sp.y > botY) botY = sp.y;
    }
    const gap = 18;
    const maxCardX = Math.max(margin, cssW - cardW - margin);
    const maxCardY = Math.max(margin, cssH - cardH - margin);
    let cardX;
    let cardY;

    if (line.cardPos) {
      cardX = Math.max(margin, Math.min(maxCardX, line.cardPos.x));
      cardY = Math.max(margin, Math.min(maxCardY, line.cardPos.y));
    } else {
      cardX = midPt.x - cardW * 0.5;
      cardX = Math.max(margin, Math.min(maxCardX, cardX));

      cardY = topY - cardH - gap;
      if (cardY < margin + 38) {
        cardY = Math.min(maxCardY, botY + gap);
      }
      cardY = Math.max(margin, Math.min(maxCardY, cardY));

      // Simple overlap avoidance with previously placed cards
      for (const prev of placedCards) {
        const overlapX = cardX < prev.x + prev.w + 8 && cardX + cardW + 8 > prev.x;
        const overlapY = cardY < prev.y + prev.h + 8 && cardY + cardH + 8 > prev.y;
        if (overlapX && overlapY) {
          const tryRight = prev.x + prev.w + 10;
          const tryLeft = prev.x - cardW - 10;
          const tryBelow = prev.y + prev.h + 10;
          if (tryRight + cardW <= cssW - margin) {
            cardX = tryRight;
          } else if (tryLeft >= margin) {
            cardX = tryLeft;
          } else if (tryBelow + cardH <= cssH - margin) {
            cardY = tryBelow;
          }
        }
      }
    }
    const cardRect = { x: cardX, y: cardY, w: cardW, h: cardH };
    line._cardRect = cardRect;
    placedCards.push(cardRect);

    // Leader line from curve midpoint to the nearest point on the card boundary
    const insideCard =
      midPt.x >= cardX && midPt.x <= cardX + cardW && midPt.y >= cardY && midPt.y <= cardY + cardH;
    if (!insideCard) {
      const cx = cardX + cardW * 0.5;
      const cy = cardY + cardH * 0.5;
      const dx = midPt.x - cx;
      const dy = midPt.y - cy;
      const halfW = cardW * 0.5;
      const halfH = cardH * 0.5;
      const scaleX = Math.abs(dx) > 1e-6 ? halfW / Math.abs(dx) : Infinity;
      const scaleY = Math.abs(dy) > 1e-6 ? halfH / Math.abs(dy) : Infinity;
      const s = Math.min(scaleX, scaleY);
      const anchorX = cx + dx * s;
      const anchorY = cy + dy * s;
      ctx.beginPath();
      ctx.setLineDash([4, 3]);
      ctx.moveTo(midPt.x, midPt.y);
      ctx.lineTo(anchorX, anchorY);
      ctx.strokeStyle = isSelected ? accent : "rgba(142, 160, 187, 0.7)";
      ctx.lineWidth = 1.25;
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const isHoverCard =
      this.hoverTarget &&
      (this.hoverTarget.type === "card" || this.hoverTarget.type === "card-resize") &&
      this.hoverTarget.lineId === line.id;
    const isHoverResize =
      this.hoverTarget &&
      this.hoverTarget.type === "card-resize" &&
      this.hoverTarget.lineId === line.id;
    const isDragCard =
      this.dragging &&
      this.dragTarget &&
      (this.dragTarget.type === "card" || this.dragTarget.type === "card-resize") &&
      this.dragTarget.lineId === line.id;
    const isDragResize =
      this.dragging &&
      this.dragTarget &&
      this.dragTarget.type === "card-resize" &&
      this.dragTarget.lineId === line.id;

    // Opaque card background with drop shadow
    ctx.save();
    ctx.shadowColor = "rgba(0, 0, 0, 0.55)";
    ctx.shadowBlur = 16;
    ctx.shadowOffsetY = 6;
    drawRoundedRect(ctx, cardX, cardY, cardW, cardH, 8);
    ctx.fillStyle = "#0e1522";
    ctx.fill();
    ctx.restore();

    drawRoundedRect(ctx, cardX, cardY, cardW, cardH, 8);
    ctx.strokeStyle = isSelected || isHoverCard || isDragCard ? accent : "#2b3b57";
    ctx.lineWidth = isDragCard ? 2.0 : isSelected || isHoverCard ? 1.6 : 1.15;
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

    // Color dot + line name + property
    ctx.beginPath();
    ctx.arc(cardX + 14, cardY + 14, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = accent;
    ctx.fill();

    ctx.font = "600 11.5px 'Segoe UI', system-ui, sans-serif";
    ctx.fillStyle = "#e6edf7";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const unitSuffix = meta.unit ? ` (${meta.unit})` : "";
    const modeTag = line.points.length >= 3 ? (line.mode === "spline" ? " · Spline" : " · Linear") : "";
    ctx.fillText(`${line.name}: ${meta.label}${unitSuffix}${modeTag}`, cardX + 22, cardY + 14);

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
    const yDivs = Math.max(2, Math.min(6, Math.floor(plotH / 42)));
    for (let i = 0; i <= yDivs; i++) {
      const frac = i / yDivs;
      const gy = plotY + plotH * (1 - frac);
      const val = yMin + frac * (yMax - yMin);
      ctx.beginPath();
      ctx.moveTo(plotX, gy);
      ctx.lineTo(plotX + plotW, gy);
      ctx.strokeStyle = i === 0 || i === yDivs ? "rgba(35, 48, 71, 0.8)" : "rgba(35, 48, 71, 0.5)";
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
            ctx.beginPath();
            ctx.moveTo(xOf(segStart), plotY + plotH);
            for (let k = segStart; k <= segEnd; k++) {
              ctx.lineTo(xOf(k), yOf(prof.values[k]));
            }
            ctx.lineTo(xOf(segEnd), plotY + plotH);
            ctx.closePath();
            ctx.fillStyle = `${accent}2b`;
            ctx.fill();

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
            ctx.beginPath();
            ctx.arc(xOf(segStart), yOf(prof.values[segStart]), 2.5, 0, Math.PI * 2);
            ctx.fillStyle = accent;
            ctx.fill();
          }
          segStart = -1;
        }
      }
    }

    // X-axis arc-length labels
    const lastLabel = pointLabel(line.points.length - 1);
    ctx.font = "500 9.5px 'Cascadia Code', Consolas, monospace";
    ctx.fillStyle = "#8ea0bb";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText("0 (A)", plotX, plotY + plotH + 5);
    ctx.textAlign = "center";
    ctx.fillText(`${formatCompact(prof.length * 0.5)} m`, plotX + plotW * 0.5, plotY + plotH + 5);
    ctx.textAlign = "right";
    ctx.fillText(`${formatCompact(prof.length)} m (${lastLabel})`, plotX + plotW, plotY + plotH + 5);

    // Bottom-right resize grip indicator
    const rx = cardX + cardW - 4;
    const ry = cardY + cardH - 4;
    ctx.beginPath();
    ctx.moveTo(rx - 7, ry);
    ctx.lineTo(rx, ry - 7);
    ctx.moveTo(rx - 3.5, ry);
    ctx.lineTo(rx, ry - 3.5);
    ctx.strokeStyle = isHoverResize || isDragResize ? accent : "rgba(142, 160, 187, 0.55)";
    ctx.lineWidth = 1.25;
    ctx.stroke();

    ctx.restore();
  }
}
