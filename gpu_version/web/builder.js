"use strict";

(() => {
  // ---------------------------------------------------------------------------
  // Constants & Color Palettes
  // ---------------------------------------------------------------------------
  const RULER_LEFT = 42;
  const RULER_BOTTOM = 24;

  const TYPE_COLORS = {
    Fixed:    { fill: "rgba(148, 163, 184, 0.24)", stroke: "#94a3b8", dot: "#94a3b8", code: 2 },
    Fluid:    { fill: "rgba(56, 189, 248, 0.22)",  stroke: "#38bdf8", dot: "#38bdf8", code: 1 },
    Moving:   { fill: "rgba(245, 158, 11, 0.24)",  stroke: "#f59e0b", dot: "#f59e0b", code: 3 },
    Floating: { fill: "rgba(244, 63, 94, 0.25)",   stroke: "#f43f5e", dot: "#f43f5e", code: 4 },
  };
  const TYPE_CODE_TO_COLOR = {
    1: "#38bdf8", // Fluid
    2: "#94a3b8", // Fixed
    3: "#f59e0b", // Moving
    4: "#f43f5e", // Floating
    5: "#c084fc", // Frozen
  };
  const GROUP_PALETTE = [
    "#38bdf8", "#94a3b8", "#f59e0b", "#f43f5e", "#22c55e",
    "#a855f7", "#2dd4bf", "#fb7185", "#facc15", "#60a5fa",
  ];
  const PROBE_COLORS = {
    pressure: "#c084fc",
    velocity: "#22d3ee",
    water_column: "#4ade80",
  };

  // Compact Turbo colormap LUT (16 stops, interpolated linearly)
  const TURBO_STOPS = [
    [48, 18, 59], [68, 84, 196], [66, 148, 255], [26, 200, 224],
    [35, 232, 148], [134, 248, 70], [220, 228, 36], [254, 168, 32],
    [239, 90, 17], [186, 30, 5], [122, 4, 3],
  ];

  function turboColor(t) {
    const c = Math.max(0, Math.min(1, t));
    const scaled = c * (TURBO_STOPS.length - 1);
    const i0 = Math.floor(scaled);
    const i1 = Math.min(TURBO_STOPS.length - 1, i0 + 1);
    const f = scaled - i0;
    const a = TURBO_STOPS[i0];
    const b = TURBO_STOPS[i1];
    const r = Math.round(a[0] + (b[0] - a[0]) * f);
    const g = Math.round(a[1] + (b[1] - a[1]) * f);
    const bl = Math.round(a[2] + (b[2] - a[2]) * f);
    return `rgb(${r},${g},${bl})`;
  }

  // ---------------------------------------------------------------------------
  // Application State
  // ---------------------------------------------------------------------------
  const state = {
    spec: makeDefaultSpec(),
    templates: [],
    discretization: null,
    discretizing: false,
    discretizeMs: 0,
    discretizeAbort: null,
    discretizeTimer: null,
    lastScriptFilename: "CustomSPHCase.jl",
    lastScriptText: "",

    tool: "select", // select | rectangle | polygon | polyline | circle | probe
    selection: null, // { kind: "shape"|"probe", id: string } | null
    hover: null,

    // Camera (world meters -> screen pixels; +Y goes UP)
    cam: {
      cx: 0.8,
      cy: 0.5,
      scale: 320, // pixels per meter
    },

    // Display & grid options
    snapEnabled: true,
    snapMode: "dx",
    autoDiscretize: true,
    colorMode: "type", // type | group | pressure
    showOutlines: true,
    showParticles: true,
    showGhosts: true,
    showProbes: true,
    dotSize: 3.0,

    // Interactive drawing / dragging
    spaceDown: false,
    panning: false,
    panStart: null,
    dragOp: null, // { kind, ... }
    draft: null,  // active shape being drawn
    cursorWorld: { x: 0, y: 0 },
    cursorSnapped: { x: 0, y: 0 },
    cursorInCanvas: false,

    // Undo/Redo history
    undoStack: [],
    redoStack: [],

    // Live run status polling
    statusPollTimer: null,
    liveRunning: false,
  };

  function makeDefaultSpec() {
    return {
      simulationName: "DamBreak2D",
      dimensions: 2,
      floatType: "Float32",
      dx: 0.02,
      simulationTime: 1.6,
      outputTimes: 0.01,
      saveLocation: "",
      constants: {
        rho0: 1000.0,
        g: 9.81,
        c0: 35.0,
        gamma: 7.0,
        CFL: 0.2,
        deltaPhi: 0.1,
        backgroundPressure: 0.0,
      },
      kernel: { type: "WendlandC2", hMode: "factor", hFactor: 1.3, h: null },
      boundaryMode: "SimpleMDBC",
      viscosity: {
        type: "ArtificialViscosity",
        alpha: 0.02,
        boundaryFactor: 1.0,
        nu0: 1e-6,
        smagorinsky: 0.12,
        blin: 0.0066,
      },
      densityDiffusion: { type: "LinearDensityDiffusion" },
      shiftingMode: "NoShifting",
      timeStepping: "SymplecticTimeStepping",
      gpu: {
        cellSubdivision: 1,
        xCellSubdivision: 4,
        useGraph: true,
        doublePosition: false,
        originShift: true,
        tensileInstabilityControl: false,
        exportSingleVTKHDF: true,
        exportGridCells: false,
        outputVariables: ["Velocity", "Pressure", "Density", "Type", "GroupMarker"],
      },
      shapes: [
        {
          id: "tank", name: "Tank", type: "Fixed", groupMarker: 1, kind: "polyline",
          points: [[0.0, 1.0], [0.0, 0.0], [1.6, 0.0], [1.6, 1.0]],
          thickness: 0.06, side: "right", closed: false,
          sampling: "lattice", includeSurface: true, offset: 0.0,
          zMin: 0.0, zMax: 0.4, hydrostatic: false, waterLevel: null,
        },
        {
          id: "water", name: "WaterColumn", type: "Fluid", groupMarker: 2, kind: "rectangle",
          x: 0.0, y: 0.0, width: 0.6, height: 0.3, angle: 0.0, centered: false,
          sampling: "lattice", includeSurface: false, offset: 0.0,
          zMin: 0.0, zMax: 0.4, hydrostatic: true, waterLevel: 0.3,
        },
      ],
      probes: [
        { id: "p1", name: "P1_Wall", probeType: "pressure", x: 1.56, y: 0.06, z: 0.0, radius: null },
        { id: "h1", name: "H1_Mid", probeType: "water_column", x: 0.9, y: 0.0, z: 0.0, radius: null },
      ],
    };
  }

  function deepClone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function makeId(prefix) {
    return `${prefix}_${Math.random().toString(36).slice(2, 8)}`;
  }

  function roundCoord(v) {
    return Math.round(v * 1e6) / 1e6;
  }

  function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let i = 0;
    let val = bytes;
    while (val >= 1024 && i < units.length - 1) {
      val /= 1024;
      i++;
    }
    return `${val.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
  }

  function formatNumber(n) {
    if (n === null || n === undefined || !Number.isFinite(n)) return "--";
    return Math.round(n).toLocaleString("en-US");
  }

  // ---------------------------------------------------------------------------
  // DOM References
  // ---------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const canvas = $("gridCanvas");
  const ctx = canvas.getContext("2d");
  const canvasStage = $("canvasStage");

  // ---------------------------------------------------------------------------
  // Toast Notifications
  // ---------------------------------------------------------------------------
  function showToast(htmlMsg, level = "info", durationMs = 4500) {
    const container = $("toastContainer");
    const el = document.createElement("div");
    el.className = `toast toast-${level}`;
    el.innerHTML = `<div>${htmlMsg}</div><button class="act-btn" title="Dismiss">✕</button>`;
    const closeBtn = el.querySelector("button");
    const dismiss = () => {
      if (el.parentNode) el.parentNode.removeChild(el);
    };
    closeBtn.addEventListener("click", dismiss);
    container.appendChild(el);
    if (durationMs > 0) setTimeout(dismiss, durationMs);
    return el;
  }

  // ---------------------------------------------------------------------------
  // Undo / Redo
  // ---------------------------------------------------------------------------
  function pushUndo() {
    state.undoStack.push(deepClone(state.spec));
    if (state.undoStack.length > 60) state.undoStack.shift();
    state.redoStack.length = 0;
    updateUndoButtons();
  }

  function updateUndoButtons() {
    $("btnUndo").disabled = state.undoStack.length === 0;
    $("btnRedo").disabled = state.redoStack.length === 0;
  }

  function performUndo() {
    if (state.undoStack.length === 0) return;
    state.redoStack.push(deepClone(state.spec));
    state.spec = state.undoStack.pop();
    syncAllUIFromSpec();
    updateUndoButtons();
    renderCanvas();
    scheduleDiscretize();
  }

  function performRedo() {
    if (state.redoStack.length === 0) return;
    state.undoStack.push(deepClone(state.spec));
    state.spec = state.redoStack.pop();
    syncAllUIFromSpec();
    updateUndoButtons();
    renderCanvas();
    scheduleDiscretize();
  }

  // ---------------------------------------------------------------------------
  // Coordinate Transforms & Snapping
  // ---------------------------------------------------------------------------
  let viewWidth = 800;
  let viewHeight = 600;

  function resizeCanvas() {
    const rect = canvasStage.getBoundingClientRect();
    viewWidth = Math.max(100, Math.floor(rect.width));
    viewHeight = Math.max(100, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(viewWidth * dpr);
    canvas.height = Math.round(viewHeight * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    renderCanvas();
  }

  function plotCenter() {
    return {
      ox: RULER_LEFT + (viewWidth - RULER_LEFT) * 0.5,
      oy: (viewHeight - RULER_BOTTOM) * 0.5,
    };
  }

  function worldToScreen(wx, wy) {
    const { ox, oy } = plotCenter();
    return {
      x: ox + (wx - state.cam.cx) * state.cam.scale,
      y: oy - (wy - state.cam.cy) * state.cam.scale,
    };
  }

  function screenToWorld(sx, sy) {
    const { ox, oy } = plotCenter();
    return {
      x: state.cam.cx + (sx - ox) / state.cam.scale,
      y: state.cam.cy - (sy - oy) / state.cam.scale,
    };
  }

  function currentSnapStep() {
    if (!state.snapEnabled || state.snapMode === "0") return 0;
    const dx = Math.max(1e-5, Number(state.spec.dx) || 0.02);
    if (state.snapMode === "dx") return dx;
    if (state.snapMode === "0.5dx") return 0.5 * dx;
    const v = parseFloat(state.snapMode);
    return Number.isFinite(v) && v > 0 ? v : 0;
  }

  function snapWorld(wx, wy) {
    const step = currentSnapStep();
    if (!step) return { x: roundCoord(wx), y: roundCoord(wy) };
    return {
      x: roundCoord(Math.round(wx / step) * step),
      y: roundCoord(Math.round(wy / step) * step),
    };
  }

  function updateSnapStatus() {
    const step = currentSnapStep();
    $("stSnap").textContent = step > 0 ? `Snap: ${step < 0.01 ? step.toFixed(4) : step.toFixed(3).replace(/0+$/, "").replace(/\.$/, "")} m` : "Snap: Off";
  }

  function fitToGeometry() {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    const expand = (x, y) => {
      if (!Number.isFinite(x) || !Number.isFinite(y)) return;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    };

    for (const s of state.spec.shapes) {
      const rings = shapePreviewRings(s);
      for (const ring of rings) {
        for (const pt of ring) expand(pt[0], pt[1]);
      }
    }
    for (const p of state.spec.probes) {
      expand(p.x, p.y);
    }

    if (!Number.isFinite(minX)) {
      minX = 0; minY = 0; maxX = 4.0; maxY = 3.0;
    }
    const spanX = Math.max(maxX - minX, 0.25);
    const spanY = Math.max(maxY - minY, 0.25);
    const padW = Math.max(80, viewWidth - RULER_LEFT - 40);
    const padH = Math.max(80, viewHeight - RULER_BOTTOM - 50);
    state.cam.cx = 0.5 * (minX + maxX);
    state.cam.cy = 0.5 * (minY + maxY);
    state.cam.scale = Math.max(12, Math.min(4000, Math.min(padW / (spanX * 1.28), padH / (spanY * 1.28))));
    renderCanvas();
  }

  // ---------------------------------------------------------------------------
  // 2D Geometry & Mitred Polyline Wall Preview Helpers
  // ---------------------------------------------------------------------------
  function shapePreviewRings(s) {
    if (s.kind === "rectangle") {
      const x = Number(s.x) || 0;
      const y = Number(s.y) || 0;
      const w = Math.max(1e-6, Number(s.width) || 0.1);
      const h = Math.max(1e-6, Number(s.height) || 0.1);
      const ang = Number(s.angle) || 0;
      const anchorX = x, anchorY = y;
      const x0 = s.centered ? x - w / 2 : x;
      const y0 = s.centered ? y - h / 2 : y;
      const pts = [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]];
      if (Math.abs(ang) > 1e-9) {
        const c = Math.cos(ang), sn = Math.sin(ang);
        return [pts.map(([px, py]) => [
          anchorX + c * (px - anchorX) - sn * (py - anchorY),
          anchorY + sn * (px - anchorX) + c * (py - anchorY),
        ])];
      }
      return [pts];
    }
    if (s.kind === "circle") {
      const cx = Number(s.cx) || 0;
      const cy = Number(s.cy) || 0;
      const r = Math.max(1e-6, Number(s.radius) || 0.1);
      const segs = Math.max(12, Math.min(96, Number(s.segments || s.n) || 48));
      const pts = [];
      for (let i = 0; i < segs; i++) {
        const a = (2 * Math.PI * i) / segs;
        pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
      }
      return [pts];
    }
    if (s.kind === "regular_polygon") {
      const cx = Number(s.cx) || 0;
      const cy = Number(s.cy) || 0;
      const r = Math.max(1e-6, Number(s.radius) || 0.1);
      const sides = Math.max(3, Number(s.sides) || 6);
      const ang = Number(s.angle) || 0;
      const pts = [];
      for (let i = 0; i < sides; i++) {
        const a = ang + (2 * Math.PI * i) / sides;
        pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
      }
      return [pts];
    }
    if (s.kind === "polygon") {
      const verts = Array.isArray(s.vertices) ? s.vertices : [];
      return verts.length >= 2 ? [verts] : [];
    }
    if (s.kind === "polyline") {
      return computePolylineWallRings(s.points || [], Number(s.thickness) || 0.04, s.side || "right", Boolean(s.closed));
    }
    return [];
  }

  function signedArea2D(ring) {
    let a = 0;
    for (let i = 0; i < ring.length; i++) {
      const p = ring[i];
      const q = ring[(i + 1) % ring.length];
      a += p[0] * q[1] - q[0] * p[1];
    }
    return 0.5 * a;
  }

  function offsetPathJS(pts, dist, closed) {
    const n = pts.length;
    if (n < 2) return pts.slice();
    if (Math.abs(dist) < 1e-12) return pts.map((p) => [p[0], p[1]]);
    const edgeCount = closed ? n : n - 1;
    const dirs = [];
    for (let i = 0; i < edgeCount; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % n];
      const dx = b[0] - a[0], dy = b[1] - a[1];
      const len = Math.hypot(dx, dy) || 1;
      dirs.push([dx / len, dy / len]);
    }
    const leftN = (u) => [-u[1], u[0]];
    const out = [];
    for (let i = 0; i < n; i++) {
      if (!closed && i === 0) {
        const nm = leftN(dirs[0]);
        out.push([pts[0][0] + dist * nm[0], pts[0][1] + dist * nm[1]]);
      } else if (!closed && i === n - 1) {
        const nm = leftN(dirs[edgeCount - 1]);
        out.push([pts[n - 1][0] + dist * nm[0], pts[n - 1][1] + dist * nm[1]]);
      } else {
        const u1 = dirs[(i - 1 + edgeCount) % edgeCount];
        const u2 = dirs[i];
        const n1 = leftN(u1), n2 = leftN(u2);
        const denom = 1 + n1[0] * n2[0] + n1[1] * n2[1];
        if (denom < 1e-4) {
          out.push([pts[i][0] + dist * n1[0], pts[i][1] + dist * n1[1]]);
        } else {
          const mx = (n1[0] + n2[0]) / denom;
          const my = (n1[1] + n2[1]) / denom;
          const mlen = Math.hypot(mx, my);
          if (mlen > 4.0) {
            out.push([pts[i][0] + dist * n1[0], pts[i][1] + dist * n1[1]]);
            out.push([pts[i][0] + dist * n2[0], pts[i][1] + dist * n2[1]]);
          } else {
            out.push([pts[i][0] + dist * mx, pts[i][1] + dist * my]);
          }
        }
      }
    }
    return out;
  }

  function computePolylineWallRings(rawPts, thickness, side, closed) {
    if (!Array.isArray(rawPts) || rawPts.length < 2) return [];
    const pts = [];
    for (const p of rawPts) {
      if (!pts.length || Math.hypot(p[0] - pts[pts.length - 1][0], p[1] - pts[pts.length - 1][1]) > 1e-9) {
        pts.push([Number(p[0]), Number(p[1])]);
      }
    }
    if (pts.length < (closed ? 3 : 2)) return [];
    const t = Math.max(1e-5, thickness);
    const s = String(side || "right").toLowerCase();

    if (closed) {
      const ccw = signedArea2D(pts) >= 0;
      let dLo = 0, dHi = 0;
      if (s === "outward") {
        dLo = 0; dHi = ccw ? -t : t;
      } else if (s === "inward") {
        dLo = 0; dHi = ccw ? t : -t;
      } else if (s === "left") {
        dLo = 0; dHi = t;
      } else if (s === "right") {
        dLo = -t; dHi = 0;
      } else {
        dLo = -t / 2; dHi = t / 2;
      }
      const rA = offsetPathJS(pts, dLo, true);
      const rB = offsetPathJS(pts, dHi, true);
      return Math.abs(signedArea2D(rA)) >= Math.abs(signedArea2D(rB)) ? [rA, rB] : [rB, rA];
    } else {
      let dLo = -t, dHi = 0;
      if (s === "left") { dLo = 0; dHi = t; }
      else if (s === "both" || s === "center") { dLo = -t / 2; dHi = t / 2; }
      const right = offsetPathJS(pts, dLo, false);
      const left = offsetPathJS(pts, dHi, false);
      return [right.concat(left.slice().reverse())];
    }
  }

  function pointInRing(px, py, ring) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const xi = ring[i][0], yi = ring[i][1];
      const xj = ring[j][0], yj = ring[j][1];
      if (((yi > py) !== (yj > py)) && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) {
        inside = !inside;
      }
    }
    return inside;
  }

  function pointInShape(wx, wy, s) {
    const rings = shapePreviewRings(s);
    if (!rings.length) return false;
    const inOuter = pointInRing(wx, wy, rings[0]);
    if (!inOuter) return false;
    for (let k = 1; k < rings.length; k++) {
      if (pointInRing(wx, wy, rings[k])) return false;
    }
    return true;
  }

  function distToSegment(px, py, ax, ay, bx, by) {
    const abx = bx - ax, aby = by - ay;
    const ab2 = abx * abx + aby * aby;
    const t = ab2 > 0 ? Math.max(0, Math.min(1, ((px - ax) * abx + (py - ay) * aby) / ab2)) : 0;
    const qx = ax + t * abx, qy = ay + t * aby;
    return { dist: Math.hypot(px - qx, py - qy), qx, qy, t };
  }

  function getShapeHandles(s) {
    if (s.kind === "rectangle") {
      const x = Number(s.x) || 0, y = Number(s.y) || 0;
      const w = Number(s.width) || 0.1, h = Number(s.height) || 0.1;
      return [
        { key: "bl", wx: x,     wy: y },
        { key: "br", wx: x + w, wy: y },
        { key: "tr", wx: x + w, wy: y + h },
        { key: "tl", wx: x,     wy: y + h },
      ];
    }
    if (s.kind === "circle" || s.kind === "regular_polygon") {
      const cx = Number(s.cx) || 0, cy = Number(s.cy) || 0, r = Number(s.radius) || 0.1;
      return [
        { key: "center", wx: cx, wy: cy },
        { key: "radius", wx: cx + r, wy: cy },
      ];
    }
    if (s.kind === "polygon") {
      return (s.vertices || []).map((v, idx) => ({ key: `v_${idx}`, idx, wx: v[0], wy: v[1] }));
    }
    if (s.kind === "polyline") {
      return (s.points || []).map((v, idx) => ({ key: `p_${idx}`, idx, wx: v[0], wy: v[1] }));
    }
    return [];
  }

  function hitTestHandle(sx, sy) {
    if (!state.selection || state.selection.kind !== "shape") return null;
    const s = state.spec.shapes.find((sh) => sh.id === state.selection.id);
    if (!s) return null;
    const handles = getShapeHandles(s);
    for (const h of handles) {
      const pt = worldToScreen(h.wx, h.wy);
      if (Math.hypot(sx - pt.x, sy - pt.y) <= 9) {
        return { shape: s, handle: h };
      }
    }
    return null;
  }

  function hitTestProbe(sx, sy) {
    if (!state.showProbes) return null;
    for (let i = state.spec.probes.length - 1; i >= 0; i--) {
      const pr = state.spec.probes[i];
      const pt = worldToScreen(pr.x, pr.y);
      if (Math.hypot(sx - pt.x, sy - pt.y) <= 10) return pr;
    }
    return null;
  }

  function hitTestShape(wx, wy) {
    // Check in reverse render order so topmost visual region is picked
    for (let i = state.spec.shapes.length - 1; i >= 0; i--) {
      const s = state.spec.shapes[i];
      if (pointInShape(wx, wy, s)) return s;
    }
    return null;
  }

  function translateShape(s, dx, dy) {
    if (s.kind === "rectangle") {
      s.x = roundCoord(s.x + dx);
      s.y = roundCoord(s.y + dy);
    } else if (s.kind === "circle" || s.kind === "regular_polygon") {
      s.cx = roundCoord(s.cx + dx);
      s.cy = roundCoord(s.cy + dy);
    } else if (s.kind === "polygon") {
      s.vertices = s.vertices.map(([x, y]) => [roundCoord(x + dx), roundCoord(y + dy)]);
    } else if (s.kind === "polyline") {
      s.points = s.points.map(([x, y]) => [roundCoord(x + dx), roundCoord(y + dy)]);
    }
  }

  // ---------------------------------------------------------------------------
  // Canvas2D High-DPI Rendering
  // ---------------------------------------------------------------------------
  function niceGridStep(pxPerMeter) {
    const targetPx = 75;
    const raw = targetPx / pxPerMeter;
    const exp = Math.floor(Math.log10(raw));
    const base = Math.pow(10, exp);
    const frac = raw / base;
    let nice = 1;
    if (frac <= 1.5) nice = 1;
    else if (frac <= 3.5) nice = 2;
    else if (frac <= 7.5) nice = 5;
    else nice = 10;
    return nice * base;
  }

  function fmtAxisTick(val, step) {
    const dec = step < 0.01 ? 3 : step < 0.1 ? 2 : step < 1 ? 1 : 0;
    const clean = Math.abs(val) < 1e-10 ? 0 : val;
    return clean.toFixed(dec);
  }

  function renderCanvas() {
    ctx.clearRect(0, 0, viewWidth, viewHeight);
    const plotW = viewWidth - RULER_LEFT;
    const plotH = viewHeight - RULER_BOTTOM;

    // Background
    ctx.fillStyle = "#090e17";
    ctx.fillRect(0, 0, viewWidth, viewHeight);

    ctx.save();
    ctx.beginPath();
    ctx.rect(RULER_LEFT, 0, plotW, plotH);
    ctx.clip();

    // 1. Adaptive Gridlines
    const major = niceGridStep(state.cam.scale);
    const minor = major / 5;
    const tl = screenToWorld(RULER_LEFT, 0);
    const br = screenToWorld(viewWidth, plotH);

    // Minor grid
    if (minor * state.cam.scale >= 8) {
      ctx.strokeStyle = "rgba(35, 48, 71, 0.36)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      const xStart = Math.floor(tl.x / minor) * minor;
      for (let x = xStart; x <= br.x + minor; x += minor) {
        const sx = Math.round(worldToScreen(x, 0).x) + 0.5;
        ctx.moveTo(sx, 0); ctx.lineTo(sx, plotH);
      }
      const yStart = Math.floor(br.y / minor) * minor;
      for (let y = yStart; y <= tl.y + minor; y += minor) {
        const sy = Math.round(worldToScreen(0, y).y) + 0.5;
        ctx.moveTo(RULER_LEFT, sy); ctx.lineTo(viewWidth, sy);
      }
      ctx.stroke();
    }

    // Major grid
    ctx.strokeStyle = "rgba(51, 69, 98, 0.62)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    const xM0 = Math.floor(tl.x / major) * major;
    for (let x = xM0; x <= br.x + major; x += major) {
      const sx = Math.round(worldToScreen(x, 0).x) + 0.5;
      ctx.moveTo(sx, 0); ctx.lineTo(sx, plotH);
    }
    const yM0 = Math.floor(br.y / major) * major;
    for (let y = yM0; y <= tl.y + major; y += major) {
      const sy = Math.round(worldToScreen(0, y).y) + 0.5;
      ctx.moveTo(RULER_LEFT, sy); ctx.lineTo(viewWidth, sy);
    }
    ctx.stroke();

    // Origin axes crosshair
    const orig = worldToScreen(0, 0);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.42)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(RULER_LEFT, Math.round(orig.y) + 0.5);
    ctx.lineTo(viewWidth, Math.round(orig.y) + 0.5);
    ctx.moveTo(Math.round(orig.x) + 0.5, 0);
    ctx.lineTo(Math.round(orig.x) + 0.5, plotH);
    ctx.stroke();

    // 2. Shape Outlines & Translucent Fills
    if (state.showOutlines) {
      for (const s of state.spec.shapes) {
        const isSel = state.selection && state.selection.kind === "shape" && state.selection.id === s.id;
        drawShape(s, isSel);
      }
    }

    // 3. Exact Julia Discretized Particles Overlay
    if (state.showParticles && state.discretization && state.discretization.particles) {
      drawDiscretizedParticles(state.discretization.particles);
    }

    // 4. mDBC Ghost Points & Normal Vectors
    if (state.showGhosts && state.discretization && state.discretization.ghosts) {
      drawGhostNormals(state.discretization.ghosts);
    }

    // 5. Measurement Probes
    if (state.showProbes) {
      for (const pr of state.spec.probes) {
        const isSel = state.selection && state.selection.kind === "probe" && state.selection.id === pr.id;
        drawProbe(pr, isSel);
      }
    }

    // 6. Selected Shape Edit Handles
    if (state.selection && state.selection.kind === "shape") {
      const s = state.spec.shapes.find((sh) => sh.id === state.selection.id);
      if (s) drawShapeHandles(s);
    }

    // 7. Active Draft Shape (while drawing)
    if (state.draft) {
      drawDraftOverlay();
    }

    // 8. Snap Cursor Reticle (when using a drawing tool)
    if (state.cursorInCanvas && state.tool !== "select" && !state.panning) {
      const sc = worldToScreen(state.cursorSnapped.x, state.cursorSnapped.y);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sc.x - 7, sc.y); ctx.lineTo(sc.x + 7, sc.y);
      ctx.moveTo(sc.x, sc.y - 7); ctx.lineTo(sc.x, sc.y + 7);
      ctx.stroke();
    }

    ctx.restore();

    // 9. World Axis Rulers (Left Y, Bottom X)
    drawRulers(major, tl, br, plotW, plotH);
  }

  function drawShape(s, isSel) {
    const rings = shapePreviewRings(s);
    if (!rings.length) return;
    const style = TYPE_COLORS[s.type] || TYPE_COLORS.Fixed;

    ctx.save();
    ctx.beginPath();
    for (const ring of rings) {
      if (!ring.length) continue;
      const p0 = worldToScreen(ring[0][0], ring[0][1]);
      ctx.moveTo(p0.x, p0.y);
      for (let i = 1; i < ring.length; i++) {
        const p = worldToScreen(ring[i][0], ring[i][1]);
        ctx.lineTo(p.x, p.y);
      }
      ctx.closePath();
    }
    ctx.fillStyle = style.fill;
    ctx.fill("evenodd");
    ctx.strokeStyle = isSel ? "#ffffff" : style.stroke;
    ctx.lineWidth = isSel ? 2.2 : 1.4;
    if (s.type === "Moving") ctx.setLineDash([6, 4]);
    else if (s.type === "Floating") ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw polyline spine subtly when selected
    if (isSel && s.kind === "polyline" && Array.isArray(s.points) && s.points.length >= 2) {
      ctx.beginPath();
      const sp0 = worldToScreen(s.points[0][0], s.points[0][1]);
      ctx.moveTo(sp0.x, sp0.y);
      for (let i = 1; i < s.points.length; i++) {
        const sp = worldToScreen(s.points[i][0], s.points[i][1]);
        ctx.lineTo(sp.x, sp.y);
      }
      if (s.closed) ctx.closePath();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.9)";
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Label near centroid / bounding box center
    let sumX = 0, sumY = 0, cnt = 0;
    for (const pt of rings[0]) { sumX += pt[0]; sumY += pt[1]; cnt++; }
    if (cnt > 0) {
      const c = worldToScreen(sumX / cnt, sumY / cnt);
      ctx.font = "600 11px 'Segoe UI', system-ui, sans-serif";
      const label = state.spec.dimensions === 3
        ? `${s.name} [z:${Number(s.zMin ?? 0).toFixed(2)}..${Number(s.zMax ?? 0.4).toFixed(2)}]`
        : s.name;
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = "rgba(9, 14, 23, 0.72)";
      ctx.fillRect(c.x - tw / 2 - 4, c.y - 8, tw + 8, 16);
      ctx.fillStyle = isSel ? "#ffffff" : "#cbd5e1";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, c.x, c.y);
    }
    ctx.restore();
  }

  function drawShapeHandles(s) {
    const handles = getShapeHandles(s);
    ctx.save();
    for (const h of handles) {
      const p = worldToScreen(h.wx, h.wy);
      ctx.fillStyle = h.key === "radius" ? "#f59e0b" : "#38bdf8";
      ctx.strokeStyle = "#0b1019";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawDiscretizedParticles(pts) {
    const xs = pts.x || [];
    const ys = pts.y || [];
    const types = pts.type || [];
    const groups = pts.group || [];
    const pressures = pts.pressure || [];
    const n = xs.length;
    if (n === 0) return;

    const r = state.dotSize;
    const half = r * 0.5;
    const { ox, oy } = plotCenter();
    const cx = state.cam.cx, cy = state.cam.cy, sc = state.cam.scale;

    if (state.colorMode === "type") {
      const buckets = new Map();
      for (let i = 0; i < n; i++) {
        const col = TYPE_CODE_TO_COLOR[types[i]] || "#cbd5e1";
        let arr = buckets.get(col);
        if (!arr) { arr = []; buckets.set(col, arr); }
        arr.push(i);
      }
      for (const [col, idxs] of buckets) {
        ctx.fillStyle = col;
        for (let k = 0; k < idxs.length; k++) {
          const i = idxs[k];
          const sx = ox + (xs[i] - cx) * sc;
          const sy = oy - (ys[i] - cy) * sc;
          if (sx < RULER_LEFT - r || sx > viewWidth + r || sy < -r || sy > viewHeight) continue;
          ctx.fillRect(sx - half, sy - half, r, r);
        }
      }
    } else if (state.colorMode === "group") {
      const buckets = new Map();
      for (let i = 0; i < n; i++) {
        const g = Math.abs(groups[i] || 0) % GROUP_PALETTE.length;
        const col = GROUP_PALETTE[g];
        let arr = buckets.get(col);
        if (!arr) { arr = []; buckets.set(col, arr); }
        arr.push(i);
      }
      for (const [col, idxs] of buckets) {
        ctx.fillStyle = col;
        for (let k = 0; k < idxs.length; k++) {
          const i = idxs[k];
          const sx = ox + (xs[i] - cx) * sc;
          const sy = oy - (ys[i] - cy) * sc;
          if (sx < RULER_LEFT - r || sx > viewWidth + r || sy < -r || sy > viewHeight) continue;
          ctx.fillRect(sx - half, sy - half, r, r);
        }
      }
    } else if (state.colorMode === "pressure") {
      let pMin = Infinity, pMax = -Infinity;
      for (let i = 0; i < n; i++) {
        const p = pressures[i];
        if (p < pMin) pMin = p;
        if (p > pMax) pMax = p;
      }
      if (!Number.isFinite(pMin) || pMax <= pMin + 1e-9) { pMin = 0; pMax = 1; }
      $("pLegMax").textContent = pMax >= 1000 ? `${(pMax / 1000).toFixed(1)}k` : pMax.toFixed(0);
      $("pLegMid").textContent = ((pMin + pMax) * 0.5) >= 1000 ? `${((pMin + pMax) * 0.0005).toFixed(1)}k` : ((pMin + pMax) * 0.5).toFixed(0);
      $("pLegMin").textContent = pMin.toFixed(0);

      // Quantize into 24 color buckets for fast Canvas2D fillRect batching
      const BINS = 24;
      const buckets = Array.from({ length: BINS }, () => []);
      const invSpan = 1 / (pMax - pMin);
      for (let i = 0; i < n; i++) {
        const b = Math.max(0, Math.min(BINS - 1, Math.floor((pressures[i] - pMin) * invSpan * (BINS - 1))));
        buckets[b].push(i);
      }
      for (let b = 0; b < BINS; b++) {
        const idxs = buckets[b];
        if (!idxs.length) continue;
        ctx.fillStyle = turboColor(b / (BINS - 1));
        for (let k = 0; k < idxs.length; k++) {
          const i = idxs[k];
          const sx = ox + (xs[i] - cx) * sc;
          const sy = oy - (ys[i] - cy) * sc;
          if (sx < RULER_LEFT - r || sx > viewWidth + r || sy < -r || sy > viewHeight) continue;
          ctx.fillRect(sx - half, sy - half, r, r);
        }
      }
    }
  }

  function drawGhostNormals(ghosts) {
    const px = ghosts.px || [], py = ghosts.py || [];
    const gx = ghosts.gx || [], gy = ghosts.gy || [];
    const n = px.length;
    if (n === 0) return;
    const { ox, oy } = plotCenter();
    const cx = state.cam.cx, cy = state.cam.cy, sc = state.cam.scale;

    ctx.save();
    ctx.strokeStyle = "rgba(45, 212, 191, 0.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const sx1 = ox + (px[i] - cx) * sc;
      const sy1 = oy - (py[i] - cy) * sc;
      const sx2 = ox + (gx[i] - cx) * sc;
      const sy2 = oy - (gy[i] - cy) * sc;
      ctx.moveTo(sx1, sy1);
      ctx.lineTo(sx2, sy2);
    }
    ctx.stroke();

    ctx.fillStyle = "rgba(45, 212, 191, 0.9)";
    for (let i = 0; i < n; i++) {
      const sx2 = ox + (gx[i] - cx) * sc;
      const sy2 = oy - (gy[i] - cy) * sc;
      ctx.fillRect(sx2 - 1.3, sy2 - 1.3, 2.6, 2.6);
    }
    ctx.restore();
  }

  function drawProbe(pr, isSel) {
    const p = worldToScreen(pr.x, pr.y);
    const col = PROBE_COLORS[pr.probeType] || "#c084fc";
    ctx.save();
    if (pr.probeType === "water_column") {
      // Vertical gauge ray upwards
      ctx.strokeStyle = isSel ? "#ffffff" : "rgba(74, 222, 128, 0.55)";
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(p.x, Math.max(0, p.y - 90));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    // Diamond marker
    const s = isSel ? 7.5 : 6;
    ctx.fillStyle = col;
    ctx.strokeStyle = isSel ? "#ffffff" : "#090e17";
    ctx.lineWidth = isSel ? 2 : 1.5;
    ctx.beginPath();
    ctx.moveTo(p.x, p.y - s);
    ctx.lineTo(p.x + s, p.y);
    ctx.lineTo(p.x, p.y + s);
    ctx.lineTo(p.x - s, p.y);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.font = "700 10.5px 'Cascadia Code', monospace";
    const tw = ctx.measureText(pr.name).width;
    ctx.fillStyle = "rgba(9, 14, 23, 0.82)";
    ctx.fillRect(p.x + 8, p.y - 8, tw + 6, 15);
    ctx.fillStyle = col;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(pr.name, p.x + 11, p.y);
    ctx.restore();
  }

  function drawCallout(sx, sy, text) {
    ctx.save();
    ctx.font = "600 11px 'Cascadia Code', monospace";
    const tw = ctx.measureText(text).width;
    ctx.fillStyle = "rgba(15, 22, 35, 0.92)";
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(sx - tw / 2 - 6, sy - 10, tw + 12, 20, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#e0f2fe";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, sx, sy);
    ctx.restore();
  }

  function drawDraftOverlay() {
    const d = state.draft;
    if (!d) return;
    ctx.save();
    if (d.kind === "rectangle") {
      const x0 = Math.min(d.x0, d.x1), y0 = Math.min(d.y0, d.y1);
      const w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
      const a = worldToScreen(x0, y0 + h);
      const b = worldToScreen(x0 + w, y0);
      ctx.fillStyle = "rgba(56, 189, 248, 0.18)";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      ctx.fillRect(a.x, a.y, b.x - a.x, b.y - a.y);
      ctx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
      ctx.setLineDash([]);
      drawCallout((a.x + b.x) * 0.5, a.y - 16, `${w.toFixed(3)} × ${h.toFixed(3)} m`);
    } else if (d.kind === "circle") {
      const r = Math.hypot(d.x1 - d.cx, d.y1 - d.cy);
      const c = worldToScreen(d.cx, d.cy);
      const rp = r * state.cam.scale;
      ctx.fillStyle = "rgba(56, 189, 248, 0.18)";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.arc(c.x, c.y, rp, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      const edge = worldToScreen(d.x1, d.y1);
      ctx.beginPath();
      ctx.moveTo(c.x, c.y); ctx.lineTo(edge.x, edge.y);
      ctx.stroke();
      ctx.setLineDash([]);
      drawCallout((c.x + edge.x) * 0.5, (c.y + edge.y) * 0.5 - 16, `r = ${r.toFixed(3)} m`);
    } else if (d.kind === "polygon" || d.kind === "polyline") {
      const pts = d.points.concat([[state.cursorSnapped.x, state.cursorSnapped.y]]);
      if (d.kind === "polyline" && pts.length >= 2) {
        const thick = 3 * (Number(state.spec.dx) || 0.02);
        const side = $("selDrawWallSide").value || "right";
        const rings = computePolylineWallRings(pts, thick, side, false);
        if (rings.length) {
          ctx.beginPath();
          const p0 = worldToScreen(rings[0][0][0], rings[0][0][1]);
          ctx.moveTo(p0.x, p0.y);
          for (let i = 1; i < rings[0].length; i++) {
            const p = worldToScreen(rings[0][i][0], rings[0][i][1]);
            ctx.lineTo(p.x, p.y);
          }
          ctx.closePath();
          ctx.fillStyle = "rgba(148, 163, 184, 0.28)";
          ctx.fill();
          ctx.strokeStyle = "#94a3b8";
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }
      }
      ctx.beginPath();
      const s0 = worldToScreen(pts[0][0], pts[0][1]);
      ctx.moveTo(s0.x, s0.y);
      for (let i = 1; i < pts.length; i++) {
        const sp = worldToScreen(pts[i][0], pts[i][1]);
        ctx.lineTo(sp.x, sp.y);
      }
      if (d.kind === "polygon" && pts.length >= 3) {
        ctx.closePath();
        ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
        ctx.fill();
      }
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      for (let i = 0; i < d.points.length; i++) {
        const vp = worldToScreen(d.points[i][0], d.points[i][1]);
        ctx.fillStyle = i === 0 ? "#22c55e" : "#38bdf8";
        ctx.beginPath();
        ctx.arc(vp.x, vp.y, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
      if (pts.length >= 2) {
        const prev = pts[pts.length - 2];
        const curr = pts[pts.length - 1];
        const segLen = Math.hypot(curr[0] - prev[0], curr[1] - prev[1]);
        const mid = worldToScreen(0.5 * (prev[0] + curr[0]), 0.5 * (prev[1] + curr[1]));
        if (segLen > 1e-6) drawCallout(mid.x, mid.y - 16, `${segLen.toFixed(3)} m`);
      }
    }
    ctx.restore();
  }

  function drawRulers(major, tl, br, plotW, plotH) {
    // Left Y ruler
    ctx.fillStyle = "#0e1522";
    ctx.fillRect(0, 0, RULER_LEFT, plotH);
    ctx.strokeStyle = "#233047";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(RULER_LEFT - 0.5, 0);
    ctx.lineTo(RULER_LEFT - 0.5, plotH);
    ctx.stroke();

    ctx.fillStyle = "#8ea0bb";
    ctx.font = "10px 'Cascadia Code', monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yStart = Math.floor(br.y / major) * major;
    for (let y = yStart; y <= tl.y + major; y += major) {
      const sy = worldToScreen(0, y).y;
      if (sy < 6 || sy > plotH - 6) continue;
      ctx.strokeStyle = "#334155";
      ctx.beginPath();
      ctx.moveTo(RULER_LEFT - 5, Math.round(sy) + 0.5);
      ctx.lineTo(RULER_LEFT, Math.round(sy) + 0.5);
      ctx.stroke();
      ctx.fillText(fmtAxisTick(y, major), RULER_LEFT - 7, sy);
    }

    // Bottom X ruler
    ctx.fillStyle = "#0e1522";
    ctx.fillRect(0, plotH, viewWidth, RULER_BOTTOM);
    ctx.strokeStyle = "#233047";
    ctx.beginPath();
    ctx.moveTo(0, plotH + 0.5);
    ctx.lineTo(viewWidth, plotH + 0.5);
    ctx.stroke();

    ctx.fillStyle = "#8ea0bb";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xStart = Math.floor(tl.x / major) * major;
    for (let x = xStart; x <= br.x + major; x += major) {
      const sx = worldToScreen(x, 0).x;
      if (sx < RULER_LEFT + 14 || sx > viewWidth - 14) continue;
      ctx.strokeStyle = "#334155";
      ctx.beginPath();
      ctx.moveTo(Math.round(sx) + 0.5, plotH);
      ctx.lineTo(Math.round(sx) + 0.5, plotH + 5);
      ctx.stroke();
      ctx.fillText(fmtAxisTick(x, major), sx, plotH + 7);
    }

    // Corner axis tag
    ctx.fillStyle = "#0b1019";
    ctx.fillRect(0, plotH, RULER_LEFT, RULER_BOTTOM);
    ctx.strokeStyle = "#233047";
    ctx.strokeRect(0.5, plotH + 0.5, RULER_LEFT - 1, RULER_BOTTOM - 1);
    ctx.fillStyle = "#38bdf8";
    ctx.font = "700 9.5px 'Cascadia Code', monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("X/Y m", RULER_LEFT * 0.5, plotH + RULER_BOTTOM * 0.5);
  }

  // ---------------------------------------------------------------------------
  // Canvas Pointer & Keyboard Interaction
  // ---------------------------------------------------------------------------
  function getCanvasPos(ev) {
    const rect = canvas.getBoundingClientRect();
    return { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
  }

  function nextGroupMarker(type) {
    if (type === "Fixed") return 1;
    if (type === "Fluid") return 2;
    const used = state.spec.shapes.map((s) => Number(s.groupMarker) || 0);
    return Math.max(3, ...used) + 1;
  }

  function makeNewShapeBase(kind, preferredType) {
    const type = preferredType || $("selDrawType").value || "Fluid";
    const count = state.spec.shapes.length + 1;
    const base = {
      id: makeId(kind),
      name: `${type}_${count}`,
      type,
      groupMarker: nextGroupMarker(type),
      kind,
      sampling: "lattice",
      includeSurface: type !== "Fluid",
      offset: 0.0,
      zMin: 0.0,
      zMax: 0.4,
      hydrostatic: type === "Fluid" && (Number(state.spec.constants.g) || 0) > 0,
      waterLevel: null,
    };
    if (type === "Moving") {
      base.motion = { velocity: 0.5, startTime: 0.0, duration: Number(state.spec.simulationTime) || 2.0, dirX: 1.0, dirY: 0.0, dirZ: 0.0, moveParticles: true };
    }
    if (type === "Floating") {
      base.floating = { relativeWeight: 0.7, pauseTime: 0.0 };
    }
    return base;
  }

  function finalizeDraftPoly() {
    const d = state.draft;
    if (!d) return;
    if (d.kind === "polygon" && d.points.length >= 3) {
      pushUndo();
      const s = makeNewShapeBase("polygon");
      s.vertices = d.points.map(([x, y]) => [roundCoord(x), roundCoord(y)]);
      state.spec.shapes.push(s);
      state.selection = { kind: "shape", id: s.id };
      state.draft = null;
      refreshAfterGeometryEdit();
    } else if (d.kind === "polyline" && d.points.length >= 2) {
      pushUndo();
      const wallType = $("selDrawType").value === "Fluid" ? "Fixed" : $("selDrawType").value;
      const s = makeNewShapeBase("polyline", wallType);
      s.name = `Wall_${state.spec.shapes.length + 1}`;
      s.points = d.points.map(([x, y]) => [roundCoord(x), roundCoord(y)]);
      s.thickness = roundCoord(3 * (Number(state.spec.dx) || 0.02));
      s.side = $("selDrawWallSide").value || "right";
      s.closed = false;
      // Insert Fixed walls before Fluid regions by default so wall owns overlapping lattice points!
      const firstFluidIdx = state.spec.shapes.findIndex((sh) => sh.type === "Fluid");
      if (wallType !== "Fluid" && firstFluidIdx >= 0) {
        state.spec.shapes.splice(firstFluidIdx, 0, s);
      } else {
        state.spec.shapes.push(s);
      }
      state.selection = { kind: "shape", id: s.id };
      state.draft = null;
      refreshAfterGeometryEdit();
    } else {
      state.draft = null;
      renderCanvas();
    }
  }

  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());

  canvas.addEventListener("mousedown", (ev) => {
    const pos = getCanvasPos(ev);
    const w = screenToWorld(pos.x, pos.y);
    const sw = snapWorld(w.x, w.y);

    // Pan with Middle button, Right button, or Space + Left button
    if (ev.button === 1 || ev.button === 2 || (ev.button === 0 && state.spaceDown)) {
      state.panning = true;
      state.panStart = { sx: pos.x, sy: pos.y, cx: state.cam.cx, cy: state.cam.cy };
      canvas.classList.add("panning");
      return;
    }
    if (ev.button !== 0) return;

    if (state.tool === "select") {
      // 1. Check handles of currently selected shape
      const hitH = hitTestHandle(pos.x, pos.y);
      if (hitH) {
        pushUndo();
        state.dragOp = {
          kind: "handle",
          shape: hitH.shape,
          handle: hitH.handle,
          origShape: deepClone(hitH.shape),
        };
        return;
      }
      // 2. Check probes
      const hitP = hitTestProbe(pos.x, pos.y);
      if (hitP) {
        state.selection = { kind: "probe", id: hitP.id };
        pushUndo();
        state.dragOp = {
          kind: "move_probe",
          probe: hitP,
          startW: w,
          origX: hitP.x,
          origY: hitP.y,
        };
        renderRegionsList();
        renderProbeList();
        renderInspector();
        renderCanvas();
        return;
      }
      // 3. Check shapes
      const hitS = hitTestShape(w.x, w.y);
      if (hitS) {
        state.selection = { kind: "shape", id: hitS.id };
        pushUndo();
        state.dragOp = {
          kind: "move_shape",
          shape: hitS,
          startW: w,
          origShape: deepClone(hitS),
          moved: false,
        };
        renderRegionsList();
        renderProbeList();
        renderInspector();
        renderCanvas();
        return;
      }
      // Clicked empty space -> clear selection
      state.selection = null;
      renderRegionsList();
      renderProbeList();
      renderInspector();
      renderCanvas();
    } else if (state.tool === "rectangle") {
      state.draft = { kind: "rectangle", x0: sw.x, y0: sw.y, x1: sw.x, y1: sw.y };
      renderCanvas();
    } else if (state.tool === "circle") {
      state.draft = { kind: "circle", cx: sw.x, cy: sw.y, x1: sw.x, y1: sw.y };
      renderCanvas();
    } else if (state.tool === "polygon" || state.tool === "polyline") {
      if (!state.draft) {
        state.draft = { kind: state.tool, points: [[sw.x, sw.y]] };
      } else {
        // Click near first vertex of polygon (>=3 pts) closes it
        if (state.tool === "polygon" && state.draft.points.length >= 3) {
          const p0 = worldToScreen(state.draft.points[0][0], state.draft.points[0][1]);
          if (Math.hypot(pos.x - p0.x, pos.y - p0.y) <= 10) {
            finalizeDraftPoly();
            return;
          }
        }
        const last = state.draft.points[state.draft.points.length - 1];
        if (Math.hypot(sw.x - last[0], sw.y - last[1]) > 1e-7) {
          state.draft.points.push([sw.x, sw.y]);
        }
      }
      renderCanvas();
    } else if (state.tool === "probe") {
      pushUndo();
      const ptype = $("selProbeDefaultType").value || "pressure";
      const prefix = ptype === "pressure" ? "P" : ptype === "velocity" ? "V" : "H";
      const pr = {
        id: makeId("probe"),
        name: `${prefix}${state.spec.probes.length + 1}`,
        probeType: ptype,
        x: sw.x,
        y: sw.y,
        z: 0.0,
        radius: null,
      };
      state.spec.probes.push(pr);
      state.selection = { kind: "probe", id: pr.id };
      renderProbeList();
      renderInspector();
      renderCanvas();
    }
  });

  canvas.addEventListener("dblclick", (ev) => {
    const pos = getCanvasPos(ev);
    const w = screenToWorld(pos.x, pos.y);
    const sw = snapWorld(w.x, w.y);

    if (state.draft && (state.draft.kind === "polygon" || state.draft.kind === "polyline")) {
      finalizeDraftPoly();
      return;
    }

    // In Select mode, double-clicking an edge of a selected polygon/polyline inserts a vertex!
    if (state.tool === "select" && state.selection && state.selection.kind === "shape") {
      const s = state.spec.shapes.find((sh) => sh.id === state.selection.id);
      if (s && (s.kind === "polygon" || s.kind === "polyline")) {
        const pts = s.kind === "polygon" ? s.vertices : s.points;
        const closed = s.kind === "polygon" || Boolean(s.closed);
        const segCount = closed ? pts.length : pts.length - 1;
        let bestIdx = -1, bestDistPx = 12;
        for (let i = 0; i < segCount; i++) {
          const a = worldToScreen(pts[i][0], pts[i][1]);
          const b = worldToScreen(pts[(i + 1) % pts.length][0], pts[(i + 1) % pts.length][1]);
          const res = distToSegment(pos.x, pos.y, a.x, a.y, b.x, b.y);
          if (res.dist < bestDistPx) {
            bestDistPx = res.dist;
            bestIdx = i + 1;
          }
        }
        if (bestIdx >= 0) {
          pushUndo();
          pts.splice(bestIdx, 0, [sw.x, sw.y]);
          refreshAfterGeometryEdit();
        }
      }
    }
  });

  window.addEventListener("mousemove", (ev) => {
    const pos = getCanvasPos(ev);
    const inside = pos.x >= 0 && pos.x <= viewWidth && pos.y >= 0 && pos.y <= viewHeight;
    state.cursorInCanvas = inside;
    const w = screenToWorld(pos.x, pos.y);
    const sw = snapWorld(w.x, w.y);
    state.cursorWorld = w;
    state.cursorSnapped = sw;

    if (inside) {
      $("stCursor").textContent = `X: ${sw.x.toFixed(3)} m, Y: ${sw.y.toFixed(3)} m`;
    }

    if (state.panning && state.panStart) {
      const dxPx = pos.x - state.panStart.sx;
      const dyPx = pos.y - state.panStart.sy;
      state.cam.cx = state.panStart.cx - dxPx / state.cam.scale;
      state.cam.cy = state.panStart.cy + dyPx / state.cam.scale;
      renderCanvas();
      return;
    }

    if (state.dragOp) {
      const op = state.dragOp;
      if (op.kind === "move_shape") {
        const dxRaw = w.x - op.startW.x;
        const dyRaw = w.y - op.startW.y;
        const step = currentSnapStep();
        const dx = step ? Math.round(dxRaw / step) * step : dxRaw;
        const dy = step ? Math.round(dyRaw / step) * step : dyRaw;
        Object.assign(op.shape, deepClone(op.origShape));
        translateShape(op.shape, dx, dy);
        op.moved = true;
        renderInspector();
        renderCanvas();
      } else if (op.kind === "move_probe") {
        op.probe.x = sw.x;
        op.probe.y = sw.y;
        renderInspector();
        renderProbeList();
        renderCanvas();
      } else if (op.kind === "handle") {
        const s = op.shape;
        const key = op.handle.key;
        const minSize = Math.max(Number(state.spec.dx) || 0.02, 0.005);
        if (s.kind === "rectangle") {
          const ox0 = op.origShape.x, oy0 = op.origShape.y;
          const ox1 = ox0 + op.origShape.width, oy1 = oy0 + op.origShape.height;
          let x0 = ox0, y0 = oy0, x1 = ox1, y1 = oy1;
          if (key === "bl") { x0 = sw.x; y0 = sw.y; }
          else if (key === "br") { x1 = sw.x; y0 = sw.y; }
          else if (key === "tr") { x1 = sw.x; y1 = sw.y; }
          else if (key === "tl") { x0 = sw.x; y1 = sw.y; }
          s.x = roundCoord(Math.min(x0, x1));
          s.y = roundCoord(Math.min(y0, y1));
          s.width = roundCoord(Math.max(minSize, Math.abs(x1 - x0)));
          s.height = roundCoord(Math.max(minSize, Math.abs(y1 - y0)));
        } else if (s.kind === "circle" || s.kind === "regular_polygon") {
          if (key === "center") {
            s.cx = sw.x; s.cy = sw.y;
          } else if (key === "radius") {
            s.radius = roundCoord(Math.max(minSize, Math.hypot(sw.x - s.cx, sw.y - s.cy)));
          }
        } else if (s.kind === "polygon") {
          s.vertices[op.handle.idx] = [sw.x, sw.y];
        } else if (s.kind === "polyline") {
          s.points[op.handle.idx] = [sw.x, sw.y];
        }
        renderInspector();
        renderCanvas();
      }
      return;
    }

    if (state.draft) {
      if (state.draft.kind === "rectangle" || state.draft.kind === "circle") {
        state.draft.x1 = sw.x;
        state.draft.y1 = sw.y;
      }
      renderCanvas();
    } else if (inside && state.tool !== "select") {
      renderCanvas();
    }
  });

  window.addEventListener("mouseup", () => {
    if (state.panning) {
      state.panning = false;
      state.panStart = null;
      canvas.classList.remove("panning");
      return;
    }

    if (state.dragOp) {
      const op = state.dragOp;
      state.dragOp = null;
      if (op.kind === "move_shape" && !op.moved) {
        // Click without dragging: drop redundant undo snapshot
        state.undoStack.pop();
        updateUndoButtons();
      } else {
        refreshAfterGeometryEdit();
      }
      return;
    }

    if (state.draft && (state.draft.kind === "rectangle" || state.draft.kind === "circle")) {
      const d = state.draft;
      state.draft = null;
      const minSize = Math.max((Number(state.spec.dx) || 0.02) * 0.5, 0.005);
      if (d.kind === "rectangle") {
        const w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
        if (w >= minSize && h >= minSize) {
          pushUndo();
          const s = makeNewShapeBase("rectangle");
          s.x = roundCoord(Math.min(d.x0, d.x1));
          s.y = roundCoord(Math.min(d.y0, d.y1));
          s.width = roundCoord(w);
          s.height = roundCoord(h);
          s.angle = 0.0;
          s.centered = false;
          if (s.type === "Fluid") s.waterLevel = roundCoord(s.y + s.height);
          state.spec.shapes.push(s);
          state.selection = { kind: "shape", id: s.id };
          refreshAfterGeometryEdit();
        } else {
          renderCanvas();
        }
      } else if (d.kind === "circle") {
        const r = Math.hypot(d.x1 - d.cx, d.y1 - d.cy);
        if (r >= minSize) {
          pushUndo();
          const s = makeNewShapeBase("circle");
          s.cx = roundCoord(d.cx);
          s.cy = roundCoord(d.cy);
          s.radius = roundCoord(r);
          s.n = 64;
          if (s.type === "Floating" && state.spec.dimensions === 2) s.sampling = "conforming";
          state.spec.shapes.push(s);
          state.selection = { kind: "shape", id: s.id };
          refreshAfterGeometryEdit();
        } else {
          renderCanvas();
        }
      }
    }
  });

  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const pos = getCanvasPos(ev);
    const before = screenToWorld(pos.x, pos.y);
    const factor = Math.exp(-ev.deltaY * 0.0014);
    state.cam.scale = Math.max(8, Math.min(8000, state.cam.scale * factor));
    const after = screenToWorld(pos.x, pos.y);
    state.cam.cx += before.x - after.x;
    state.cam.cy += before.y - after.y;
    renderCanvas();
  }, { passive: false });

  function isTypingInInput(target) {
    if (!target) return false;
    const tag = target.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable;
  }

  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (!$("scriptModal").classList.contains("hidden")) {
        $("scriptModal").classList.add("hidden");
        return;
      }
      if (state.draft) {
        state.draft = null;
        renderCanvas();
        return;
      }
      setTool("select");
      return;
    }

    if (isTypingInInput(ev.target)) return;

    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
      ev.preventDefault();
      if (ev.shiftKey) performRedo();
      else performUndo();
      return;
    }
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "y") {
      ev.preventDefault();
      performRedo();
      return;
    }

    if (ev.code === "Space") {
      state.spaceDown = true;
      canvas.classList.add("panning");
      ev.preventDefault();
      return;
    }

    if (ev.key === "Enter" && state.draft && (state.draft.kind === "polygon" || state.draft.kind === "polyline")) {
      ev.preventDefault();
      finalizeDraftPoly();
      return;
    }

    if (ev.key === "Backspace" && state.draft && (state.draft.kind === "polygon" || state.draft.kind === "polyline")) {
      ev.preventDefault();
      state.draft.points.pop();
      if (state.draft.points.length === 0) state.draft = null;
      renderCanvas();
      return;
    }

    if (ev.key === "Delete" || ev.key === "Backspace") {
      if (state.selection) {
        ev.preventDefault();
        deleteSelected();
      }
      return;
    }

    const k = ev.key.toLowerCase();
    if (k === "v") setTool("select");
    else if (k === "r") setTool("rectangle");
    else if (k === "p") setTool("polygon");
    else if (k === "w") setTool("polyline");
    else if (k === "c") setTool("circle");
    else if (k === "m") setTool("probe");
    else if (k === "f") fitToGeometry();
  });

  window.addEventListener("keyup", (ev) => {
    if (ev.code === "Space") {
      state.spaceDown = false;
      if (!state.panning) canvas.classList.remove("panning");
    }
  });

  // ---------------------------------------------------------------------------
  // Tool Management
  // ---------------------------------------------------------------------------
  const TOOL_META = {
    select:    { label: "Select (V)",  hint: "Click shape/probe to select, drag body to move, drag handles to resize, double-click polygon/wall edge to insert vertex, Del to delete." },
    rectangle: { label: "Rect (R)",    hint: "Click and drag on the grid to draw a filled rectangle. Snap step applies to corners." },
    polygon:   { label: "Polygon (P)", hint: "Click vertices on the grid. Click first green vertex, double-click, or press Enter to close. Backspace removes last vertex, Esc cancels." },
    polyline:  { label: "Wall (W)",    hint: "Click wall path vertices (live thick wall preview). Double-click or press Enter to finish. Choose Wall Side above (Right / Left / Center)." },
    circle:    { label: "Circle (C)",  hint: "Click center point on the grid and drag outward to set radius." },
    probe:     { label: "Probe (M)",   hint: "Click anywhere on the grid to place a Pressure, Velocity, or Water Column measurement probe." },
  };

  function setTool(tool) {
    state.tool = tool;
    state.draft = null;
    document.querySelectorAll(".tool-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tool === tool);
    });
    canvas.classList.toggle("tool-select", tool === "select");
    const meta = TOOL_META[tool] || TOOL_META.select;
    $("activeToolBadge").textContent = meta.label;
    $("toolHint").textContent = meta.hint;
    renderCanvas();
  }

  function deleteSelected() {
    if (!state.selection) return;
    pushUndo();
    if (state.selection.kind === "shape") {
      state.spec.shapes = state.spec.shapes.filter((s) => s.id !== state.selection.id);
    } else if (state.selection.kind === "probe") {
      state.spec.probes = state.spec.probes.filter((p) => p.id !== state.selection.id);
    }
    state.selection = null;
    refreshAfterGeometryEdit();
  }

  function refreshAfterGeometryEdit() {
    renderRegionsList();
    renderProbeList();
    renderInspector();
    renderCanvas();
    scheduleDiscretize();
  }

  // ---------------------------------------------------------------------------
  // Regions List & Inspector Rendering
  // ---------------------------------------------------------------------------
  function getRegionCount(id) {
    if (!state.discretization || !Array.isArray(state.discretization.regionSummaries)) return null;
    const hit = state.discretization.regionSummaries.find((r) => r.id === id);
    return hit ? hit.count : null;
  }

  function renderRegionsList() {
    const list = $("regionList");
    list.innerHTML = "";
    if (!state.spec.shapes.length) {
      list.innerHTML = `<div class="inspector-empty">No regions yet. Draw with Rect (R), Polygon (P), Wall (W), or Circle (C).</div>`;
      return;
    }

    state.spec.shapes.forEach((s, idx) => {
      const isSel = state.selection && state.selection.kind === "shape" && state.selection.id === s.id;
      const cnt = getRegionCount(s.id);
      const item = document.createElement("div");
      item.className = `region-item${isSel ? " selected" : ""}`;
      item.innerHTML = `
        <span class="swatch sw-${s.type}"></span>
        <div class="region-info">
          <div class="region-title">${escapeHtml(s.name)}</div>
          <div class="region-sub">
            <span>${s.type} · ${s.kind}</span>
            <span class="count-badge">${cnt === null ? "--" : formatNumber(cnt)}</span>
          </div>
        </div>
        <div class="region-actions">
          <button class="act-btn" data-act="up" title="Move higher priority" ${idx === 0 ? "disabled" : ""}>▲</button>
          <button class="act-btn" data-act="down" title="Move lower priority" ${idx === state.spec.shapes.length - 1 ? "disabled" : ""}>▼</button>
          <button class="act-btn" data-act="dup" title="Duplicate region">⧉</button>
          <button class="act-btn del" data-act="del" title="Delete region">✕</button>
        </div>
      `;
      item.addEventListener("click", (ev) => {
        const btn = ev.target.closest("button");
        if (btn) {
          ev.stopPropagation();
          const act = btn.dataset.act;
          if (act === "up" && idx > 0) {
            pushUndo();
            [state.spec.shapes[idx - 1], state.spec.shapes[idx]] = [state.spec.shapes[idx], state.spec.shapes[idx - 1]];
            refreshAfterGeometryEdit();
          } else if (act === "down" && idx < state.spec.shapes.length - 1) {
            pushUndo();
            [state.spec.shapes[idx + 1], state.spec.shapes[idx]] = [state.spec.shapes[idx], state.spec.shapes[idx + 1]];
            refreshAfterGeometryEdit();
          } else if (act === "dup") {
            pushUndo();
            const copy = deepClone(s);
            copy.id = makeId(copy.kind);
            copy.name = `${copy.name}_copy`;
            translateShape(copy, 4 * (Number(state.spec.dx) || 0.02), 4 * (Number(state.spec.dx) || 0.02));
            state.spec.shapes.splice(idx + 1, 0, copy);
            state.selection = { kind: "shape", id: copy.id };
            refreshAfterGeometryEdit();
          } else if (act === "del") {
            pushUndo();
            state.spec.shapes.splice(idx, 1);
            if (state.selection && state.selection.id === s.id) state.selection = null;
            refreshAfterGeometryEdit();
          }
          return;
        }
        state.selection = { kind: "shape", id: s.id };
        renderRegionsList();
        renderProbeList();
        renderInspector();
        renderCanvas();
      });
      list.appendChild(item);
    });
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderInspector() {
    const body = $("inspectorBody");
    const delBtn = $("btnDeleteSelected");
    if (!state.selection) {
      $("inspectorTitle").textContent = "Inspector";
      delBtn.classList.add("hidden");
      body.innerHTML = `<div class="inspector-empty">Select a region or probe on the grid to inspect and edit exact coordinates.</div>`;
      return;
    }

    delBtn.classList.remove("hidden");

    if (state.selection.kind === "probe") {
      const pr = state.spec.probes.find((p) => p.id === state.selection.id);
      if (!pr) { state.selection = null; renderInspector(); return; }
      $("inspectorTitle").textContent = `Probe: ${pr.name}`;
      const is3D = Number(state.spec.dimensions) === 3;
      body.innerHTML = `
        <div class="field-grid">
          <label class="ctrl-row"><span>Name</span><input id="prName" type="text" value="${escapeHtml(pr.name)}" /></label>
          <label class="ctrl-row"><span>Probe Type</span>
            <select id="prType">
              <option value="pressure" ${pr.probeType === "pressure" ? "selected" : ""}>Pressure</option>
              <option value="velocity" ${pr.probeType === "velocity" ? "selected" : ""}>Velocity</option>
              <option value="water_column" ${pr.probeType === "water_column" ? "selected" : ""}>Water Column</option>
            </select>
          </label>
          <div class="${is3D ? "grid-3" : "grid-2"}">
            <label class="mini-field"><span>X (m)</span><input id="prX" type="number" step="0.01" value="${pr.x}" /></label>
            <label class="mini-field"><span>Y (m)</span><input id="prY" type="number" step="0.01" value="${pr.y}" /></label>
            ${is3D ? `<label class="mini-field"><span>Z (m)</span><input id="prZ" type="number" step="0.01" value="${pr.z ?? 0}" /></label>` : ""}
          </div>
          ${pr.probeType === "water_column" ? `
            <label class="ctrl-row"><span>Radius (m, optional)</span><input id="prRad" type="number" step="0.01" min="0" placeholder="default H" value="${pr.radius ?? ""}" /></label>
          ` : ""}
        </div>
      `;
      const bindP = (id, fn) => {
        const el = $(id);
        if (el) el.addEventListener("change", () => { pushUndo(); fn(el); renderProbeList(); renderInspector(); renderCanvas(); });
      };
      bindP("prName", (e) => { pr.name = e.value.trim() || "Probe"; });
      bindP("prType", (e) => { pr.probeType = e.value; });
      bindP("prX", (e) => { pr.x = Number(e.value) || 0; });
      bindP("prY", (e) => { pr.y = Number(e.value) || 0; });
      bindP("prZ", (e) => { pr.z = Number(e.value) || 0; });
      bindP("prRad", (e) => { pr.radius = e.value === "" ? null : Math.max(0, Number(e.value)); });
      return;
    }

    // Selected Shape Inspector
    const s = state.spec.shapes.find((sh) => sh.id === state.selection.id);
    if (!s) { state.selection = null; renderInspector(); return; }
    $("inspectorTitle").textContent = `Region: ${s.name}`;
    const is3D = Number(state.spec.dimensions) === 3;

    let geomHtml = "";
    if (s.kind === "rectangle") {
      geomHtml = `
        <div class="sub-card">
          <div class="sub-card-title">Rectangle Geometry</div>
          <div class="grid-2">
            <label class="mini-field"><span>X (m)</span><input id="shX" type="number" step="0.01" value="${s.x}" /></label>
            <label class="mini-field"><span>Y (m)</span><input id="shY" type="number" step="0.01" value="${s.y}" /></label>
            <label class="mini-field"><span>Width (m)</span><input id="shW" type="number" step="0.01" min="0.001" value="${s.width}" /></label>
            <label class="mini-field"><span>Height (m)</span><input id="shH" type="number" step="0.01" min="0.001" value="${s.height}" /></label>
          </div>
          <label class="ctrl-row"><span>Angle (deg)</span><input id="shAng" type="number" step="1" value="${((Number(s.angle) || 0) * 180 / Math.PI).toFixed(1)}" /></label>
        </div>
      `;
    } else if (s.kind === "circle") {
      geomHtml = `
        <div class="sub-card">
          <div class="sub-card-title">Circle Geometry</div>
          <div class="grid-2">
            <label class="mini-field"><span>Center X</span><input id="shCx" type="number" step="0.01" value="${s.cx}" /></label>
            <label class="mini-field"><span>Center Y</span><input id="shCy" type="number" step="0.01" value="${s.cy}" /></label>
            <label class="mini-field"><span>Radius (m)</span><input id="shRad" type="number" step="0.01" min="0.001" value="${s.radius}" /></label>
            <label class="mini-field"><span>Segments</span><input id="shSegs" type="number" step="4" min="8" max="512" value="${s.segments || s.n || 64}" /></label>
          </div>
        </div>
      `;
    } else if (s.kind === "regular_polygon") {
      geomHtml = `
        <div class="sub-card">
          <div class="sub-card-title">Regular Polygon</div>
          <div class="grid-2">
            <label class="mini-field"><span>Center X</span><input id="shCx" type="number" step="0.01" value="${s.cx}" /></label>
            <label class="mini-field"><span>Center Y</span><input id="shCy" type="number" step="0.01" value="${s.cy}" /></label>
            <label class="mini-field"><span>Radius (m)</span><input id="shRad" type="number" step="0.01" min="0.001" value="${s.radius}" /></label>
            <label class="mini-field"><span>Sides</span><input id="shSides" type="number" step="1" min="3" max="64" value="${s.sides || 6}" /></label>
          </div>
        </div>
      `;
    } else if (s.kind === "polyline") {
      const pts = s.points || [];
      const rows = pts.map((pt, i) => `
        <div class="vertex-row">
          <span class="vertex-idx">${i + 1}</span>
          <input data-vidx="${i}" data-axis="0" type="number" step="0.01" value="${pt[0]}" />
          <input data-vidx="${i}" data-axis="1" type="number" step="0.01" value="${pt[1]}" />
          <button class="act-btn del" data-vdel="${i}" ${pts.length <= 2 ? "disabled" : ""}>✕</button>
        </div>
      `).join("");
      geomHtml = `
        <div class="sub-card">
          <div class="sub-card-title">Polyline Wall</div>
          <div class="grid-2">
            <label class="mini-field"><span>Thickness (m)</span><input id="shThick" type="number" step="0.005" min="0.001" value="${s.thickness}" /></label>
            <label class="mini-field"><span>Side</span>
              <select id="shSide">
                <option value="right" ${s.side === "right" ? "selected" : ""}>right</option>
                <option value="left" ${s.side === "left" ? "selected" : ""}>left</option>
                <option value="both" ${(s.side === "both" || s.side === "center") ? "selected" : ""}>both (center)</option>
                ${s.closed ? `<option value="outward" ${s.side === "outward" ? "selected" : ""}>outward</option><option value="inward" ${s.side === "inward" ? "selected" : ""}>inward</option>` : ""}
              </select>
            </label>
          </div>
          <label class="check-row"><input id="shClosed" type="checkbox" ${s.closed ? "checked" : ""} /><span>Closed ring (outline wall)</span></label>
          <div class="section-header" style="margin:2px 0 0;">
            <h3>Path Vertices (${pts.length})</h3>
            <button id="btnAddVert" class="btn-mini">+ Vertex</button>
          </div>
          <div class="vertex-table" id="vertexTable">${rows}</div>
        </div>
      `;
    } else if (s.kind === "polygon") {
      const pts = s.vertices || [];
      const rows = pts.map((pt, i) => `
        <div class="vertex-row">
          <span class="vertex-idx">${i + 1}</span>
          <input data-vidx="${i}" data-axis="0" type="number" step="0.01" value="${pt[0]}" />
          <input data-vidx="${i}" data-axis="1" type="number" step="0.01" value="${pt[1]}" />
          <button class="act-btn del" data-vdel="${i}" ${pts.length <= 3 ? "disabled" : ""}>✕</button>
        </div>
      `).join("");
      geomHtml = `
        <div class="sub-card">
          <div class="section-header" style="margin:0;">
            <h3>Polygon Vertices (${pts.length})</h3>
            <button id="btnAddVert" class="btn-mini">+ Vertex</button>
          </div>
          <div class="vertex-table" id="vertexTable">${rows}</div>
        </div>
      `;
    }

    const zHtml = is3D ? `
      <div class="sub-card">
        <div class="sub-card-title">3D Prism Extrusion (Z Vertical)</div>
        <div class="grid-2">
          <label class="mini-field"><span>zMin (m)</span><input id="shZMin" type="number" step="0.02" value="${s.zMin ?? 0}" /></label>
          <label class="mini-field"><span>zMax (m)</span><input id="shZMax" type="number" step="0.02" value="${s.zMax ?? 0.4}" /></label>
        </div>
      </div>
    ` : "";

    const hydroHtml = s.type === "Fluid" ? `
      <div class="sub-card">
        <div class="sub-card-title">Fluid Initial Pressure</div>
        <label class="check-row"><input id="shHydro" type="checkbox" ${s.hydrostatic ? "checked" : ""} /><span>Hydrostatic density profile</span></label>
        <label class="ctrl-row"><span>Water level (m)</span><input id="shWL" type="number" step="0.01" placeholder="auto max" value="${s.waterLevel ?? ""}" /></label>
      </div>
    ` : "";

    const mot = s.motion || { velocity: 0.5, startTime: 0, duration: 2, dirX: 1, dirY: 0, dirZ: 0, moveParticles: true };
    const motionHtml = s.type === "Moving" ? `
      <div class="sub-card">
        <div class="sub-card-title">Prescribed MotionDetails</div>
        <div class="grid-3">
          <label class="mini-field"><span>Vel (m/s)</span><input id="shMVel" type="number" step="0.05" value="${mot.velocity}" /></label>
          <label class="mini-field"><span>Start (s)</span><input id="shMStart" type="number" step="0.1" value="${mot.startTime}" /></label>
          <label class="mini-field"><span>Dur (s)</span><input id="shMDur" type="number" step="0.1" value="${mot.duration}" /></label>
        </div>
        <div class="${is3D ? "grid-3" : "grid-2"}">
          <label class="mini-field"><span>Dir X</span><input id="shMDx" type="number" step="0.1" value="${mot.dirX}" /></label>
          <label class="mini-field"><span>Dir Y</span><input id="shMDy" type="number" step="0.1" value="${mot.dirY}" /></label>
          ${is3D ? `<label class="mini-field"><span>Dir Z</span><input id="shMDz" type="number" step="0.1" value="${mot.dirZ ?? 0}" /></label>` : ""}
        </div>
        <label class="check-row"><input id="shMMove" type="checkbox" ${mot.moveParticles !== false ? "checked" : ""} /><span>MoveParticles (uncheck for velocity-only lid)</span></label>
      </div>
    ` : "";

    const flt = s.floating || { relativeWeight: 0.7, pauseTime: 0 };
    const floatHtml = s.type === "Floating" ? `
      <div class="sub-card">
        <div class="sub-card-title">FloatingDetails (Rigid Body)</div>
        <div class="grid-2">
          <label class="mini-field"><span>RelativeWeight (ρ/ρ₀)</span><input id="shFRw" type="number" step="0.05" min="0.05" value="${flt.relativeWeight}" /></label>
          <label class="mini-field"><span>PauseTime (s)</span><input id="shFPause" type="number" step="0.1" min="0" value="${flt.pauseTime}" /></label>
        </div>
      </div>
    ` : "";

    body.innerHTML = `
      <div class="field-grid">
        <label class="ctrl-row"><span>Name</span><input id="shName" type="text" value="${escapeHtml(s.name)}" /></label>
        <div class="grid-2">
          <label class="mini-field"><span>Type</span>
            <select id="shType">
              <option value="Fixed" ${s.type === "Fixed" ? "selected" : ""}>Fixed</option>
              <option value="Fluid" ${s.type === "Fluid" ? "selected" : ""}>Fluid</option>
              <option value="Moving" ${s.type === "Moving" ? "selected" : ""}>Moving</option>
              <option value="Floating" ${s.type === "Floating" ? "selected" : ""}>Floating</option>
            </select>
          </label>
          <label class="mini-field"><span>GroupMarker</span><input id="shGM" type="number" min="1" step="1" value="${s.groupMarker}" /></label>
        </div>
        <div class="grid-2">
          <label class="mini-field"><span>Sampling</span>
            <select id="shSamp" ${is3D ? "disabled" : ""}>
              <option value="lattice" ${s.sampling !== "conforming" ? "selected" : ""}>lattice</option>
              <option value="conforming" ${s.sampling === "conforming" ? "selected" : ""}>conforming (2D)</option>
            </select>
          </label>
          <label class="mini-field"><span>Offset (m)</span><input id="shOff" type="number" step="0.005" value="${s.offset ?? 0}" /></label>
        </div>
        <label class="check-row"><input id="shIncSurf" type="checkbox" ${s.includeSurface ? "checked" : ""} /><span>includeSurface (own outline nodes)</span></label>
        ${geomHtml}
        ${zHtml}
        ${hydroHtml}
        ${motionHtml}
        ${floatHtml}
      </div>
    `;

    const bind = (id, fn, rebuildInspector = false) => {
      const el = $(id);
      if (!el) return;
      el.addEventListener("change", () => {
        pushUndo();
        fn(el);
        renderRegionsList();
        if (rebuildInspector) renderInspector();
        renderCanvas();
        scheduleDiscretize();
      });
    };

    bind("shName", (e) => { s.name = e.value.trim() || "Region"; });
    bind("shType", (e) => {
      s.type = e.value;
      s.includeSurface = s.type !== "Fluid";
      if (s.type === "Fluid") s.hydrostatic = (Number(state.spec.constants.g) || 0) > 0;
      if (s.type === "Moving" && !s.motion) {
        s.motion = { velocity: 0.5, startTime: 0.0, duration: Number(state.spec.simulationTime) || 2.0, dirX: 1.0, dirY: 0.0, dirZ: 0.0, moveParticles: true };
      }
      if (s.type === "Floating" && !s.floating) {
        s.floating = { relativeWeight: 0.7, pauseTime: 0.0 };
      }
    }, true);
    bind("shGM", (e) => { s.groupMarker = Math.max(1, Math.round(Number(e.value) || 1)); });
    bind("shSamp", (e) => { s.sampling = e.value; });
    bind("shOff", (e) => { s.offset = Number(e.value) || 0; });
    bind("shIncSurf", (e) => { s.includeSurface = e.checked; });

    bind("shX", (e) => { s.x = Number(e.value) || 0; });
    bind("shY", (e) => { s.y = Number(e.value) || 0; });
    bind("shW", (e) => { s.width = Math.max(1e-4, Number(e.value) || 0.1); });
    bind("shH", (e) => { s.height = Math.max(1e-4, Number(e.value) || 0.1); });
    bind("shAng", (e) => { s.angle = ((Number(e.value) || 0) * Math.PI) / 180; });

    bind("shCx", (e) => { s.cx = Number(e.value) || 0; });
    bind("shCy", (e) => { s.cy = Number(e.value) || 0; });
    bind("shRad", (e) => { s.radius = Math.max(1e-4, Number(e.value) || 0.1); });
    bind("shSegs", (e) => { s.n = Math.max(8, Math.round(Number(e.value) || 48)); s.segments = s.n; });
    bind("shSides", (e) => { s.sides = Math.max(3, Math.round(Number(e.value) || 6)); });

    bind("shThick", (e) => { s.thickness = Math.max(1e-4, Number(e.value) || 0.04); });
    bind("shSide", (e) => { s.side = e.value; });
    bind("shClosed", (e) => {
      s.closed = e.checked;
      if (s.closed && s.side !== "outward" && s.side !== "inward" && s.side !== "left" && s.side !== "right") {
        s.side = "outward";
      }
    }, true);

    bind("shZMin", (e) => { s.zMin = Number(e.value) || 0; });
    bind("shZMax", (e) => { s.zMax = Number(e.value) || 0.4; });
    bind("shHydro", (e) => { s.hydrostatic = e.checked; });
    bind("shWL", (e) => { s.waterLevel = e.value === "" ? null : Number(e.value); });

    const ensureMot = () => { if (!s.motion) s.motion = { velocity: 0.5, startTime: 0, duration: 2, dirX: 1, dirY: 0, dirZ: 0, moveParticles: true }; return s.motion; };
    bind("shMVel", (e) => { ensureMot().velocity = Number(e.value) || 0; });
    bind("shMStart", (e) => { ensureMot().startTime = Math.max(0, Number(e.value) || 0); });
    bind("shMDur", (e) => { ensureMot().duration = Math.max(0, Number(e.value) || 0); });
    bind("shMDx", (e) => { ensureMot().dirX = Number(e.value) || 0; });
    bind("shMDy", (e) => { ensureMot().dirY = Number(e.value) || 0; });
    bind("shMDz", (e) => { ensureMot().dirZ = Number(e.value) || 0; });
    bind("shMMove", (e) => { ensureMot().moveParticles = e.checked; });

    const ensureFlt = () => { if (!s.floating) s.floating = { relativeWeight: 0.7, pauseTime: 0 }; return s.floating; };
    bind("shFRw", (e) => { ensureFlt().relativeWeight = Math.max(0.01, Number(e.value) || 0.7); });
    bind("shFPause", (e) => { ensureFlt().pauseTime = Math.max(0, Number(e.value) || 0); });

    // Vertex table handlers
    const vt = $("vertexTable");
    if (vt) {
      const arr = s.kind === "polygon" ? s.vertices : s.points;
      vt.querySelectorAll("input[data-vidx]").forEach((inp) => {
        inp.addEventListener("change", () => {
          pushUndo();
          const vi = Number(inp.dataset.vidx);
          const ax = Number(inp.dataset.axis);
          arr[vi][ax] = Number(inp.value) || 0;
          renderCanvas();
          scheduleDiscretize();
        });
      });
      vt.querySelectorAll("button[data-vdel]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const vi = Number(btn.dataset.vdel);
          const minPts = s.kind === "polygon" ? 3 : 2;
          if (arr.length <= minPts) return;
          pushUndo();
          arr.splice(vi, 1);
          renderInspector();
          renderCanvas();
          scheduleDiscretize();
        });
      });
    }
    const addV = $("btnAddVert");
    if (addV) {
      addV.addEventListener("click", () => {
        pushUndo();
        const arr = s.kind === "polygon" ? s.vertices : s.points;
        const last = arr[arr.length - 1] || [0, 0];
        const first = arr[0] || [0.5, 0];
        const nx = s.kind === "polygon" ? roundCoord(0.5 * (last[0] + first[0])) : roundCoord(last[0] + 0.2);
        const ny = s.kind === "polygon" ? roundCoord(0.5 * (last[1] + first[1])) : roundCoord(last[1]);
        arr.push([nx, ny]);
        renderInspector();
        renderCanvas();
        scheduleDiscretize();
      });
    }
  }

  function renderProbeList() {
    const container = $("probeList");
    container.innerHTML = "";
    if (!state.spec.probes.length) {
      container.innerHTML = `<div class="inspector-empty">No probes placed. Select Probe tool (M) and click on the grid, or click + Add Probe.</div>`;
      return;
    }
    const is3D = Number(state.spec.dimensions) === 3;
    state.spec.probes.forEach((pr, idx) => {
      const isSel = state.selection && state.selection.kind === "probe" && state.selection.id === pr.id;
      const card = document.createElement("div");
      card.className = `probe-card${isSel ? " selected" : ""}`;
      card.innerHTML = `
        <div class="probe-card-top">
          <div style="display:flex;align-items:center;gap:6px;">
            <span class="probe-badge">${pr.probeType.replace("_", " ")}</span>
            <strong class="mono">${escapeHtml(pr.name)}</strong>
          </div>
          <button class="act-btn del" data-pdel="${idx}" title="Delete probe">✕</button>
        </div>
        <div class="mono muted" style="font-size:10.5px;">
          (${Number(pr.x).toFixed(3)}, ${Number(pr.y).toFixed(3)}${is3D ? `, ${Number(pr.z ?? 0).toFixed(3)}` : ""}) m${pr.radius ? ` · r=${pr.radius} m` : ""}
        </div>
      `;
      card.addEventListener("click", (ev) => {
        if (ev.target.closest("button[data-pdel]")) {
          ev.stopPropagation();
          pushUndo();
          state.spec.probes.splice(idx, 1);
          if (state.selection && state.selection.id === pr.id) state.selection = null;
          renderProbeList();
          renderInspector();
          renderCanvas();
          return;
        }
        state.selection = { kind: "probe", id: pr.id };
        renderRegionsList();
        renderProbeList();
        renderInspector();
        renderCanvas();
      });
      container.appendChild(card);
    });
  }

  // ---------------------------------------------------------------------------
  // Right Sidebar Sync (Spec <-> Controls)
  // ---------------------------------------------------------------------------
  function syncAllUIFromSpec() {
    const sp = state.spec;
    $("inpSimName").value = sp.simulationName || "CustomCase";
    $("selDimensions").value = String(sp.dimensions || 2);
    $("selFloatType").value = sp.floatType || "Float32";
    $("inpDx").value = sp.dx;
    $("inpSimTime").value = sp.simulationTime;
    $("inpOutTimes").value = sp.outputTimes;
    $("inpSaveLoc").value = sp.saveLocation || "";

    $("dimModePill").textContent = Number(sp.dimensions) === 3
      ? "3D · X-Y plan view (Z vertical extrusion)"
      : "2D · X horizontal, Y vertical";

    // Physics
    const c = sp.constants || {};
    $("inpRho0").value = c.rho0 ?? 1000;
    $("inpG").value = c.g ?? 9.81;
    $("inpC0").value = c.c0 ?? 35;
    $("inpGamma").value = c.gamma ?? 7;
    $("inpCFL").value = c.CFL ?? 0.2;
    $("inpDeltaPhi").value = c.deltaPhi ?? 0.1;
    $("inpBgPressure").value = c.backgroundPressure ?? 0;

    const k = sp.kernel || {};
    $("selKernel").value = k.type || "WendlandC2";
    $("selHMode").value = k.hMode || "factor";
    $("inpHFactor").value = k.hFactor ?? 1.3;
    $("inpHExplicit").value = k.h ?? (1.3 * Math.sqrt(sp.dimensions || 2) * (sp.dx || 0.02)).toFixed(4);
    updateKernelFieldsVisibility();

    $("selBoundaryMode").value = sp.boundaryMode || "NoMDBC";

    const v = sp.viscosity || {};
    $("selViscosity").value = v.type || "ArtificialViscosity";
    $("inpViscAlpha").value = v.alpha ?? 0.02;
    $("inpViscBF").value = v.boundaryFactor ?? 1.0;
    $("inpViscNu0").value = v.nu0 ?? 1e-6;
    $("inpViscSmag").value = v.smagorinsky ?? 0.12;
    updateViscosityFieldsVisibility();

    $("selDensityDiff").value = (sp.densityDiffusion && sp.densityDiffusion.type) || "LinearDensityDiffusion";
    $("selShifting").value = sp.shiftingMode || "NoShifting";
    $("selTimeStepping").value = sp.timeStepping || "SymplecticTimeStepping";

    // GPU
    const g = sp.gpu || {};
    $("inpCellSub").value = g.cellSubdivision ?? 1;
    $("inpXCellSub").value = g.xCellSubdivision ?? 4;
    $("chkUseGraph").checked = g.useGraph !== false;
    $("chkDoublePos").checked = Boolean(g.doublePosition);
    $("chkOriginShift").checked = g.originShift !== false;
    $("chkTIC").checked = Boolean(g.tensileInstabilityControl);
    $("chkSingleVtk").checked = g.exportSingleVTKHDF !== false;
    $("chkExportGrid").checked = Boolean(g.exportGridCells);

    const activeVars = new Set(g.outputVariables || ["Velocity", "Pressure", "Density", "Type", "GroupMarker"]);
    $("outVarGrid").querySelectorAll("input[type='checkbox']").forEach((cb) => {
      cb.checked = activeVars.has(cb.value);
    });

    updateSnapStatus();
    renderRegionsList();
    renderProbeList();
    renderInspector();
  }

  function updateKernelFieldsVisibility() {
    const mode = $("selHMode").value;
    $("rowHFactor").classList.toggle("hidden", mode !== "factor");
    $("rowHExplicit").classList.toggle("hidden", mode !== "explicit");
  }

  function updateViscosityFieldsVisibility() {
    const vtype = $("selViscosity").value;
    $("viscArtificialFields").classList.toggle("hidden", vtype !== "ArtificialViscosity");
    $("viscLaminarFields").classList.toggle("hidden", vtype !== "Laminar" && vtype !== "LaminarSPS");
    $("viscSpsExtra").classList.toggle("hidden", vtype !== "LaminarSPS");
  }

  function bindRightSidebarEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${btn.dataset.tab}`));
      });
    });

    const wire = (id, fn, needsDiscretize = true) => {
      const el = $(id);
      if (!el) return;
      el.addEventListener("change", () => {
        pushUndo();
        fn(el);
        syncAllUIFromSpec();
        renderCanvas();
        if (needsDiscretize) scheduleDiscretize();
      });
    };

    wire("inpSimName", (e) => { state.spec.simulationName = e.value.trim() || "CustomSPHCase"; }, false);
    wire("selDimensions", (e) => { state.spec.dimensions = Number(e.value); }, true);
    wire("selFloatType", (e) => { state.spec.floatType = e.value; }, true);
    wire("inpDx", (e) => {
      const v = Number(e.value);
      state.spec.dx = (Number.isFinite(v) && v > 0) ? v : 0.02;
    }, true);
    wire("inpSimTime", (e) => { state.spec.simulationTime = Math.max(0.001, Number(e.value) || 1.0); }, false);
    wire("inpOutTimes", (e) => { state.spec.outputTimes = Math.max(0.0001, Number(e.value) || 0.01); }, false);
    wire("inpSaveLoc", (e) => { state.spec.saveLocation = e.value.trim(); }, false);

    wire("inpRho0", (e) => { state.spec.constants.rho0 = Math.max(1, Number(e.value) || 1000); }, true);
    wire("inpG", (e) => { state.spec.constants.g = Number(e.value) || 0; }, true);
    wire("inpC0", (e) => { state.spec.constants.c0 = Math.max(0.1, Number(e.value) || 35); }, true);
    wire("inpGamma", (e) => { state.spec.constants.gamma = Math.max(1, Number(e.value) || 7); }, true);
    wire("inpCFL", (e) => { state.spec.constants.CFL = Math.max(0.01, Number(e.value) || 0.2); }, false);
    wire("inpDeltaPhi", (e) => { state.spec.constants.deltaPhi = Math.max(0, Number(e.value) || 0); }, false);
    wire("inpBgPressure", (e) => { state.spec.constants.backgroundPressure = Number(e.value) || 0; }, true);

    $("btnAutoC0").addEventListener("click", () => {
      const rec = state.discretization && state.discretization.recommendedC0 ? state.discretization.recommendedC0 : 35.0;
      pushUndo();
      state.spec.constants.c0 = rec;
      $("inpC0").value = rec;
      showToast(`Set c₀ = <strong>${rec} m/s</strong> from current fluid depth.`, "success", 2600);
      scheduleDiscretize();
    });

    wire("selKernel", (e) => { state.spec.kernel.type = e.value; }, true);
    wire("selHMode", (e) => { state.spec.kernel.hMode = e.value; updateKernelFieldsVisibility(); }, true);
    wire("inpHFactor", (e) => { state.spec.kernel.hFactor = Math.max(0.5, Number(e.value) || 1.3); }, true);
    wire("inpHExplicit", (e) => { state.spec.kernel.h = Math.max(0.001, Number(e.value) || 0.036); }, true);
    wire("selBoundaryMode", (e) => { state.spec.boundaryMode = e.value; }, true);

    wire("selViscosity", (e) => { state.spec.viscosity.type = e.value; updateViscosityFieldsVisibility(); }, false);
    wire("inpViscAlpha", (e) => { state.spec.viscosity.alpha = Math.max(0, Number(e.value) || 0); }, false);
    wire("inpViscBF", (e) => { state.spec.viscosity.boundaryFactor = Math.max(0, Number(e.value) || 0); }, false);
    wire("inpViscNu0", (e) => { state.spec.viscosity.nu0 = Math.max(0, Number(e.value) || 0); }, false);
    wire("inpViscSmag", (e) => { state.spec.viscosity.smagorinsky = Math.max(0, Number(e.value) || 0); }, false);

    wire("selDensityDiff", (e) => { state.spec.densityDiffusion = { type: e.value }; }, false);
    wire("selShifting", (e) => { state.spec.shiftingMode = e.value; }, true);
    wire("selTimeStepping", (e) => { state.spec.timeStepping = e.value; }, true);

    wire("inpCellSub", (e) => { state.spec.gpu.cellSubdivision = Math.max(1, Math.round(Number(e.value) || 1)); }, true);
    wire("inpXCellSub", (e) => { state.spec.gpu.xCellSubdivision = Math.max(1, Math.round(Number(e.value) || 4)); }, false);
    wire("chkUseGraph", (e) => { state.spec.gpu.useGraph = e.checked; }, false);
    wire("chkDoublePos", (e) => { state.spec.gpu.doublePosition = e.checked; }, true);
    wire("chkOriginShift", (e) => { state.spec.gpu.originShift = e.checked; }, false);
    wire("chkTIC", (e) => { state.spec.gpu.tensileInstabilityControl = e.checked; }, false);
    wire("chkSingleVtk", (e) => { state.spec.gpu.exportSingleVTKHDF = e.checked; }, false);
    wire("chkExportGrid", (e) => { state.spec.gpu.exportGridCells = e.checked; }, false);

    $("outVarGrid").querySelectorAll("input[type='checkbox']").forEach((cb) => {
      cb.addEventListener("change", () => {
        const selected = [];
        $("outVarGrid").querySelectorAll("input[type='checkbox']:checked").forEach((c) => selected.push(c.value));
        state.spec.gpu.outputVariables = selected;
      });
    });

    $("btnAddProbe").addEventListener("click", () => {
      pushUndo();
      const ptype = $("selProbeDefaultType").value || "pressure";
      const prefix = ptype === "pressure" ? "P" : ptype === "velocity" ? "V" : "H";
      const pr = {
        id: makeId("probe"),
        name: `${prefix}${state.spec.probes.length + 1}`,
        probeType: ptype,
        x: roundCoord(state.cam.cx),
        y: roundCoord(state.cam.cy),
        z: 0.0,
        radius: null,
      };
      state.spec.probes.push(pr);
      state.selection = { kind: "probe", id: pr.id };
      renderProbeList();
      renderInspector();
      renderCanvas();
    });
  }

  // ---------------------------------------------------------------------------
  // Backend API Integration (/api/builder/*)
  // ---------------------------------------------------------------------------
  function scheduleDiscretize(immediate = false) {
    if (state.discretizeTimer) {
      clearTimeout(state.discretizeTimer);
      state.discretizeTimer = null;
    }
    if (!immediate && !state.autoDiscretize) return;
    const delay = immediate ? 0 : 250;
    state.discretizeTimer = setTimeout(() => {
      runDiscretize();
    }, delay);
  }

  async function runDiscretize() {
    if (state.discretizeAbort) {
      state.discretizeAbort.abort();
    }
    const ctrl = new AbortController();
    state.discretizeAbort = ctrl;
    state.discretizing = true;
    $("hudDiscretizeInfo").textContent = "Discretizing in Julia…";
    $("hudDiscretizeInfo").className = "";

    const t0 = performance.now();
    try {
      const resp = await fetch("/api/builder/discretize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.spec),
        signal: ctrl.signal,
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      state.discretizeMs = Math.round(performance.now() - t0);
      state.discretization = data;
      updateDiscretizationUI(data);
      renderRegionsList();
      renderCanvas();
    } catch (err) {
      if (err.name === "AbortError") return;
      $("hudDiscretizeInfo").textContent = `Error: ${err.message}`;
      $("hudDiscretizeInfo").className = "pill pill-error";
      showToast(`<strong>Discretization error:</strong> ${escapeHtml(err.message)}`, "error", 5500);
    } finally {
      if (state.discretizeAbort === ctrl) {
        state.discretizing = false;
      }
    }
  }

  function updateDiscretizationUI(d) {
    const tc = d.typeCounts || {};
    if (d.previewSkipped) {
      $("stTotal").textContent = d.latticeEstimate ? `~${formatNumber(d.latticeEstimate)} est.` : "Preview off";
      $("stFluid").textContent = "--";
      $("stFixed").textContent = "--";
      $("stMoving").textContent = "--";
      $("stFloating").textContent = "--";
      $("stVram").textContent = "VRAM: --";
    } else {
      $("stTotal").textContent = `${formatNumber(d.totalParticles)} pts`;
      $("stFluid").textContent = formatNumber(tc.Fluid || 0);
      $("stFixed").textContent = formatNumber(tc.Fixed || 0);
      $("stMoving").textContent = formatNumber(tc.Moving || 0);
      $("stFloating").textContent = formatNumber(tc.Floating || 0);
      $("stVram").textContent = `VRAM: ~${formatBytes(d.estimatedVramBytes || 0)}`;
    }

    $("sumH").textContent = d.h ? `${Number(d.h).toFixed(4)} m` : "--";
    $("sumSupport").textContent = d.H ? `${Number(d.H).toFixed(4)} m` : "--";
    $("sumRecC0").textContent = d.recommendedC0 ? `${d.recommendedC0} m/s` : "--";
    if (d.previewSkipped) {
      $("sumStride").textContent = `Skipped (> ${formatNumber(d.previewLimit || 2000000)} lattice)`;
    } else {
      $("sumStride").textContent = d.stride > 1 ? `${d.stride}× (${formatNumber(d.previewCount)} shown)` : "1× (exact)";
    }
    if (d.bounds && d.bounds.min && d.bounds.max) {
      const lo = d.bounds.min.map((v) => Number(v).toFixed(2)).join(",");
      const hi = d.bounds.max.map((v) => Number(v).toFixed(2)).join(",");
      $("sumBounds").textContent = `[${lo}]→[${hi}]`;
    }

    if (d.previewSkipped) {
      $("hudDiscretizeInfo").textContent = `Preview skipped (~${formatNumber(d.latticeEstimate || 0)} lattice nodes; dx = ${d.dx} saved for export/run)`;
      $("hudDiscretizeInfo").className = "muted";
    } else {
      const gCount = (d.ghosts && d.ghosts.px) ? d.ghosts.px.length : 0;
      const ghostTag = gCount > 0 ? ` · ${formatNumber(gCount)} ghosts` : "";
      $("hudDiscretizeInfo").textContent = `Julia: ${state.discretizeMs} ms · ${formatNumber(d.totalParticles)} pts${ghostTag}`;
      $("hudDiscretizeInfo").className = "muted";
    }

    const warnBadge = $("stWarnBadge");
    const warns = Array.isArray(d.warnings) ? d.warnings : [];
    if (warns.length > 0) {
      warnBadge.textContent = `${warns.length} warn`;
      warnBadge.classList.remove("hidden");
    } else {
      warnBadge.classList.add("hidden");
    }

    $("pressureLegend").classList.toggle("hidden", state.colorMode !== "pressure" || !d.totalParticles);
  }

  async function loadTemplates() {
    try {
      const resp = await fetch("/api/builder/templates");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.templates = Array.isArray(data.templates) ? data.templates : [];
      const sel = $("selTemplate");
      sel.innerHTML = `<option value="">Load Preset…</option>`;
      for (const tpl of state.templates) {
        const opt = document.createElement("option");
        opt.value = tpl.id;
        opt.textContent = tpl.title;
        sel.appendChild(opt);
      }
      const first = state.templates.find((t) => t.id === "dam_break_2d") || state.templates[0];
      if (first) {
        sel.value = first.id;
        applyTemplate(first, false);
      }
    } catch (err) {
      showToast(`Could not load templates from server (${escapeHtml(err.message)}). Using default 2D Dam Break.`, "warn");
      syncAllUIFromSpec();
      fitToGeometry();
      scheduleDiscretize(true);
    }
  }

  function applyTemplate(tpl, recordUndo = true) {
    if (!tpl || !tpl.spec) return;
    if (recordUndo) pushUndo();
    state.spec = deepClone(tpl.spec);
    state.selection = null;
    state.draft = null;
    syncAllUIFromSpec();
    fitToGeometry();
    scheduleDiscretize(true);
  }

  async function openExportScriptModal() {
    try {
      const resp = await fetch("/api/builder/export_script", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.spec),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      state.lastScriptFilename = data.filename || "CustomSPHCase.jl";
      state.lastScriptText = data.script || "";
      const lineCount = state.lastScriptText.split("\n").length;
      $("modalScriptTitle").textContent = state.lastScriptFilename;
      $("modalScriptMeta").textContent = `${lineCount} lines · Validation-case layout · Ready for julia --project=gpu_version`;
      $("modalRunCmd").textContent = `julia --project=gpu_version ${state.lastScriptFilename}`;
      $("scriptCodePre").textContent = state.lastScriptText;
      $("scriptModal").classList.remove("hidden");
    } catch (err) {
      showToast(`<strong>Script export failed:</strong> ${escapeHtml(err.message)}`, "error");
    }
  }

  async function launchInLiveViewer() {
    const btn = $("btnRunLive");
    btn.disabled = true;
    try {
      const resp = await fetch("/api/builder/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.spec),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      state.liveRunning = true;
      updateRunStatusPill(true, data.simulationName, null);
      showToast(
        `<strong>Launched ${escapeHtml(data.simulationName)}</strong> (${formatNumber(data.particleCount)} pts) on GPU!<br/>` +
        `<a href="/" target="_blank" rel="noopener">Open WebGPU Live Viewer in new tab →</a> &nbsp;|&nbsp; <a href="/">Switch to Live Viewer →</a>`,
        "success",
        10000,
      );
      startStatusPolling();
    } catch (err) {
      showToast(`<strong>Launch failed:</strong> ${escapeHtml(err.message)}`, "error", 7000);
    } finally {
      btn.disabled = false;
    }
  }

  function updateRunStatusPill(running, simName, lastError) {
    const pill = $("runStatePill");
    const dot = $("builderDot");
    if (running) {
      pill.textContent = `Running: ${simName || "GPU"}`;
      pill.className = "pill pill-running";
      dot.className = "brand-dot running";
    } else if (lastError) {
      pill.textContent = "Run Error";
      pill.className = "pill pill-error";
      dot.className = "brand-dot error";
    } else {
      pill.textContent = "Ready";
      pill.className = "pill pill-idle";
      dot.className = "brand-dot";
    }
  }

  function startStatusPolling() {
    if (state.statusPollTimer) return;
    state.statusPollTimer = setInterval(async () => {
      try {
        const resp = await fetch("/api/builder/status");
        if (!resp.ok) return;
        const st = await resp.json();
        updateRunStatusPill(Boolean(st.running), st.simulationName, st.lastError);
        if (!st.running) {
          clearInterval(state.statusPollTimer);
          state.statusPollTimer = null;
          if (state.liveRunning) {
            state.liveRunning = false;
            if (st.lastError) {
              showToast(`<strong>Simulation error:</strong> ${escapeHtml(st.lastError)}`, "error", 9000);
            } else {
              showToast(`<strong>${escapeHtml(st.simulationName)}</strong> finished! <a href="/">View final frame →</a>`, "success", 7000);
            }
          }
        }
      } catch {
        // ignore transient poll errors
      }
    }, 1500);
  }

  // ---------------------------------------------------------------------------
  // Wire All UI Event Listeners
  // ---------------------------------------------------------------------------
  function initUI() {
    // Tool buttons
    document.querySelectorAll(".tool-btn").forEach((btn) => {
      btn.addEventListener("click", () => setTool(btn.dataset.tool));
    });

    // Topbar actions
    $("selTemplate").addEventListener("change", (ev) => {
      const tpl = state.templates.find((t) => t.id === ev.target.value);
      if (tpl) applyTemplate(tpl, true);
    });
    $("btnUndo").addEventListener("click", performUndo);
    $("btnRedo").addEventListener("click", performRedo);
    $("btnFitTop").addEventListener("click", fitToGeometry);
    $("btnFitHud").addEventListener("click", fitToGeometry);
    $("btnZoomIn").addEventListener("click", () => { state.cam.scale = Math.min(8000, state.cam.scale * 1.25); renderCanvas(); });
    $("btnZoomOut").addEventListener("click", () => { state.cam.scale = Math.max(8, state.cam.scale / 1.25); renderCanvas(); });
    $("btnResetOrigin").addEventListener("click", () => { state.cam.cx = 0; state.cam.cy = 0; renderCanvas(); });

    $("btnDiscretize").addEventListener("click", () => scheduleDiscretize(true));
    $("btnExportJl").addEventListener("click", openExportScriptModal);
    $("btnRunLive").addEventListener("click", launchInLiveViewer);
    $("btnDeleteSelected").addEventListener("click", deleteSelected);

    // Grid & Preview options
    $("chkSnap").addEventListener("change", (e) => { state.snapEnabled = e.target.checked; updateSnapStatus(); });
    $("selSnapStep").addEventListener("change", (e) => { state.snapMode = e.target.value; updateSnapStatus(); });
    $("chkAutoDiscretize").addEventListener("change", (e) => { state.autoDiscretize = e.target.checked; });
    $("selColorMode").addEventListener("change", (e) => {
      state.colorMode = e.target.value;
      $("pressureLegend").classList.toggle("hidden", state.colorMode !== "pressure" || !state.discretization || !state.discretization.totalParticles);
      renderCanvas();
    });
    $("chkShowOutlines").addEventListener("change", (e) => { state.showOutlines = e.target.checked; renderCanvas(); });
    $("chkShowParticles").addEventListener("change", (e) => { state.showParticles = e.target.checked; renderCanvas(); });
    $("chkShowGhosts").addEventListener("change", (e) => { state.showGhosts = e.target.checked; renderCanvas(); });
    $("chkShowProbes").addEventListener("change", (e) => { state.showProbes = e.target.checked; renderCanvas(); });
    $("sldDotSize").addEventListener("input", (e) => {
      state.dotSize = Number(e.target.value) || 3;
      $("lblDotSize").textContent = `${state.dotSize.toFixed(1)} px`;
      renderCanvas();
    });

    // Warning badge click shows all warnings in a toast
    $("stWarnBadge").addEventListener("click", () => {
      const warns = (state.discretization && state.discretization.warnings) || [];
      if (!warns.length) return;
      showToast(`<strong>Warnings:</strong><br/>• ${warns.map(escapeHtml).join("<br/>• ")}`, "warn", 8000);
    });

    // Script modal controls
    $("btnCloseModal").addEventListener("click", () => $("scriptModal").classList.add("hidden"));
    $("scriptModal").addEventListener("click", (ev) => {
      if (ev.target === $("scriptModal")) $("scriptModal").classList.add("hidden");
    });
    $("btnCopyScript").addEventListener("click", async () => {
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(state.lastScriptText);
        } else {
          const ta = document.createElement("textarea");
          ta.value = state.lastScriptText;
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        }
        showToast("Copied Julia script to clipboard.", "success", 2400);
      } catch (err) {
        showToast(`Copy failed: ${escapeHtml(err.message)}`, "error");
      }
    });
    $("btnDownloadScript").addEventListener("click", () => {
      const blob = new Blob([state.lastScriptText], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = state.lastScriptFilename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    });

    bindRightSidebarEvents();
    setTool("select");

    const ro = new ResizeObserver(() => resizeCanvas());
    ro.observe(canvasStage);
    resizeCanvas();

    loadTemplates();
    // Check if a run is already active
    fetch("/api/builder/status")
      .then((r) => (r.ok ? r.json() : null))
      .then((st) => {
        if (st && st.running) {
          state.liveRunning = true;
          updateRunStatusPill(true, st.simulationName, st.lastError);
          startStatusPolling();
        }
      })
      .catch(() => {});
  }

  document.addEventListener("DOMContentLoaded", initUI);
})();
