// =============================================================================
// SPHExampleGPU · Publication-Quality Zoomed Inset ("Mini-Viewer") Controller
// =============================================================================
// Provides a draggable, resizable zoomed square ROI on the main viewport paired
// with a high-resolution native WebGPU mini-viewer inset window, complete with
// matplotlib/article-style callout lines, border themes, and PNG snapshot support.
// =============================================================================

const MIN_ZOOM = 1.5;
const MAX_ZOOM = 20.0;
const MIN_INSET_PX = 120;
const EDGE_HIT_PX = 8;
const CORNER_HIT_PX = 11;

export const INSET_THEMES = {
  cyan: {
    label: "Cyan",
    stroke: "#38bdf8",
    glow: "rgba(56, 189, 248, 0.35)",
    callout: "rgba(56, 189, 248, 0.78)",
    badgeBg: "rgba(10, 18, 30, 0.84)",
    badgeText: "#e0f2fe",
  },
  white: {
    label: "White",
    stroke: "#f8fafc",
    glow: "rgba(248, 250, 252, 0.32)",
    callout: "rgba(248, 250, 252, 0.80)",
    badgeBg: "rgba(15, 23, 42, 0.86)",
    badgeText: "#f8fafc",
  },
  amber: {
    label: "Amber",
    stroke: "#fbbf24",
    glow: "rgba(251, 191, 36, 0.35)",
    callout: "rgba(251, 191, 36, 0.82)",
    badgeBg: "rgba(24, 18, 8, 0.86)",
    badgeText: "#fef3c7",
  },
  slate: {
    label: "Dark",
    stroke: "#94a3b8",
    glow: "rgba(15, 23, 42, 0.55)",
    callout: "rgba(148, 163, 184, 0.78)",
    badgeBg: "rgba(15, 23, 42, 0.90)",
    badgeText: "#e2e8f0",
  },
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4 + 0];
    const b1 = b[c * 4 + 1];
    const b2 = b[c * 4 + 2];
    const b3 = b[c * 4 + 3];
    out[c * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

export class ZoomInsetController {
  constructor() {
    this.enabled = false;
    // Normalized viewport coordinates [0..1]
    this.srcCx = 0.44;
    this.srcCy = 0.52;
    this.zoom = 3.5;

    // Destination mini-viewer inset box (top-right by default, square-ish)
    this.dstX = 0.68;
    this.dstY = 0.10;
    this.dstW = 0.26;
    this.dstH = 0.38;

    this.showCallouts = true;
    this.showBadge = true;
    this.themeKey = "cyan";

    // Transient interaction state
    this.hoverHit = null;
    this.dragState = null;
  }

  getTheme() {
    return INSET_THEMES[this.themeKey] || INSET_THEMES.cyan;
  }

  setEnabled(flag) {
    this.enabled = Boolean(flag);
    if (!this.enabled) {
      this.hoverHit = null;
      this.dragState = null;
    }
  }

  toggle() {
    this.setEnabled(!this.enabled);
    return this.enabled;
  }

  setZoom(z) {
    this.zoom = clamp(Number(z) || 3.0, MIN_ZOOM, MAX_ZOOM);
  }

  adjustZoomByWheel(deltaY) {
    const factor = deltaY > 0 ? 1 / 1.12 : 1.12;
    this.zoom = clamp(this.zoom * factor, MIN_ZOOM, MAX_ZOOM);
  }

  resetLayout() {
    this.srcCx = 0.44;
    this.srcCy = 0.52;
    this.zoom = 3.5;
    this.dstX = 0.68;
    this.dstY = 0.10;
    this.dstW = 0.26;
    this.dstH = 0.38;
  }

  /**
   * Compute clamped CSS-pixel rectangles for both the destination mini-viewer
   * and the source ROI zoomed square. Keeps srcW/srcH === dstW/dstH so the
   * zoomed render is strictly isotropic (zero distortion in 2D and 3D).
   */
  getRects(cssW, cssH) {
    const W = Math.max(1, cssW);
    const H = Math.max(1, cssH);

    const maxDstW = Math.max(MIN_INSET_PX, Math.floor(W * 0.72));
    const maxDstH = Math.max(MIN_INSET_PX, Math.floor(H * 0.72));
    const dstW = clamp(Math.round(this.dstW * W), Math.min(MIN_INSET_PX, W - 16), maxDstW);
    const dstH = clamp(Math.round(this.dstH * H), Math.min(MIN_INSET_PX, H - 16), maxDstH);
    const dstX = clamp(Math.round(this.dstX * W), 8, Math.max(8, W - dstW - 8));
    const dstY = clamp(Math.round(this.dstY * H), 8, Math.max(8, H - dstH - 8));

    const zoom = clamp(this.zoom, MIN_ZOOM, MAX_ZOOM);
    const srcW = clamp(dstW / zoom, 16, W - 16);
    const srcH = clamp(dstH / zoom, 16, H - 16);
    const srcCx = clamp(this.srcCx * W, srcW * 0.5 + 4, W - srcW * 0.5 - 4);
    const srcCy = clamp(this.srcCy * H, srcH * 0.5 + 4, H - srcH * 0.5 - 4);
    const srcX = srcCx - srcW * 0.5;
    const srcY = srcCy - srcH * 0.5;

    return {
      src: { x: srcX, y: srcY, w: srcW, h: srcH, cx: srcCx, cy: srcCy },
      dst: { x: dstX, y: dstY, w: dstW, h: dstH, cx: dstX + dstW * 0.5, cy: dstY + dstH * 0.5 },
      zoom: dstW / Math.max(srcW, 1e-6),
    };
  }

  /**
   * Build the WebGPU inset render specification: device-pixel viewport/scissor
   * rect + off-center frustum projection matrices matching the exact source ROI.
   */
  getRenderSpec(cssW, cssH, canvasW, canvasH, viewMat, projMat) {
    if (!this.enabled || cssW <= 0 || cssH <= 0 || canvasW <= 0 || canvasH <= 0) {
      return null;
    }
    const { src, dst } = this.getRects(cssW, cssH);
    const scaleX = canvasW / cssW;
    const scaleY = canvasH / cssH;

    const vx = clamp(Math.round(dst.x * scaleX), 0, Math.max(0, canvasW - 1));
    const vy = clamp(Math.round(dst.y * scaleY), 0, Math.max(0, canvasH - 1));
    const vw = clamp(Math.round(dst.w * scaleX), 1, canvasW - vx);
    const vh = clamp(Math.round(dst.h * scaleY), 1, canvasH - vy);
    if (vw < 4 || vh < 4) return null;

    // Source ROI in NDC: x in [-1, 1] left->right, y in [-1, 1] bottom->top
    const x0 = (2 * src.x) / cssW - 1;
    const x1 = (2 * (src.x + src.w)) / cssW - 1;
    const y0 = 1 - (2 * (src.y + src.h)) / cssH;
    const y1 = 1 - (2 * src.y) / cssH;

    const dxNdc = Math.max(x1 - x0, 1e-5);
    const dyNdc = Math.max(y1 - y0, 1e-5);
    const sx = 2 / dxNdc;
    const sy = 2 / dyNdc;
    const tx = -(x0 + x1) / dxNdc;
    const ty = -(y0 + y1) / dyNdc;

    // Column-major 2D NDC sub-window transform
    const subMat = new Float32Array([
      sx, 0, 0, 0,
      0, sy, 0, 0,
      0, 0, 1, 0,
      tx, ty, 0, 1,
    ]);
    const insetProjMat = mat4Multiply(subMat, projMat);
    const insetViewProj = mat4Multiply(insetProjMat, viewMat);

    return {
      vx,
      vy,
      vw,
      vh,
      viewMat,
      projMat: insetProjMat,
      viewProj: insetViewProj,
    };
  }

  /**
   * Hit-test CSS pointer coordinates against the mini-viewer window and source ROI.
   * Returns null or { target: "dst"|"src", part: "move"|"nw"|"ne"|"sw"|"se"|"n"|"s"|"e"|"w", cursor }.
   */
  hitTest(cx, cy, cssW, cssH) {
    if (!this.enabled || cssW <= 0 || cssH <= 0) return null;
    const { src, dst } = this.getRects(cssW, cssH);

    // Check destination mini-viewer first (it renders on top)
    const dstHit = this._hitRect(cx, cy, dst, "dst");
    if (dstHit) return dstHit;

    // Then check source ROI zoomed square
    const srcHit = this._hitRect(cx, cy, src, "src");
    if (srcHit) return srcHit;

    return null;
  }

  _hitRect(cx, cy, r, target) {
    const pad = CORNER_HIT_PX;
    if (cx < r.x - pad || cx > r.x + r.w + pad || cy < r.y - pad || cy > r.y + r.h + pad) {
      return null;
    }
    const nearL = Math.abs(cx - r.x) <= CORNER_HIT_PX;
    const nearR = Math.abs(cx - (r.x + r.w)) <= CORNER_HIT_PX;
    const nearT = Math.abs(cy - r.y) <= CORNER_HIT_PX;
    const nearB = Math.abs(cy - (r.y + r.h)) <= CORNER_HIT_PX;

    if (nearL && nearT) return { target, part: "nw", cursor: "nwse-resize" };
    if (nearR && nearB) return { target, part: "se", cursor: "nwse-resize" };
    if (nearR && nearT) return { target, part: "ne", cursor: "nesw-resize" };
    if (nearL && nearB) return { target, part: "sw", cursor: "nesw-resize" };

    if (target === "dst") {
      if (Math.abs(cx - r.x) <= EDGE_HIT_PX && cy >= r.y && cy <= r.y + r.h) {
        return { target, part: "w", cursor: "ew-resize" };
      }
      if (Math.abs(cx - (r.x + r.w)) <= EDGE_HIT_PX && cy >= r.y && cy <= r.y + r.h) {
        return { target, part: "e", cursor: "ew-resize" };
      }
      if (Math.abs(cy - r.y) <= EDGE_HIT_PX && cx >= r.x && cx <= r.x + r.w) {
        return { target, part: "n", cursor: "ns-resize" };
      }
      if (Math.abs(cy - (r.y + r.h)) <= EDGE_HIT_PX && cx >= r.x && cx <= r.x + r.w) {
        return { target, part: "s", cursor: "ns-resize" };
      }
    }

    if (cx >= r.x && cx <= r.x + r.w && cy >= r.y && cy <= r.y + r.h) {
      return { target, part: "move", cursor: "move" };
    }
    return null;
  }

  beginDrag(hit, cx, cy, cssW, cssH) {
    const rects = this.getRects(cssW, cssH);
    this.dragState = {
      target: hit.target,
      part: hit.part,
      startX: cx,
      startY: cy,
      startSrc: { ...rects.src },
      startDst: { ...rects.dst },
      startZoom: rects.zoom,
    };
  }

  updateDrag(cx, cy, cssW, cssH) {
    if (!this.dragState || cssW <= 0 || cssH <= 0) return false;
    const ds = this.dragState;
    const dx = cx - ds.startX;
    const dy = cy - ds.startY;

    if (ds.target === "src") {
      if (ds.part === "move") {
        const newCx = clamp(ds.startSrc.cx + dx, ds.startSrc.w * 0.5 + 4, cssW - ds.startSrc.w * 0.5 - 4);
        const newCy = clamp(ds.startSrc.cy + dy, ds.startSrc.h * 0.5 + 4, cssH - ds.startSrc.h * 0.5 - 4);
        this.srcCx = newCx / cssW;
        this.srcCy = newCy / cssH;
        return true;
      }
      // Corner resize on source square adjusts zoom around center
      const halfW = Math.max(8, Math.abs(cx - ds.startSrc.cx));
      const halfH = Math.max(8, Math.abs(cy - ds.startSrc.cy));
      const scaleW = ds.startDst.w / (2 * halfW);
      const scaleH = ds.startDst.h / (2 * halfH);
      const newZoom = clamp(0.5 * (scaleW + scaleH), MIN_ZOOM, MAX_ZOOM);
      this.zoom = newZoom;
      return true;
    }

    if (ds.target === "dst") {
      if (ds.part === "move") {
        const nx = clamp(ds.startDst.x + dx, 8, Math.max(8, cssW - ds.startDst.w - 8));
        const ny = clamp(ds.startDst.y + dy, 8, Math.max(8, cssH - ds.startDst.h - 8));
        this.dstX = nx / cssW;
        this.dstY = ny / cssH;
        return true;
      }

      let x0 = ds.startDst.x;
      let y0 = ds.startDst.y;
      let x1 = ds.startDst.x + ds.startDst.w;
      let y1 = ds.startDst.y + ds.startDst.h;
      const maxW = Math.floor(cssW * 0.72);
      const maxH = Math.floor(cssH * 0.72);

      if (ds.part.includes("w")) x0 = clamp(x0 + dx, 8, x1 - MIN_INSET_PX);
      if (ds.part.includes("e")) x1 = clamp(x1 + dx, x0 + MIN_INSET_PX, cssW - 8);
      if (ds.part.includes("n")) y0 = clamp(y0 + dy, 8, y1 - MIN_INSET_PX);
      if (ds.part.includes("s")) y1 = clamp(y1 + dy, y0 + MIN_INSET_PX, cssH - 8);

      const nw = clamp(x1 - x0, MIN_INSET_PX, maxW);
      const nh = clamp(y1 - y0, MIN_INSET_PX, maxH);
      if (ds.part.includes("w")) x0 = x1 - nw;
      if (ds.part.includes("n")) y0 = y1 - nh;

      this.dstX = x0 / cssW;
      this.dstY = y0 / cssH;
      this.dstW = nw / cssW;
      this.dstH = nh / cssH;
      return true;
    }

    return false;
  }

  endDrag() {
    this.dragState = null;
  }

  /**
   * Pick the two cleanest non-crossing callout lines between source ROI and
   * destination mini-viewer (matplotlib mark_inset style).
   */
  _calloutPairs(src, dst) {
    // Skip callouts if the two boxes overlap
    const overlaps =
      src.x < dst.x + dst.w &&
      src.x + src.w > dst.x &&
      src.y < dst.y + dst.h &&
      src.y + src.h > dst.y;
    if (overlaps) return [];

    const sc = {
      tl: [src.x, src.y],
      tr: [src.x + src.w, src.y],
      br: [src.x + src.w, src.y + src.h],
      bl: [src.x, src.y + src.h],
    };
    const dc = {
      tl: [dst.x, dst.y],
      tr: [dst.x + dst.w, dst.y],
      br: [dst.x + dst.w, dst.y + dst.h],
      bl: [dst.x, dst.y + dst.h],
    };

    const rightOf = dst.x >= src.x + src.w;
    const leftOf = dst.x + dst.w <= src.x;
    const below = dst.y >= src.y + src.h;
    const above = dst.y + dst.h <= src.y;

    if (rightOf && !above && !below) return [[sc.tr, dc.tl], [sc.br, dc.bl]];
    if (leftOf && !above && !below) return [[sc.tl, dc.tr], [sc.bl, dc.br]];
    if (below && !leftOf && !rightOf) return [[sc.bl, dc.tl], [sc.br, dc.tr]];
    if (above && !leftOf && !rightOf) return [[sc.tl, dc.bl], [sc.tr, dc.br]];

    // Diagonal quadrants: connect the two outer tangent corners
    if (rightOf && above) return [[sc.tl, dc.tl], [sc.br, dc.br]];
    if (rightOf && below) return [[sc.tr, dc.tr], [sc.bl, dc.bl]];
    if (leftOf && above) return [[sc.tr, dc.tr], [sc.bl, dc.bl]];
    if (leftOf && below) return [[sc.tl, dc.tl], [sc.br, dc.br]];
    return [];
  }

  /**
   * Draw publication-quality ROI square, callout lines, inset frame, handles,
   * and magnification badge on the 2D overlay canvas.
   */
  drawCanvas2D(ctx, cssW, cssH) {
    if (!this.enabled || cssW <= 0 || cssH <= 0) return;
    const { src, dst, zoom } = this.getRects(cssW, cssH);
    const theme = this.getTheme();

    ctx.save();

    // 1. Callout / leader lines connecting source square to mini-viewer
    if (this.showCallouts) {
      const pairs = this._calloutPairs(src, dst);
      if (pairs.length > 0) {
        ctx.lineCap = "round";
        // Subtle dark halo behind callout lines for legibility on bright colormaps
        ctx.strokeStyle = "rgba(4, 9, 18, 0.55)";
        ctx.lineWidth = 3.0;
        ctx.setLineDash([5, 4]);
        for (const [p0, p1] of pairs) {
          ctx.beginPath();
          ctx.moveTo(p0[0], p0[1]);
          ctx.lineTo(p1[0], p1[1]);
          ctx.stroke();
        }
        ctx.strokeStyle = theme.callout;
        ctx.lineWidth = 1.4;
        for (const [p0, p1] of pairs) {
          ctx.beginPath();
          ctx.moveTo(p0[0], p0[1]);
          ctx.lineTo(p1[0], p1[1]);
          ctx.stroke();
        }
        ctx.setLineDash([]);
      }
    }

    // 2. Source ROI zoomed square
    const srcHovered = this.hoverHit && this.hoverHit.target === "src";
    ctx.save();
    ctx.shadowColor = "rgba(0, 0, 0, 0.65)";
    ctx.shadowBlur = 4;
    ctx.strokeStyle = theme.stroke;
    ctx.lineWidth = srcHovered ? 2.2 : 1.75;
    ctx.strokeRect(src.x + 0.5, src.y + 0.5, src.w - 1, src.h - 1);
    ctx.restore();

    // Crisp corner ticks on source ROI
    const tick = Math.min(8, src.w * 0.22, src.h * 0.22);
    ctx.strokeStyle = theme.stroke;
    ctx.lineWidth = 2.4;
    const drawCornerTicks = (r, t) => {
      ctx.beginPath();
      // TL
      ctx.moveTo(r.x, r.y + t); ctx.lineTo(r.x, r.y); ctx.lineTo(r.x + t, r.y);
      // TR
      ctx.moveTo(r.x + r.w - t, r.y); ctx.lineTo(r.x + r.w, r.y); ctx.lineTo(r.x + r.w, r.y + t);
      // BR
      ctx.moveTo(r.x + r.w, r.y + r.h - t); ctx.lineTo(r.x + r.w, r.y + r.h); ctx.lineTo(r.x + r.w - t, r.y + r.h);
      // BL
      ctx.moveTo(r.x + t, r.y + r.h); ctx.lineTo(r.x, r.y + r.h); ctx.lineTo(r.x, r.y + r.h - t);
      ctx.stroke();
    };
    drawCornerTicks(src, tick);

    // 3. Mini-Viewer destination frame (publication border + drop shadow)
    const dstHovered = this.hoverHit && this.hoverHit.target === "dst";
    ctx.save();
    ctx.shadowColor = "rgba(0, 0, 0, 0.72)";
    ctx.shadowBlur = 14;
    ctx.shadowOffsetY = 4;
    ctx.strokeStyle = theme.stroke;
    ctx.lineWidth = dstHovered ? 2.6 : 2.1;
    ctx.strokeRect(dst.x + 0.5, dst.y + 0.5, dst.w - 1, dst.h - 1);
    ctx.restore();

    // Inner subtle hairline for crisp contrast against dark particles
    ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
    ctx.lineWidth = 1;
    ctx.strokeRect(dst.x + 2.5, dst.y + 2.5, dst.w - 5, dst.h - 5);

    // Corner resize handles on hover
    if (dstHovered || (this.dragState && this.dragState.target === "dst")) {
      const hs = 6;
      ctx.fillStyle = theme.stroke;
      const corners = [
        [dst.x, dst.y],
        [dst.x + dst.w, dst.y],
        [dst.x + dst.w, dst.y + dst.h],
        [dst.x, dst.y + dst.h],
      ];
      for (const [hx, hy] of corners) {
        ctx.fillRect(hx - hs * 0.5, hy - hs * 0.5, hs, hs);
      }
    }

    // 4. Compact magnification badge in top-left of mini-viewer
    if (this.showBadge) {
      const label = `${zoom.toFixed(1)}×`;
      ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
      const tw = ctx.measureText(label).width;
      const padX = 7;
      const bh = 20;
      const bw = Math.ceil(tw + padX * 2);
      const bx = dst.x + 8;
      const by = dst.y + 8;

      ctx.fillStyle = theme.badgeBg;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 4);
      ctx.fill();
      ctx.strokeStyle = theme.stroke;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = theme.badgeText;
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.fillText(label, bx + padX, by + bh * 0.5 + 0.5);
    }

    ctx.restore();
  }
}
