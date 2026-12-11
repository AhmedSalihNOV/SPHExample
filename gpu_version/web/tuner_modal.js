// Shared Auto-Tune Modal controller for both LiveViewer (index.html) and Case Builder (builder.html).

const PARAM_ORDER = [
  "timeStepping",
  "GPUCellSubdivision",
  "GPUXCellSubdivision",
  "GPUUseGraph",
  "GPUDoublePosition",
  "GPUOriginShift",
  "GPUInteractionFastMath",
  "GPUFuseCorrector",
  "GPUSymmetricInteractions",
  "GPURadialInteractions",
  "GPUPackVelRhoP",
  "GPUPackPosition",
  "GPUSphericalRowClip",
];

const PARAM_LABELS = {
  floatType: "Float Precision",
  timeStepping: "Time Stepping",
  GPUCellSubdivision: "GPUCellSubdivision (R)",
  GPUXCellSubdivision: "GPUXCellSubdivision (Rx)",
  GPUUseGraph: "GPUUseGraph",
  GPUDoublePosition: "GPUDoublePosition",
  GPUOriginShift: "GPUOriginShift",
  GPUInteractionFastMath: "GPUInteractionFastMath",
  GPUFuseCorrector: "GPUFuseCorrector",
  GPUSymmetricInteractions: "GPUSymmetricInteractions",
  GPURadialInteractions: "GPURadialInteractions",
  GPUPackVelRhoP: "GPUPackVelRhoP",
  GPUPackPosition: "GPUPackPosition",
  GPUSphericalRowClip: "GPUSphericalRowClip",
};

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtVal(v) {
  if (v === true) return "true";
  if (v === false) return "false";
  if (v === null || v === undefined) return "—";
  return String(v);
}

function injectTunerStyles() {
  if (document.getElementById("sph-tuner-styles")) return;
  const style = document.createElement("style");
  style.id = "sph-tuner-styles";
  style.textContent = `
    .tuner-backdrop {
      position: fixed; inset: 0; z-index: 9500;
      background: rgba(6, 10, 18, 0.72); backdrop-filter: blur(4px);
      display: flex; align-items: center; justify-content: center; padding: 18px;
    }
    .tuner-backdrop.hidden { display: none; }
    .tuner-dialog {
      width: min(860px, 96vw); max-height: 90vh;
      background: #111827; color: #e5e7eb;
      border: 1px solid #283548; border-radius: 12px;
      box-shadow: 0 24px 64px rgba(0,0,0,0.55);
      display: flex; flex-direction: column; overflow: hidden;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }
    .tuner-header {
      display: flex; align-items: center; justify-content: space-between;
      padding: 14px 18px; border-bottom: 1px solid #1f2937;
      background: #0d1320;
    }
    .tuner-header h2 { margin: 0; font-size: 16px; font-weight: 600; color: #f8fafc; }
    .tuner-sub { font-size: 11.5px; color: #94a3b8; margin-top: 2px; }
    .tuner-body { padding: 16px 18px; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; }
    .tuner-mode-row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .tuner-mode-btn {
      display: flex; flex-direction: column; align-items: flex-start; gap: 4px;
      padding: 12px 14px; border-radius: 9px; cursor: pointer;
      border: 1px solid #334155; background: #162033; color: #e2e8f0;
      text-align: left; transition: border-color 0.15s, background 0.15s, transform 0.1s;
    }
    .tuner-mode-btn:hover:not(:disabled) { border-color: #38bdf8; background: #1b2942; }
    .tuner-mode-btn.active { border-color: #38bdf8; background: #17304d; box-shadow: 0 0 0 1px #38bdf8 inset; }
    .tuner-mode-btn:disabled { opacity: 0.55; cursor: wait; }
    .tuner-mode-title { font-size: 14px; font-weight: 600; color: #f8fafc; }
    .tuner-mode-desc { font-size: 11.5px; color: #94a3b8; line-height: 1.35; }
    .tuner-status {
      padding: 10px 14px; border-radius: 8px; font-size: 12.5px;
      background: #0f172a; border: 1px solid #1e293b; color: #cbd5e1;
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
    }
    .tuner-status.ok { border-color: #10b98166; background: #06281e; color: #d1fae5; }
    .tuner-status.err { border-color: #ef444466; background: #2c0b0e; color: #fecaca; }
    .tuner-badge {
      display: inline-block; padding: 2px 8px; border-radius: 999px;
      font-size: 11px; font-weight: 600; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      background: #1e293b; color: #38bdf8;
    }
    .tuner-badge.gain { background: #065f46; color: #6ee7b7; }
    .tuner-table { width: 100%; border-collapse: collapse; font-size: 12px; }
    .tuner-table th {
      text-align: left; padding: 7px 10px; font-size: 11px; font-weight: 600;
      text-transform: uppercase; letter-spacing: 0.04em;
      color: #94a3b8; border-bottom: 1px solid #1f2937; background: #0d1320;
    }
    .tuner-table td { padding: 7px 10px; border-bottom: 1px solid #1e293b; vertical-align: top; }
    .tuner-table tr.changed td { background: rgba(56, 189, 248, 0.07); }
    .tuner-val-cur { font-family: ui-monospace, monospace; color: #94a3b8; }
    .tuner-val-sug { font-family: ui-monospace, monospace; color: #38bdf8; font-weight: 600; }
    .tuner-val-same { font-family: ui-monospace, monospace; color: #64748b; }
    .tuner-reason { font-size: 11px; color: #94a3b8; margin-top: 2px; }
    .tuner-section-title { font-size: 12px; font-weight: 600; color: #cbd5e1; margin: 4px 0 6px; }
    .tuner-snippet {
      background: #0b101b; border: 1px solid #1e293b; border-radius: 8px;
      padding: 10px 12px; font-family: ui-monospace, monospace; font-size: 11.5px;
      color: #e2e8f0; overflow-x: auto; margin: 0; white-space: pre;
    }
    .tuner-footer {
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      padding: 12px 18px; border-top: 1px solid #1f2937; background: #0d1320;
    }
    .tuner-btn {
      padding: 7px 14px; border-radius: 7px; font-size: 12.5px; font-weight: 600;
      border: 1px solid #334155; background: #1e293b; color: #e2e8f0; cursor: pointer;
    }
    .tuner-btn:hover:not(:disabled) { background: #273449; border-color: #475569; }
    .tuner-btn.primary { background: #0284c7; border-color: #0ea5e9; color: #fff; }
    .tuner-btn.primary:hover:not(:disabled) { background: #0369a1; }
    .tuner-btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .tuner-spinner {
      display: inline-block; width: 13px; height: 13px;
      border: 2px solid #38bdf844; border-top-color: #38bdf8;
      border-radius: 50%; animation: sph-tuner-spin 0.7s linear infinite;
    }
    .tuner-budget-bar {
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      padding: 8px 12px; border-radius: 8px;
      background: #0f172a; border: 1px solid #1e293b; font-size: 12px; color: #cbd5e1;
      flex-wrap: wrap;
    }
    .tuner-budget-left { display: flex; align-items: center; gap: 8px; cursor: pointer; }
    .tuner-budget-left input[type="checkbox"] { accent-color: #38bdf8; width: 14px; height: 14px; cursor: pointer; }
    .tuner-budget-input-wrap { display: flex; align-items: center; gap: 6px; }
    .tuner-budget-input {
      width: 64px; padding: 4px 7px; border-radius: 6px;
      background: #162033; border: 1px solid #334155; color: #f8fafc;
      font-family: ui-monospace, monospace; font-size: 12px; text-align: right;
    }
    .tuner-budget-input:disabled { opacity: 0.4; cursor: not-allowed; }
    .tuner-budget-hint { font-size: 11px; color: #94a3b8; }
    @keyframes sph-tuner-spin { to { transform: rotate(360deg); } }
  `;
  document.head.appendChild(style);
}

/**
 * Initialize a reusable Auto-Tune modal.
 * @param {object} opts
 * @param {(mode: string, opts: { enforceTimeBudget: boolean, maxSeconds: number }) => Promise<object>} opts.runTune
 * @param {((result: object) => void) | null} [opts.onApply] - optional callback to apply suggestedParams
 */
export function initTunerModal({ runTune, onApply = null }) {
  injectTunerStyles();

  const backdrop = document.createElement("div");
  backdrop.id = "sphTunerModal";
  backdrop.className = "tuner-backdrop hidden";
  backdrop.innerHTML = `
    <div class="tuner-dialog" role="dialog" aria-modal="true" aria-labelledby="tunerTitle">
      <div class="tuner-header">
        <div>
          <h2 id="tunerTitle">⚡ Auto-Tune Simulation</h2>
          <div class="tuner-sub">Runs a few GPU steps to compare your current parameters against tuned suggestions.</div>
        </div>
        <button id="tunerCloseBtn" class="tuner-btn" title="Close (Esc)">✕</button>
      </div>
      <div class="tuner-body">
        <div class="tuner-budget-bar">
          <label class="tuner-budget-left">
            <input id="tunerChkTimeLimit" type="checkbox" checked />
            <span><strong>Limit tuning time</strong></span>
          </label>
          <div class="tuner-budget-input-wrap">
            <input id="tunerInpMaxSec" class="tuner-budget-input" type="number" min="2" max="600" step="1" value="10" />
            <span>s</span>
            <span id="tunerBudgetHint" class="tuner-budget-hint">Stops early to stay within budget</span>
          </div>
        </div>

        <div class="tuner-mode-row">
          <button id="tunerBtnSpeed" class="tuner-mode-btn">
            <span class="tuner-mode-title">⚡ Tune for Speed</span>
            <span class="tuner-mode-desc">Benchmarks CUDA graphs, cell subdivision (R/Rx), fused corrector, packed layouts, N3L &amp; time stepping.</span>
          </button>
          <button id="tunerBtnPrecision" class="tuner-mode-btn">
            <span class="tuner-mode-title">🎯 Tune for Precision</span>
            <span class="tuner-mode-desc">Evaluates Float64 positions, strict IEEE-754 math, reference R=1 neighbor grid &amp; higher-order time stepping.</span>
          </button>
        </div>

        <div id="tunerStatus" class="tuner-status">
          <span>Choose <strong>Tune for Speed</strong> or <strong>Tune for Precision</strong> above to start auto-tuning.</span>
        </div>

        <div id="tunerResults" style="display:none; flex-direction:column; gap:12px;">
          <div>
            <div class="tuner-section-title">Current vs Suggested Parameters</div>
            <table class="tuner-table">
              <thead>
                <tr>
                  <th>Parameter</th>
                  <th>Current</th>
                  <th>Suggested</th>
                </tr>
              </thead>
              <tbody id="tunerParamsBody"></tbody>
            </table>
          </div>

          <details>
            <summary class="tuner-section-title" style="cursor:pointer;">Benchmarked Candidates</summary>
            <table class="tuner-table" style="margin-top:6px;">
              <thead>
                <tr>
                  <th>Candidate</th>
                  <th>Steps</th>
                  <th>ms / step</th>
                  <th>steps / s</th>
                  <th>Speedup</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody id="tunerCandsBody"></tbody>
            </table>
          </details>

          <details id="tunerSnippetDetails">
            <summary class="tuner-section-title" style="cursor:pointer;">Julia SimulationMetaData Snippet</summary>
            <pre id="tunerSnippetPre" class="tuner-snippet" style="margin-top:6px;"></pre>
          </details>
        </div>
      </div>
      <div class="tuner-footer">
        <span id="tunerFooterInfo" style="font-size:11.5px; color:#94a3b8;">Max tuning budget: 10 seconds</span>
        <div style="display:flex; gap:8px;">
          <button id="tunerCopyBtn" class="tuner-btn" disabled>Copy Julia Snippet</button>
          ${onApply ? '<button id="tunerApplyBtn" class="tuner-btn primary" disabled>Apply Suggested Parameters</button>' : ""}
        </div>
      </div>
    </div>
  `;
  document.body.appendChild(backdrop);

  const btnClose = backdrop.querySelector("#tunerCloseBtn");
  const chkTimeLimit = backdrop.querySelector("#tunerChkTimeLimit");
  const inpMaxSec = backdrop.querySelector("#tunerInpMaxSec");
  const budgetHint = backdrop.querySelector("#tunerBudgetHint");
  const btnSpeed = backdrop.querySelector("#tunerBtnSpeed");
  const btnPrecision = backdrop.querySelector("#tunerBtnPrecision");
  const statusEl = backdrop.querySelector("#tunerStatus");
  const resultsEl = backdrop.querySelector("#tunerResults");
  const paramsBody = backdrop.querySelector("#tunerParamsBody");
  const candsBody = backdrop.querySelector("#tunerCandsBody");
  const snippetPre = backdrop.querySelector("#tunerSnippetPre");
  const footerInfo = backdrop.querySelector("#tunerFooterInfo");
  const btnCopy = backdrop.querySelector("#tunerCopyBtn");
  const btnApply = backdrop.querySelector("#tunerApplyBtn");

  function syncBudgetControls() {
    const enforce = chkTimeLimit.checked;
    inpMaxSec.disabled = !enforce || running;
    const sec = Math.max(2, Math.min(600, Number(inpMaxSec.value) || 10));
    budgetHint.textContent = enforce
      ? `Stops early to stay within ${sec}s`
      : "Unlimited — benchmarks every candidate";
    if (!lastResult) {
      footerInfo.textContent = enforce
        ? `Max tuning budget: ${sec} seconds`
        : "Time budget: unlimited (test all candidates)";
    }
  }
  chkTimeLimit.addEventListener("change", syncBudgetControls);
  inpMaxSec.addEventListener("input", syncBudgetControls);

  let lastResult = null;
  let running = false;
  let timerId = null;

  function open() {
    backdrop.classList.remove("hidden");
  }

  function close() {
    if (running) return;
    backdrop.classList.add("hidden");
  }

  btnClose.addEventListener("click", close);
  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop) close();
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !backdrop.classList.contains("hidden")) close();
  });

  function setBusy(busy, mode) {
    running = busy;
    btnSpeed.disabled = busy;
    btnPrecision.disabled = busy;
    btnClose.disabled = busy;
    chkTimeLimit.disabled = busy;
    inpMaxSec.disabled = busy || !chkTimeLimit.checked;
    if (btnApply) btnApply.disabled = busy || !lastResult;
    btnCopy.disabled = busy || !lastResult;
    btnSpeed.classList.toggle("active", mode === "speed");
    btnPrecision.classList.toggle("active", mode === "precision");
  }

  function renderResult(res) {
    lastResult = res;
    resultsEl.style.display = "flex";
    const recOk = res.recommended?.status === "ok";
    const speedup = res.recommended?.speedup ?? 1.0;
    const badgeClass = !recOk ? "tuner-badge" : (speedup > 1.02 ? "tuner-badge gain" : "tuner-badge");
    const badgeText = recOk ? `${Number(speedup).toFixed(2)}×` : "Failed";

    statusEl.className = recOk ? "tuner-status ok" : "tuner-status err";
    statusEl.innerHTML = `
      <span>${escHtml(res.summary || "Auto-tuning complete.")}</span>
      <span class="${badgeClass}">${escHtml(badgeText)}</span>
    `;

    // Build change reason lookup
    const reasonMap = {};
    for (const ch of res.changes || []) {
      reasonMap[ch.parameter] = ch.reason;
    }

    const cur = res.currentParams || {};
    const sug = res.suggestedParams || {};
    const rows = [];
    for (const key of PARAM_ORDER) {
      if (!(key in cur) && !(key in sug)) continue;
      const changed = cur[key] !== sug[key];
      const label = PARAM_LABELS[key] || key;
      const reason = reasonMap[key] ? `<div class="tuner-reason">${escHtml(reasonMap[key])}</div>` : "";
      rows.push(`
        <tr class="${changed ? "changed" : ""}">
          <td><strong>${escHtml(label)}</strong>${reason}</td>
          <td class="tuner-val-cur">${escHtml(fmtVal(cur[key]))}</td>
          <td class="${changed ? "tuner-val-sug" : "tuner-val-same"}">${escHtml(fmtVal(sug[key]))}${changed ? " ★" : ""}</td>
        </tr>
      `);
    }
    paramsBody.innerHTML = rows.join("");

    // Candidates table
    const candRows = (res.candidates || []).map((c) => {
      const ms = c.msPerStep != null ? Number(c.msPerStep).toFixed(3) : "—";
      const sps = c.stepsPerSecond != null ? Number(c.stepsPerSecond).toFixed(1) : "—";
      const sp = c.status === "ok" ? `${Number(c.speedup ?? 1).toFixed(2)}×` : "—";
      const isRec = recOk && res.recommended && c.name === res.recommended.name;
      return `
        <tr class="${isRec ? "changed" : ""}">
          <td><strong>${escHtml(c.name)}</strong>${isRec ? ' <span class="tuner-badge gain">Recommended</span>' : ""}</td>
          <td>${escHtml(c.steps)}</td>
          <td class="tuner-val-cur">${escHtml(ms)}</td>
          <td class="tuner-val-cur">${escHtml(sps)}</td>
          <td class="${isRec ? "tuner-val-sug" : "tuner-val-cur"}">${escHtml(sp)}</td>
          <td>${escHtml(c.status)}${c.error ? ` (${escHtml(c.error.slice(0, 60))})` : ""}</td>
        </tr>
      `;
    });
    candsBody.innerHTML = candRows.join("");

    snippetPre.textContent = res.juliaSnippet || "";
    footerInfo.textContent = `Tuned ${res.particleCount ?? "?"} particles (${res.dimensions ?? "?"}D) in ${res.elapsedSeconds ?? "?"}s`;
    btnCopy.disabled = !recOk;
    if (btnApply) btnApply.disabled = !recOk;
  }

  async function startTune(mode) {
    if (running) return;
    lastResult = null;
    const enforceTimeBudget = chkTimeLimit.checked;
    const maxSeconds = Math.max(2, Math.min(600, Number(inpMaxSec.value) || 10));
    setBusy(true, mode);
    const t0 = performance.now();
    statusEl.className = "tuner-status";
    const updateTimer = () => {
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      const budgetLabel = enforceTimeBudget
        ? `${sec}s / ${maxSeconds.toFixed(1)}s`
        : `${sec}s · testing all candidates`;
      statusEl.innerHTML = `
        <span style="display:flex;align-items:center;gap:8px;">
          <span class="tuner-spinner"></span>
          <span>Auto-tuning for <strong>${mode === "speed" ? "Speed" : "Precision"}</strong>… running GPU steps (${budgetLabel})</span>
        </span>
      `;
    };
    updateTimer();
    timerId = setInterval(updateTimer, 200);
    try {
      const res = await runTune(mode, { enforceTimeBudget, maxSeconds });
      renderResult(res);
    } catch (err) {
      statusEl.className = "tuner-status err";
      statusEl.textContent = `Auto-tune failed: ${err?.message || err}`;
    } finally {
      clearInterval(timerId);
      timerId = null;
      setBusy(false, mode);
    }
  }

  btnSpeed.addEventListener("click", () => startTune("speed"));
  btnPrecision.addEventListener("click", () => startTune("precision"));

  btnCopy.addEventListener("click", async () => {
    if (!lastResult?.juliaSnippet) return;
    try {
      await navigator.clipboard.writeText(lastResult.juliaSnippet);
      btnCopy.textContent = "Copied!";
      setTimeout(() => { btnCopy.textContent = "Copy Julia Snippet"; }, 1400);
    } catch {
      btnCopy.textContent = "Copy failed";
      setTimeout(() => { btnCopy.textContent = "Copy Julia Snippet"; }, 1400);
    }
  });

  if (btnApply && onApply) {
    btnApply.addEventListener("click", () => {
      if (!lastResult) return;
      onApply(lastResult);
      btnApply.textContent = "Applied ✓";
      setTimeout(() => {
        btnApply.textContent = "Apply Suggested Parameters";
        close();
      }, 650);
    });
  }

  return { open, close, startTune };
}
