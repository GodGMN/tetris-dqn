// Tetris DQN — Minimal Web UI

const PIECE_COLORS = [
  null,
  "#38bdf8", // I
  "#facc15", // O
  "#a78bfa", // T
  "#4ade80", // S
  "#f87171", // Z
  "#60a5fa", // J
  "#fb923c", // L
];

let pieceMeta = [];
let checkpoints = [];
let isTraining = false;
let selectedRewardMode = "tetris_only";

// -------------------- Canvas Renderer --------------------

function drawCell(ctx, c, r, cell, colorIdx) {
  const pad = Math.max(1, Math.floor(cell * 0.08));
  ctx.fillStyle = PIECE_COLORS[colorIdx] || "#94a3b8";
  ctx.fillRect(c * cell + pad, r * cell + pad, cell - pad * 2, cell - pad * 2);
}

function drawBoard(ctx, width, height, grid, opts = {}) {
  const cell = width / 10;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#07090e";
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "rgba(255, 255, 255, 0.035)";
  ctx.lineWidth = 1;
  for (let c = 1; c < 10; c++) {
    ctx.beginPath();
    ctx.moveTo(c * cell, 0);
    ctx.lineTo(c * cell, height);
    ctx.stroke();
  }
  for (let r = 1; r < 20; r++) {
    ctx.beginPath();
    ctx.moveTo(0, r * cell);
    ctx.lineTo(width, r * cell);
    ctx.stroke();
  }

  if (opts.heatmap) {
    for (let r = 0; r < 20; r++) {
      for (let c = 0; c < 10; c++) {
        const v = opts.heatmap[r][c];
        if (v > 0.2) {
          ctx.fillStyle = `rgba(56, 189, 248, ${((v - 0.2) * 0.45).toFixed(3)})`;
          ctx.fillRect(c * cell, r * cell, cell, cell);
        }
      }
    }
  }

  if (grid) {
    for (let r = 0; r < 20; r++) {
      const row = grid[r];
      for (let c = 0; c < 10; c++) {
        if (row[c] > 0) drawCell(ctx, c, r, cell, row[c]);
      }
    }
  }

  if (opts.ghost && pieceMeta[opts.ghost.piece_id]) {
    const rot = pieceMeta[opts.ghost.piece_id].rotations[opts.ghost.rot_idx];
    if (rot) {
      ctx.save();
      ctx.strokeStyle = "rgba(255,255,255,0.28)";
      ctx.lineWidth = 1.5;
      for (const [dr, dc] of rot.cells) {
        ctx.strokeRect((opts.ghost.x + dc) * cell + 2, (opts.ghost.y + dr) * cell + 2, cell - 4, cell - 4);
      }
      ctx.restore();
    }
  }

  if (opts.falling && pieceMeta[opts.falling.piece_id]) {
    const rot = pieceMeta[opts.falling.piece_id].rotations[opts.falling.rot_idx];
    if (rot) {
      for (const [dr, dc] of rot.cells) {
        drawCell(ctx, opts.falling.x + dc, opts.falling.y + dr, cell, opts.falling.piece_id + 1);
      }
    }
  }

  if (opts.flashRows && opts.flashRows.length > 0) {
    ctx.fillStyle = "rgba(255, 255, 255, 0.7)";
    for (const r of opts.flashRows) {
      ctx.fillRect(0, r * cell, width, cell);
    }
  }
}

function drawNextPiece(canvas, pieceId) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (pieceId == null || !pieceMeta[pieceId]) return;
  const rot = pieceMeta[pieceId].rotations[0];
  const cell = 18;
  const ox = Math.floor((canvas.width - rot.width * cell) / 2);
  const oy = Math.floor((canvas.height - rot.height * cell) / 2);
  ctx.fillStyle = PIECE_COLORS[pieceId + 1];
  for (const [dr, dc] of rot.cells) {
    ctx.fillRect(ox + dc * cell + 1, oy + dr * cell + 1, cell - 2, cell - 2);
  }
}

// -------------------- Minimal Learning Chart --------------------

function fmtNum(n) {
  if (n >= 1000000) return `${(n / 1000000).toFixed(1)}M`;
  if (n >= 10000) return `${(n / 1000).toFixed(1)}k`;
  return Math.round(n).toLocaleString();
}

function drawLearningChart(history) {
  const canvas = document.getElementById("learning-chart");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (!history || history.length < 2) {
    ctx.fillStyle = "#525c70";
    ctx.font = "12px system-ui";
    ctx.textAlign = "center";
    ctx.fillText("Pulsa Entrenar para empezar", W / 2, H / 2);
    return;
  }

  const padL = 46, padR = 12, padT = 10, padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const getY = (d) => (d.avg_nes != null ? d.avg_nes : d.avg_lines * 40);
  const maxVal = Math.max(100, ...history.map(getY));
  const minX = history[0].steps ?? history[0].ep;
  const maxX = Math.max(minX + 1, history[history.length - 1].steps ?? history[history.length - 1].ep);

  ctx.strokeStyle = "rgba(255,255,255,0.05)";
  ctx.fillStyle = "#647087";
  ctx.font = "11px ui-monospace, monospace";
  ctx.textAlign = "right";
  for (let i = 0; i <= 2; i++) {
    const y = padT + (plotH * i) / 2;
    const v = (maxVal * (2 - i)) / 2;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillText(fmtNum(v), padL - 6, y + 4);
  }

  ctx.textAlign = "center";
  ctx.fillText(`Ep ${history[0].ep}`, padL + 18, H - 5);
  ctx.fillText(`Ep ${history[history.length - 1].ep}`, W - padR - 22, H - 5);

  const xOf = (pt) => padL + (((pt.steps ?? pt.ep) - minX) / (maxX - minX)) * plotW;
  const yOf = (v) => padT + plotH - (v / maxVal) * plotH;

  ctx.beginPath();
  history.forEach((pt, idx) => {
    const x = xOf(pt);
    const y = yOf(getY(pt));
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.lineTo(xOf(history[history.length - 1]), padT + plotH);
  ctx.lineTo(xOf(history[0]), padT + plotH);
  ctx.closePath();
  ctx.fillStyle = "rgba(56, 189, 248, 0.1)";
  ctx.fill();

  ctx.beginPath();
  history.forEach((pt, idx) => {
    const x = xOf(pt);
    const y = yOf(getY(pt));
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2;
  ctx.stroke();
}

// -------------------- Navigation & Settings Drawer --------------------

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

function setDrawer(open) {
  document.getElementById("settings-drawer").classList.toggle("open", open);
  document.getElementById("drawer-backdrop").classList.toggle("open", open);
}
document.getElementById("btn-settings").onclick = () => setDrawer(true);
document.getElementById("btn-close-drawer").onclick = () => setDrawer(false);
document.getElementById("drawer-backdrop").onclick = () => setDrawer(false);

// -------------------- Training Boards (8 clean boards) --------------------

const miniBoards = [];

function initTrainBoardsGrid() {
  const container = document.getElementById("train-boards");
  container.innerHTML = "";
  for (let i = 0; i < 8; i++) {
    const el = document.createElement("div");
    el.className = "mini-board";
    const canvas = document.createElement("canvas");
    canvas.width = 140;
    canvas.height = 280;
    const meta = document.createElement("div");
    meta.className = "mini-meta";
    meta.innerHTML = `<span><strong class="mn">0</strong> pts</span><span><span class="ml">0</span>L</span>`;
    el.appendChild(canvas);
    el.appendChild(meta);
    container.appendChild(el);
    miniBoards.push({
      canvas,
      ctx: canvas.getContext("2d"),
      nesEl: meta.querySelector(".mn"),
      linesEl: meta.querySelector(".ml"),
    });
  }
}

function updateStatusUI(s) {
  isTraining = s.running;
  document.getElementById("gpu-label").textContent = s.gpu_name;
  document.getElementById("train-dot").className = "dot " + (s.running ? "running" : "paused");

  const toggleBtn = document.getElementById("btn-toggle-train");
  toggleBtn.textContent = s.running ? "Pausar" : "Entrenar";
  toggleBtn.classList.toggle("is-running", s.running);

  document.getElementById("kpi-episodes").textContent = s.total_episodes.toLocaleString();
  document.getElementById("kpi-avg-nes").textContent = fmtNum(s.avg_nes_score || 0);
  document.getElementById("kpi-avg-lines").textContent = s.avg_lines.toFixed(1);
  document.getElementById("kpi-tetris-pct").textContent = `${(s.tetris_pct || 0).toFixed(0)}%`;
  document.getElementById("kpi-best-nes").textContent = fmtNum(s.best_nes_score || 0);
  document.getElementById("kpi-sps").textContent = `${Math.round(s.steps_per_sec)} /s`;
  document.getElementById("buffer-badge").textContent =
    `Buffer ${Math.round(s.buffer_size / 1000)}k / ${Math.round(s.buffer_capacity / 1000)}k`;

  document.querySelectorAll("#speed-mode-group button").forEach((b) => {
    b.classList.toggle("active", b.dataset.speed === s.speed_mode);
  });
}

function renderCheckpoints(list) {
  checkpoints = list || [];

  // Compact pills on Training tab (click to play!)
  const pillsEl = document.getElementById("checkpoint-pills");
  pillsEl.innerHTML = "";
  checkpoints.forEach((c) => {
    const btn = document.createElement("button");
    btn.className = `ckpt-pill tag-${c.tag || "manual"}`;
    btn.innerHTML = `<span>${c.label}</span><span class="sub">Jugar</span>`;
    btn.onclick = () => {
      document.querySelector('.tab[data-tab="showcase"]').click();
      document.getElementById("showcase-model").value = c.id;
      startShowcase();
    };
    pillsEl.appendChild(btn);
  });

  // Full list in Settings drawer
  const listEl = document.getElementById("checkpoint-list");
  listEl.innerHTML = "";
  checkpoints.forEach((c) => {
    const row = document.createElement("div");
    row.className = "ckpt-row";
    row.innerHTML = `
      <div class="ckpt-row-info">
        <span class="ckpt-row-name">${c.label}</span>
        <span class="ckpt-row-sub">Ep ${c.episodes} · Media ${c.avg_lines}L · Máx ${c.best_lines}L</span>
      </div>
      <div class="ckpt-row-btns">
        <button class="btn ghost small" data-act="load">Cargar</button>
        ${c.id !== "baseline_random" ? `<button class="btn ghost small" data-act="del">×</button>` : ""}
      </div>
    `;
    row.querySelector('[data-act="load"]').onclick = async () => {
      const res = await fetch("/api/checkpoints/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: c.id }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        alert(err.detail || "No se pudo cargar este checkpoint.");
        return;
      }
      setDrawer(false);
    };
    const del = row.querySelector('[data-act="del"]');
    if (del) {
      del.onclick = async () => {
        const res = await fetch(`/api/checkpoints/${encodeURIComponent(c.id)}`, { method: "DELETE" });
        const data = await res.json();
        renderCheckpoints(data.checkpoints);
      };
    }
    listEl.appendChild(row);
  });

  refreshModelSelects();
}

function refreshModelSelects() {
  const options = [
    { id: "__live__", label: "Modelo actual (en vivo)" },
    ...checkpoints.map((c) => ({ id: c.id, label: c.label })),
  ];

  const scSel = document.getElementById("showcase-model");
  const prevSc = scSel.value;
  scSel.innerHTML = options.map((o) => `<option value="${o.id}">${o.label}</option>`).join("");
  if (prevSc && options.some((o) => o.id === prevSc)) scSel.value = prevSc;
  else if (options.some((o) => o.id === "best_model_v3")) scSel.value = "best_model_v3";
  else if (options.some((o) => o.id === "best_model_v2")) scSel.value = "best_model_v2";
  else if (options.some((o) => o.id === "best_model")) scSel.value = "best_model";

  const defaults = [
    "baseline_random",
    checkpoints.find((c) => c.tag === "best")?.id || "__live__",
    checkpoints.find((c) => c.tag === "milestone")?.id || "",
    "",
  ];
  document.querySelectorAll(".arena-model-select").forEach((sel, idx) => {
    const prev = sel.value;
    const noneOpt = idx >= 2 ? `<option value="">Sin modelo</option>` : "";
    sel.innerHTML = noneOpt + options.map((o) => `<option value="${o.id}">${o.label}</option>`).join("");
    if (prev && (prev === "" || options.some((o) => o.id === prev))) sel.value = prev;
    else sel.value = defaults[idx] || "";
  });
}

function connectTrainWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/train`);
  ws.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    if (data.status) updateStatusUI(data.status);
    if (data.boards) {
      miniBoards.forEach((mb, idx) => {
        const b = data.boards[idx];
        if (!b) return;
        drawBoard(mb.ctx, mb.canvas.width, mb.canvas.height, b.grid);
        mb.nesEl.textContent = fmtNum(b.nes_score || 0);
        mb.linesEl.textContent = b.lines;
      });
    }
    if (data.history) drawLearningChart(data.history);
    if (data.checkpoints) renderCheckpoints(data.checkpoints);
  };
  ws.onclose = () => setTimeout(connectTrainWS, 1200);
}

// Controls
document.getElementById("btn-toggle-train").onclick = () => {
  fetch(isTraining ? "/api/train/pause" : "/api/train/start", { method: "POST" });
};

document.getElementById("btn-reset").onclick = () => {
  if (confirm("¿Reiniciar los pesos de la red neuronal desde cero?")) {
    fetch("/api/train/reset", { method: "POST" });
    setDrawer(false);
  }
};

document.querySelectorAll("#speed-mode-group button").forEach((btn) => {
  btn.onclick = () => {
    fetch("/api/train/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ speed_mode: btn.dataset.speed }),
    });
  };
});

document.querySelectorAll("#reward-mode-group button").forEach((btn) => {
  btn.onclick = () => {
    selectedRewardMode = btn.dataset.mode;
    document.querySelectorAll("#reward-mode-group button").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === selectedRewardMode);
    });
    updateSliderLabels();
  };
});

function updateSliderLabels() {
  const surv = parseFloat(document.getElementById("inp-survive").value);
  const ns = parseFloat(document.getElementById("inp-nesscale").value);
  const go = parseFloat(document.getElementById("inp-gameover").value);
  const hs = parseFloat(document.getElementById("inp-holeshape").value);
  const gm = parseFloat(document.getElementById("inp-gamma").value);
  const ed = parseInt(document.getElementById("inp-epsdecay").value, 10);

  document.getElementById("val-survive").textContent = `+${surv.toFixed(1)}`;
  document.getElementById("val-nesscale").textContent = `${ns.toFixed(2)}x`;
  if (selectedRewardMode === "tetris_only") {
    document.getElementById("line-formula").textContent =
      `1L 0 · 2L 0 · 3L 0 · 4L +${Math.round(1200 * ns)}`;
  } else {
    document.getElementById("line-formula").textContent =
      `1L +${Math.round(40 * ns)} · 2L +${Math.round(100 * ns)} · 3L +${Math.round(300 * ns)} · 4L +${Math.round(1200 * ns)}`;
  }
  document.getElementById("val-gameover").textContent = go;
  document.getElementById("val-holeshape").textContent = hs === 0 ? "0 (puro)" : `${hs}`;
  document.getElementById("val-gamma").textContent = gm.toFixed(3);
  document.getElementById("val-epsdecay").textContent = `${Math.round(ed / 1000)}k`;
}

["inp-survive", "inp-nesscale", "inp-gameover", "inp-holeshape", "inp-gamma", "inp-epsdecay"].forEach((id) => {
  document.getElementById(id).addEventListener("input", updateSliderLabels);
});

document.getElementById("btn-apply-cfg").onclick = async () => {
  await fetch("/api/train/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      reward_mode: selectedRewardMode,
      survive: parseFloat(document.getElementById("inp-survive").value),
      nes_scale: parseFloat(document.getElementById("inp-nesscale").value),
      game_over: parseFloat(document.getElementById("inp-gameover").value),
      hole_shaping: parseFloat(document.getElementById("inp-holeshape").value),
      gamma: parseFloat(document.getElementById("inp-gamma").value),
      eps_decay_steps: parseInt(document.getElementById("inp-epsdecay").value, 10),
    }),
  });
  setDrawer(false);
};

async function saveCheckpointPrompt() {
  const label = prompt("Nombre para el checkpoint (opcional):");
  if (label === null) return;
  const res = await fetch("/api/checkpoints/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label: label.trim() || null }),
  });
  const data = await res.json();
  renderCheckpoints(data.checkpoints);
}
document.getElementById("btn-save-ckpt").onclick = saveCheckpointPrompt;
document.getElementById("btn-save-ckpt-inline").onclick = saveCheckpointPrompt;

// -------------------- Comparar (Arena) --------------------

let arenaWS = null;
let arenaPaused = false;
const arenaCards = [];

function ensureArenaWS() {
  if (arenaWS && arenaWS.readyState <= 1) return arenaWS;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  arenaWS = new WebSocket(`${proto}://${location.host}/ws/arena`);
  arenaWS.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    if (data.type === "arena_state") renderArenaState(data);
  };
  return arenaWS;
}

function renderArenaState(data) {
  const stage = document.getElementById("arena-stage");
  const agents = data.agents || [];
  if (!agents.length) return;

  if (arenaCards.length !== agents.length) {
    stage.innerHTML = "";
    arenaCards.length = 0;
    agents.forEach(() => {
      const card = document.createElement("div");
      card.className = "arena-card";
      card.innerHTML = `
        <div class="arena-head">
          <span class="arena-title"></span>
          <span class="arena-state"></span>
        </div>
        <canvas width="200" height="400"></canvas>
        <div class="arena-foot">
          <span><strong class="am-nes accent">0</strong> pts</span>
          <span><strong class="am-lines">0</strong>L</span>
          <span><strong class="am-4l">0</strong>×4L</span>
        </div>
      `;
      stage.appendChild(card);
      const canvas = card.querySelector("canvas");
      arenaCards.push({
        card,
        title: card.querySelector(".arena-title"),
        state: card.querySelector(".arena-state"),
        canvas,
        ctx: canvas.getContext("2d"),
        nes: card.querySelector(".am-nes"),
        lines: card.querySelector(".am-lines"),
        tetrises: card.querySelector(".am-4l"),
      });
    });
  }

  const maxNes = Math.max(...agents.map((a) => a.state.nes_score || 0));
  agents.forEach((ag, i) => {
    const c = arenaCards[i];
    c.title.textContent = ag.label;
    c.title.title = ag.label;
    const isDead = ag.state.done;
    c.state.textContent = isDead ? "Fin" : "En juego";
    c.state.className = "arena-state" + (isDead ? " dead" : "");
    c.card.classList.toggle("dead", isDead);
    c.card.classList.toggle("leader", maxNes > 0 && (ag.state.nes_score || 0) === maxNes);
    c.nes.textContent = fmtNum(ag.state.nes_score || 0);
    c.lines.textContent = ag.state.lines;
    c.tetrises.textContent = ag.state.tetrises || 0;
    drawBoard(c.ctx, c.canvas.width, c.canvas.height, ag.state.grid);
  });
}

document.getElementById("btn-arena-start").onclick = () => {
  const models = Array.from(document.querySelectorAll(".arena-model-select"))
    .map((s) => s.value)
    .filter(Boolean);
  if (!models.length) return;
  const ws = ensureArenaWS();
  const speed_ms = parseInt(document.getElementById("arena-speed").value, 10);
  const lookahead = document.getElementById("chk-arena-2ply").checked;
  const sendStart = () => {
    arenaPaused = false;
    document.getElementById("btn-arena-pause").textContent = "Pausar";
    ws.send(JSON.stringify({ action: "start", models, speed_ms, lookahead }));
  };
  if (ws.readyState === 1) sendStart();
  else ws.onopen = sendStart;
};

document.getElementById("chk-arena-2ply").onchange = (e) => {
  if (arenaWS && arenaWS.readyState === 1) {
    arenaWS.send(JSON.stringify({ action: "lookahead", lookahead: e.target.checked }));
  }
};

document.getElementById("btn-arena-pause").onclick = () => {
  if (!arenaWS || arenaWS.readyState !== 1) return;
  arenaPaused = !arenaPaused;
  arenaWS.send(JSON.stringify({ action: arenaPaused ? "pause" : "resume" }));
  document.getElementById("btn-arena-pause").textContent = arenaPaused ? "Reanudar" : "Pausar";
};

document.getElementById("btn-arena-restart").onclick = () => {
  if (!arenaWS || arenaWS.readyState !== 1) {
    document.getElementById("btn-arena-start").click();
    return;
  }
  arenaPaused = false;
  document.getElementById("btn-arena-pause").textContent = "Pausar";
  arenaWS.send(JSON.stringify({ action: "restart" }));
};

document.getElementById("arena-speed").addEventListener("input", (e) => {
  const v = parseInt(e.target.value, 10);
  document.getElementById("arena-speed-val").textContent = `${v}ms`;
  if (arenaWS && arenaWS.readyState === 1) {
    arenaWS.send(JSON.stringify({ action: "speed", speed_ms: v }));
  }
});

// -------------------- Jugar (Showcase 60fps) --------------------

let scWS = null;
let scRunning = false;
let scSpeedMult = 1.0;
let scCurrent = null;
let scAnim = null;
let scRafId = null;

function ensureShowcaseWS() {
  if (scWS && scWS.readyState <= 1) return scWS;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  scWS = new WebSocket(`${proto}://${location.host}/ws/showcase`);
  scWS.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    if (data.type === "decision") handleShowcaseDecision(data);
  };
  return scWS;
}

function startShowcase() {
  const model_id = document.getElementById("showcase-model").value || "__live__";
  const lookahead = document.getElementById("chk-sc-2ply").checked;
  const ws = ensureShowcaseWS();
  scRunning = true;
  const send = () => ws.send(JSON.stringify({ action: "start", model_id, lookahead }));
  if (ws.readyState === 1) send();
  else ws.onopen = send;
}

document.getElementById("chk-sc-2ply").onchange = (e) => {
  if (scWS && scWS.readyState === 1) {
    scWS.send(JSON.stringify({ action: "lookahead", lookahead: e.target.checked }));
  }
};

function updateShowcaseHUD(data) {
  const lc = data.line_clears || [0, 0, 0, 0];
  document.getElementById("sc-nes").textContent = (data.nes_score || 0).toLocaleString();
  document.getElementById("sc-lines").textContent = data.lines;
  document.getElementById("sc-tetrises").textContent = lc[3];
  document.getElementById("sc-combos").textContent =
    `1L: ${lc[0]} · 2L: ${lc[1]} · 3L: ${lc[2]} · 4L: ${lc[3]}`;
}

function handleShowcaseDecision(data) {
  scCurrent = data;
  drawNextPiece(document.getElementById("showcase-next"), data.next_piece);
  updateXRaySummary(data);

  if (data.done || !data.chosen) {
    scRunning = false;
    scAnim = null;
    const canvas = document.getElementById("showcase-canvas");
    drawBoard(canvas.getContext("2d"), canvas.width, canvas.height, data.board_after);
    updateShowcaseHUD(data);
    return;
  }

  const target = data.chosen;
  const startX = Math.min(3, 10 - (pieceMeta[data.piece_id]?.rotations[0]?.width || 4));
  scAnim = {
    phase: scSpeedMult >= 25 ? "flash" : "move",
    x: startX,
    y: 0,
    rot: 0,
    targetX: target.x,
    targetY: target.landing_y,
    targetRot: target.rot_idx,
    stepAccum: 0,
    flashTimer: 0,
    lastTs: performance.now(),
  };

  if (!scRafId) scRafId = requestAnimationFrame(showcaseLoop);
}

function showcaseLoop(ts) {
  scRafId = null;
  if (!scAnim || !scCurrent) return;

  const dt = Math.min(0.08, (ts - scAnim.lastTs) / 1000);
  scAnim.lastTs = ts;

  const canvas = document.getElementById("showcase-canvas");
  const ctx = canvas.getContext("2d");
  const showHeatmap = document.getElementById("chk-xray").checked;

  if (!scRunning) {
    drawShowcaseFrame(ctx, canvas, showHeatmap);
    scRafId = requestAnimationFrame(showcaseLoop);
    return;
  }

  if (scAnim.phase === "move") {
    scAnim.stepAccum += dt * 12 * scSpeedMult;
    while (scAnim.stepAccum >= 1) {
      scAnim.stepAccum -= 1;
      if (scAnim.rot !== scAnim.targetRot) {
        scAnim.rot = (scAnim.rot + 1) % pieceMeta[scCurrent.piece_id].rotations.length;
        const rotW = pieceMeta[scCurrent.piece_id].rotations[scAnim.rot].width;
        scAnim.x = Math.min(scAnim.x, 10 - rotW);
      } else if (scAnim.x < scAnim.targetX) {
        scAnim.x += 1;
      } else if (scAnim.x > scAnim.targetX) {
        scAnim.x -= 1;
      } else {
        scAnim.phase = "drop";
        scAnim.stepAccum = 0;
        break;
      }
    }
  } else if (scAnim.phase === "drop") {
    scAnim.y += dt * 24 * scSpeedMult;
    if (scAnim.y >= scAnim.targetY) {
      scAnim.y = scAnim.targetY;
      scAnim.phase = "flash";
      scAnim.flashTimer = 0;
    }
  } else if (scAnim.phase === "flash") {
    const flashDur = (scCurrent.cleared_rows && scCurrent.cleared_rows.length > 0)
      ? Math.max(0.04, 0.22 / Math.sqrt(scSpeedMult))
      : Math.max(0.015, 0.05 / scSpeedMult);

    scAnim.flashTimer += dt;
    if (scAnim.flashTimer >= flashDur) {
      updateShowcaseHUD(scCurrent);
      drawBoard(ctx, canvas.width, canvas.height, scCurrent.board_after, {
        heatmap: showHeatmap ? scCurrent.heatmap : null,
      });
      scAnim = null;
      if (scRunning && scWS && scWS.readyState === 1) {
        scWS.send(JSON.stringify({ action: "next" }));
      }
      return;
    }
  }

  drawShowcaseFrame(ctx, canvas, showHeatmap);
  scRafId = requestAnimationFrame(showcaseLoop);
}

function drawShowcaseFrame(ctx, canvas, showHeatmap) {
  drawBoard(ctx, canvas.width, canvas.height, scCurrent.board_before, {
    heatmap: showHeatmap ? scCurrent.heatmap : null,
    ghost: {
      piece_id: scCurrent.piece_id,
      rot_idx: scAnim.targetRot,
      x: scAnim.targetX,
      y: scAnim.targetY,
    },
    falling: {
      piece_id: scCurrent.piece_id,
      rot_idx: scAnim.rot,
      x: scAnim.x,
      y: Math.floor(scAnim.y),
    },
    flashRows: scAnim.phase === "flash" ? scCurrent.cleared_rows : null,
  });
}

function updateXRaySummary(data) {
  const el = document.getElementById("xray-summary");
  if (!data.chosen) {
    el.textContent = data.done ? "Fin de la partida." : "";
    return;
  }
  const ch = data.chosen;
  const pName = pieceMeta[data.piece_id]?.name || "";
  el.innerHTML = `
    Pieza <strong>${pName}</strong> → col ${ch.x}, rot ${ch.rot_idx}<br/>
    V(s') = <strong>${ch.v_afterstate.toFixed(1)}</strong> · Q = <strong>${ch.q_value.toFixed(1)}</strong>
  `;
}

document.getElementById("btn-sc-play").onclick = () => {
  if (scCurrent && !scCurrent.done && scAnim) scRunning = true;
  else startShowcase();
};
document.getElementById("btn-sc-pause").onclick = () => { scRunning = false; };
document.getElementById("btn-sc-restart").onclick = () => startShowcase();

document.querySelectorAll("#sc-speed-group button").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll("#sc-speed-group button").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    scSpeedMult = parseFloat(btn.dataset.mult);
  };
});

// -------------------- Init --------------------

async function bootstrap() {
  initTrainBoardsGrid();
  updateSliderLabels();
  const res = await fetch("/api/meta");
  const meta = await res.json();
  pieceMeta = meta.pieces || [];
  if (meta.status) {
    updateStatusUI(meta.status);
    selectedRewardMode = meta.status.reward_config.reward_mode || "tetris_only";
    document.querySelectorAll("#reward-mode-group button").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === selectedRewardMode);
    });
    document.getElementById("inp-survive").value = meta.status.reward_config.survive;
    document.getElementById("inp-nesscale").value = meta.status.reward_config.nes_scale;
    document.getElementById("inp-gameover").value = meta.status.reward_config.game_over;
    document.getElementById("inp-holeshape").value = meta.status.reward_config.hole_shaping ?? 0;
    document.getElementById("inp-gamma").value = meta.status.hyperparams.gamma;
    document.getElementById("inp-epsdecay").value = meta.status.hyperparams.eps_decay_steps;
    updateSliderLabels();
  }
  renderCheckpoints(meta.checkpoints || []);
  connectTrainWS();
}

bootstrap();
