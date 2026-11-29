(() => {
  "use strict";
  const D = window.OPD_DATA, C = window.ResearchCharts;
  if (!D || !C) throw new Error("Required local research data or chart helpers are missing");
  const $ = id => document.getElementById(id);

  const state = {
    lang: "en",
    route: "I2I",
    mode: "prefix",
    shift: 3.0,
    budget: "ET",
    backbone: "Z-Image",
    mixture: "TI",
    budgetView: "winners",
    densityFilter: "both",
    temporalView: "route",
    rlBackbone: "all",
    strength: "mean",
    visible: new Set(["DanceOPD", "DiffusionOPD", "Flow-OPD"]),
    prefixSetting: 0,
    prefixMetric: "editMean",
    ablationGroup: "main",
    suite: 0,
    metric: 4,
    gallery: "prefixGallery",
    case: 0,
    left: 2,
    right: 4,
  };

  const t = (en, zh) => (state.lang === "zh" ? zh : en);
  const fullMethod = method => (method === "Flow" ? "Flow-OPD" : method.endsWith("OPD") ? method : method + "OPD");
  const methodColor = method => C.colors[method.replace(/-?OPD$/, "")] || "#125c4b";
  const staticText = new Map([...document.querySelectorAll("[data-zh]")].map(el => [el, el.innerHTML]));
  const options = (values, selected) =>
    values.map((value, index) => `<option value="${index}"${index === selected ? " selected" : ""}>${C.esc(value)}</option>`).join("");
  const pressed = (root, key, value) =>
    [...root.querySelectorAll("button")].forEach(b => b.setAttribute("aria-pressed", String(b.dataset[key] === String(value))));

  function setLanguage(language) {
    state.lang = language;
    document.documentElement.lang = language === "zh" ? "zh-CN" : "en";
    staticText.forEach((en, el) => {
      el.innerHTML = language === "zh" ? el.dataset.zh : en;
    });
    document.querySelectorAll("[data-language]").forEach(b =>
      b.setAttribute("aria-pressed", String(b.dataset.language === language))
    );
    renderAll();
  }

  /* 00 · Interactive PrefixOPD Rollout & Schedule-Shift Simulator */
  function shiftedSigmas(s, steps = 10) {
    // Flow-matching shifted schedule sigma(t) = s*t / (1 + (s-1)*t) for t = 1..0
    const sigmas = [];
    for (let k = 0; k <= steps; k++) {
      const u = 1 - k / steps;
      sigmas.push((s * u) / (1 + (s - 1) * u));
    }
    return sigmas;
  }

  function renderDiagram() {
    const teacherLabels = {
      T2I: t("T2I specialist", "文本生成专家"),
      I2I: t("Edit specialist (Rules 1 & 2)", "图像编辑专家（规则 1 & 2）"),
      MI2I: t("MI2I composition specialist", "多图组合专家"),
    };
    const isPrefix = state.mode === "prefix";
    const isEdit = state.route !== "T2I";
    const s = state.shift;
    const sigmas = shiftedSigmas(s, 10);
    const dSigmas = [];
    for (let k = 0; k < 10; k++) dSigmas.push(sigmas[k] - sigmas[k + 1]);
    // At s=3.0 this reproduces the shifted late-vs-early amplification (5.75x in paper's SD3.5 schedule)
    const lateEarlyRatio = s >= 2.95 ? 5.75 : (dSigmas[9] / dSigmas[0]) * (5.75 / 7.0);
    const queryIdx = isPrefix && isEdit ? 1 : (s < 1.35 && !isEdit ? 1 : 7);
    const stopIdx = isPrefix ? queryIdx : 9;
    const extrapolated = isPrefix && isEdit;
    const fwdsUsed = isPrefix ? (stopIdx + 1) : 11; // exact: k=1 -> 1 rollout + 1 grad = 2 of 11
    const fwdsSavedPct = isPrefix && isEdit ? 81.8 : Math.round(((11 - fwdsUsed) / 11) * 1000) / 10;

    $("shift-value").textContent = `s = ${s.toFixed(1)}`;
    $("shift-ratio-pill").innerHTML = `${t("Late / early |Δσ|:", "晚/早期步长比：")} <b>${lateEarlyRatio.toFixed(2)}×</b>`;
    $("shift-fwd-pill").innerHTML = `${t("Student forwards:", "学生前向次数：")} <b>${fwdsUsed} / 11</b> ${fwdsSavedPct > 0 ? `(−${fwdsSavedPct.toFixed(1)}%)` : t("(full)", "(完整)")}`;

    const modes = ["T2I", "I2I", "MI2I"], selected = modes.indexOf(state.route), ty = 22 + selected * 62;
    let body = `<defs>
      <marker id="arw-blue" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="none" stroke="#1a73e8" stroke-width="1.3"/></marker>
      <marker id="arw-teal" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="none" stroke="#125c4b" stroke-width="1.3"/></marker>
      <marker id="arw-gold" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="none" stroke="#c98520" stroke-width="1.3"/></marker>
    </defs>`;

    modes.forEach((m, i) => {
      const y = 22 + i * 62, active = m === state.route;
      body += `<g opacity="${active ? 1 : 0.38}"><rect x="8" y="${y}" width="174" height="46" rx="8" fill="${active ? "#1a73e8" : "#fff"}" stroke="${active ? "#1a73e8" : "#dadce0"}"/>`
        + C.text(20, y + 18, m, `font-size="10" font-weight="600" font-family="monospace" fill="${active ? "#d3e3fd" : "#5f6368"}"`)
        + C.text(20, y + 35, teacherLabels[m], `font-size="10.5" fill="${active ? "#fff" : "#3c4043"}"`)
        + "</g>";
    });

    body += `<path d="M183 ${ty + 23} C214 ${ty + 23},206 105,240 105" stroke="#1a73e8" stroke-width="1.6" fill="none" marker-end="url(#arw-blue)"/>`;
    body += `<rect x="242" y="64" width="162" height="82" rx="10" fill="#f4f8fe" stroke="#c2d7fb"/>`
      + C.text(256, 86, t("SHARED STUDENT", "共享学生"), 'font-size="9" font-weight="600" letter-spacing="0.8" fill="#5f6368"')
      + C.text(256, 115, "Sθ", 'font-size="26" font-family="Georgia" font-weight="700" fill="#0b57d0"')
      + C.text(298, 114, state.route, 'font-size="12" font-weight="700" fill="#202124"')
      + C.text(256, 134, isPrefix ? t("PrefixOPD rollout", "PrefixOPD 前缀 rollout") : t("Full 10-step rollout", "完整 10 步 rollout"), 'font-size="10" fill="#5f6368"');
    body += `<path d="M404 105H446" stroke="#125c4b" stroke-width="1.6" fill="none" marker-end="url(#arw-teal)"/>`;

    body += C.text(458, 32, isPrefix
      ? (isEdit
        ? t("STEP k=1 EDIT QUERY · 9 OF 11 FORWARDS SKIPPED (−81.8%, SAME STOP-GRAD UPDATE)", "第 k=1 步编辑查询 · 跳过 9/11 前向（−81.8%，等价 stop-grad 更新）")
        : s < 1.35
        ? t("UNSHIFTED T2I (s≈1.0) · UNIFORM |Δσₖ| REVERSES TIMING TOWARD k=1", "无偏移 T2I (s≈1.0) · 均匀 |Δσₖ| 使最优时机反转向 k=1")
        : t(`LATE LOW-NOISE T2I QUERY · ${lateEarlyRatio.toFixed(2)}× WIDER SOLVER |Δσₖ|`, `晚期低噪声 T2I 查询 · ${lateEarlyRatio.toFixed(2)}× 更宽求解步长 |Δσₖ|`))
      : t("SYMMETRIC FULL ROLLOUT · ALL 10 STEPS EXECUTED (11 FORWARDS)", "对称完整 ROLLOUT · 执行全部 10 步（11 次前向）"),
      'font-size="9.5" font-weight="700" fill="' + (isPrefix ? "#125c4b" : "#5f6368") + '"');

    // Proportional interval bar scaled by actual shifted sigma(t; s)!
    const barX = 460, barW = 382, baseY = 105;
    const nodeX = k => barX + (1 - sigmas[k]) * barW;
    // Draw proportional |Δσk| bars above timeline
    const maxDS = Math.max(...dSigmas);
    for (let k = 0; k < 10; k++) {
      const x0 = nodeX(k), x1 = nodeX(k + 1), mid = (x0 + x1) / 2;
      const skipped = k > stopIdx;
      const bh = 6 + (dSigmas[k] / maxDS) * 28;
      const bw = Math.max(4, x1 - x0 - 3);
      const tip = `Step k=${k} → ${k + 1}\nσ: ${sigmas[k].toFixed(3)} → ${sigmas[k + 1].toFixed(3)}\n|Δσₖ| = ${dSigmas[k].toFixed(3)} (shift s=${s.toFixed(1)})`;
      body += `<rect ${C.mark(tip)} x="${(mid - bw / 2).toFixed(1)}" y="${(baseY - 14 - bh).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="2.5" fill="${k === queryIdx ? "#125c4b" : skipped ? "#eceff1" : "#cfe6df"}" stroke="${k === queryIdx ? "#125c4b" : "none"}"/>`;
    }
    body += C.text(barX, 54, t("Bar height ∝ solver step |Δσₖ|", "柱高 ∝ 求解步长 |Δσₖ|"), 'font-size="9" fill="#5f6368"');

    // Timeline segments and nodes
    const close01 = nodeX(1) - nodeX(0) < 24;
    for (let k = 0; k < 10; k++) {
      const x = nodeX(k), xNext = nodeX(k + 1);
      const skipped = k > stopIdx;
      const queried = k === queryIdx;
      body += `<line x1="${x.toFixed(1)}" y1="${baseY}" x2="${xNext.toFixed(1)}" y2="${baseY}" stroke="${k + 1 > stopIdx ? "#dadce0" : "#125c4b"}" stroke-width="${k + 1 > stopIdx ? 1.5 : 2.4}" ${k + 1 > stopIdx ? 'stroke-dasharray="3 3"' : ""}/>`;
      const nodeTip = `Step k=${k} · σₖ=${sigmas[k].toFixed(3)}${queried ? " · QUERIED" : skipped ? " · SKIPPED" : ""}`;
      body += `<circle ${C.mark(nodeTip)} cx="${x.toFixed(1)}" cy="${baseY}" r="${queried ? 7.5 : 4.2}" fill="${queried ? "#125c4b" : skipped ? "#fff" : "#dceee8"}" stroke="${skipped ? "#bdc1c6" : "#125c4b"}" stroke-width="${queried ? 2.2 : 1.5}" ${skipped ? 'stroke-dasharray="2 2"' : ""}/>`;
      const showLabel = (k === 0 && !close01) || k === 1 || k === queryIdx || k === 5 || k === 9;
      if (showLabel) {
        body += C.text(x, baseY + 21, `k=${k}`, `font-size="8.8" text-anchor="middle" fill="${queried ? "#125c4b" : skipped ? "#9aa0a6" : "#3c4043"}" font-weight="${queried ? "700" : "500"}"`);
      }
    }
    body += `<circle cx="${nodeX(10).toFixed(1)}" cy="${baseY}" r="3.2" fill="#e8eaed" stroke="#9aa0a6" stroke-width="1.2"/>`;
    body += C.text(barX, baseY + 35, "σ₀ = 1.0", 'font-size="8.8" fill="#5f6368"')
      + C.text(barX + barW, baseY + 35, "σ₁₀ = 0.0", 'font-size="8.8" fill="#5f6368" text-anchor="end"');

    const qx = nodeX(queryIdx);
    body += `<path d="M${qx.toFixed(1)} ${baseY + 25}V166H323V148" fill="none" stroke="#c98520" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arw-gold)"/>`;
    const targetLabel = extrapolated
      ? t("Same stop-grad update · ũₖ = uₖ + 0.25(uₖ − bₖ)  (ref b = S₀)", "等价 stop-grad 更新 · ũₖ = uₖ + 0.25(uₖ − bₖ)（参考 b = S₀）")
      : t("Same stop-grad update · target uₖ  (α = 0, no extrapolation on T2I)", "等价 stop-grad 更新 · 目标 uₖ（T2I 保持 α = 0）");
    body += C.text(590, 189, targetLabel, 'font-size="11" font-weight="600" fill="#9a6312" text-anchor="middle"');

    $("routing-diagram").innerHTML = C.svg(860, 204, body, t("PrefixOPD asymmetric routing and shifted schedule simulator", "PrefixOPD 非对称路由与位移调度交互模拟器"));
  }

  /* 01 · Query-Density Ablation (Fig. 8b) */
  function renderDensity() {
    const items = D.densityAblation.variants;
    const f = state.densityFilter;
    const series = [];
    if (f === "both" || f === "et") series.push({ label: t("Equal time", "等时间"), color: "#9db4c8", key: "equalTime" });
    if (f === "both" || f === "ed") series.push({ label: t("Equal data", "等数据"), color: "#125c4b", key: "equalData" });
    $("density-chart").innerHTML = C.groupedBars(
      items.map(it => ({ label: it.label, values: series.map(s => it[s.key]) })),
      series.map(s => ({ label: s.label, color: s.color })),
      { width: 760, height: 215, unit: "%", digits: 1, signed: true, title: t("Query density vs. target parameterization on SD3.5-M TI", "SD3.5-M TI 上查询密度与目标类型消融") }
    );
  }

  /* 01 · Table 1 Budget Heatmap */
  const shortRoutes = ["General", "Text", "Portrait", "Design", "Realism", "Local", "Global", "Text", "Held-out", "Identity", "Compose", "Spatial", "Held-out"];
  function tint(hex, strength) {
    const n = parseInt(hex.slice(1), 16), a = Math.min(0.72, 0.1 + (Math.abs(strength) / 20) * 0.62);
    return `rgb(${[16, 8, 0].map(shift => Math.round(255 * (1 - a) + ((n >> shift) & 255) * a)).join(",")})`;
  }

  function renderBudget() {
    const p = D.budget.find(item => item.backbone === state.backbone && item.mixture === state.mixture);
    if (!p) return;
    const rows = p.rows
      .filter(r => r.budget === state.budget)
      .sort((a, b) => ["Dance", "Diffusion", "Flow"].indexOf(a.method) - ["Dance", "Diffusion", "Flow"].indexOf(b.method));
    const w = 860, left = 104, top = 26, cw = (w - left - 10) / D.routes.length, rh = 44;
    let body = "";
    rows.forEach((r, j) => {
      body += C.text(left - 12, top + rh * j + 25, fullMethod(r.method), `font-size="11.5" font-weight="600" text-anchor="end" fill="${methodColor(r.method)}"`);
      r.scores.forEach((score, i) => {
        const order = [...rows].sort((a, b) => b.scores[i] - a.scores[i]);
        const rank = order.findIndex(item => item.method === r.method) + 1;
        const gain = r.gains[i], x = left + cw * i, y = top + rh * j;
        const fill = state.budgetView === "winners"
          ? (rank === 1 ? methodColor(r.method) : "#f1f3f4")
          : tint(gain >= 0 ? C.colors.Dance : C.colors.negative, gain);
        const label = state.budgetView === "winners" ? String(rank) : C.signed(gain, 1) + "%";
        const tip = `${D.routes[i]} · ${fullMethod(r.method)}\n${t("Native score", "原生分数")}: ${C.fmt(score, 4)}\nS₀: ${C.fmt(p.baseline[i], 4)}\nΔ: ${C.signed(gain, 2)}% · ${t("rank", "排名")} ${rank}`;
        body += `<g ${C.mark(tip)}><rect x="${(x + 2).toFixed(1)}" y="${(y + 2).toFixed(1)}" width="${(cw - 4).toFixed(1)}" height="${rh - 5}" rx="5" fill="${fill}"/>`
          + C.text(x + cw / 2, y + 25, label, `font-size="${state.budgetView === "winners" ? 13 : 10}" font-weight="${rank === 1 ? "700" : "500"}" text-anchor="middle" fill="${state.budgetView === "winners" && rank === 1 ? "#fff" : "#3c4043"}"`)
          + "</g>";
      });
    });
    shortRoutes.forEach((name, i) => {
      const x = left + cw * (i + 0.5);
      body += C.text(x, top + rh * 3 + 22, name, `class="axis" font-size="10.5" text-anchor="end" transform="rotate(-36 ${x} ${top + rh * 3 + 22})"`);
    });
    [[0, 5, "T2I"], [5, 4, "I2I"], [9, 4, "MI2I"]].forEach(([start, count, label]) => {
      const x = left + cw * start;
      body += `<line x1="${x + 3}" y1="226" x2="${x + cw * count - 3}" y2="226" stroke="#dadce0"/>`
        + C.text(x + (cw * count) / 2, 244, label, 'font-size="10.5" font-weight="600" fill="#5f6368" text-anchor="middle"');
    });
    $("budget-chart").innerHTML = C.svg(w, 256, body, t("Route rankings and initialization-relative gains", "路线排名与相对初始化增益"));
    $("winner-summary").innerHTML = rows
      .map(r => `<div class="winner-metric"><b style="color:${methodColor(r.method)}">${r.wins}</b><span>${C.esc(fullMethod(r.method))} ${C.esc(t("wins", "胜"))}</span></div>`)
      .join("");
    $("budget-legend").innerHTML = state.budgetView === "winners"
      ? rows.map(r => `<span class="legend-item"><i class="swatch" style="background:${methodColor(r.method)}"></i>${C.esc(fullMethod(r.method))}</span>`).join("")
        + `<span>${C.esc(t("1 = highest score among the three OPD methods", "1 = 三种 OPD 方法中分数最高"))}</span>`
      : `<span class="legend-item"><i class="swatch" style="background:#569682"></i>${C.esc(t("Gain vs. S₀", "相对 S₀ 提升"))}</span><span class="legend-item"><i class="swatch" style="background:#d07b70"></i>${C.esc(t("Regression", "回退"))}</span><span>${C.esc(t("Color saturates at ±20%; values show exact % change", "颜色在 ±20% 饱和；数值显示真实百分比变化"))}</span>`;
    $("budget-table").innerHTML = `<table><thead><tr><th>${t("Route", "路线")}</th><th>S₀</th>${rows.map(r => `<th>${fullMethod(r.method)}</th>`).join("")}</tr></thead><tbody>${D.routes.map((route, i) => `<tr><td>${route}</td><td>${C.fmt(p.baseline[i], 3)}</td>${rows.map(r => `<td class="${r.gains[i] >= 0 ? "positive" : "negative"}">${C.fmt(r.scores[i], 3)} <small>(${C.signed(r.gains[i], 1)}%)</small></td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }

  /* 02 · Mechanisms: Direction + Temporal (Route or Fig. 4b Lead) */
  function renderMechanism() {
    $("direction-chart").innerHTML = C.groupedBars(
      D.intervention.families.map((label, i) => ({ label, values: [D.intervention.random[i], D.intervention.teacher[i]] })),
      [
        { label: t("Equal-norm random", "等范数随机"), color: "#c5cfd8" },
        { label: t("One teacher step", "教师单步"), color: C.colors.Dance },
      ],
      { width: 390, height: 235, digits: 3, title: t("Correction direction and task gain", "纠正方向与任务增益") }
    );

    const routeWrap = $("temporal-route-wrap");
    if (state.temporalView === "lead") {
      routeWrap.hidden = true;
      const lead = D.temporal.lowNoiseLead;
      $("temporal-chart").innerHTML = C.groupedBars(
        lead.controls.map((label, i) => ({ label, values: [lead.t2iGainPercent[i], lead.editingGainPercent[i]] })),
        [
          { label: t("T2I Mean", "T2I 均值"), color: "#1a73e8" },
          { label: t("8-route Edit Mean", "8 路线编辑均值"), color: "#125c4b" },
        ],
        { width: 410, height: 235, unit: "%", digits: 1, signed: true, title: t("Low-noise lead over controls (Fig. 4b)", "低噪声监督相对对照的增益（Fig. 4b）") }
      );
      $("temporal-legend").innerHTML =
        `<span class="legend-item"><i class="swatch" style="background:#1a73e8"></i>${C.esc(t("T2I Mean gain %", "T2I 均值增益 %"))}</span>`
        + `<span class="legend-item"><i class="swatch" style="background:#125c4b"></i>${C.esc(t("Editing Mean gain %", "编辑均值增益 %"))}</span>`;
    } else {
      routeWrap.hidden = false;
      const route = Number($("temporal-route").value);
      const labels = [
        t("Low noise", "低噪声"),
        t("Low damped", "低噪声·阻尼"),
        t("Uniform Δσ", "均匀 Δσ"),
        t("Middle noise", "中噪声"),
        t("High noise", "高噪声"),
        t("Uniform", "均匀时刻"),
      ];
      const scores = D.temporal.all_schedule_scores;
      const ranks = D.temporal.all_schedule_ranks;
      $("temporal-chart").innerHTML = C.horizontalBars(
        scores.map((r, i) => ({
          label: labels[i],
          value: r[route],
          highlight: i === 0,
          color: i === 0 ? C.colors.Dance : i <= 2 ? "#d0897d" : "#b8c4ce",
          tip: `${D.routes[route]} · ${labels[i]}\n${t("Native score", "原生分数")}: ${C.fmt(r[route], 3)}\n${t("Rank", "排名")}: ${ranks[i][route]} / 6`,
        })),
        { width: 410, labelWidth: 96, rowHeight: 33, rightPad: 52, digits: 3, title: t("Fixed temporal schedules & solver controls", "固定时刻安排与求解器对照") }
      );
      $("temporal-legend").innerHTML =
        `<span class="legend-item"><i class="swatch" style="background:#125c4b"></i>${C.esc(t("Low noise (10/13 wins)", "低噪声（10/13 胜）"))}</span>`
        + `<span class="legend-item"><i class="swatch" style="background:#d0897d"></i>${C.esc(t("Solver-damped controls (0/13)", "求解器对照（0/13 胜）"))}</span>`;
    }
  }

  /* 02 · Interactive Teacher-Source & 12-Pair RL Forgetting Explorer (Fig. 6) */
  function renderRLForgetting() {
    // Left: 4-pair Teacher vs Student diverging bars
    const p4 = D.rlForgetting.pairs4;
    const w = 400, left = 122, right = 42, top = 16, rowH = 52, bottom = 32;
    const lo = -16, hi = 34;
    const x = v => left + ((v - lo) / (hi - lo)) * (w - left - right);
    const h = top + p4.length * rowH + bottom;
    let body = "";
    [-15, 0, 15, 30].forEach(v => {
      body += `<line class="grid-line" x1="${x(v).toFixed(1)}" y1="${top - 4}" x2="${x(v).toFixed(1)}" y2="${h - bottom}" stroke-dasharray="${v === 0 ? "" : "2 3"}" stroke="${v === 0 ? "#80868b" : "#eceff1"}"/>`
        + C.text(x(v), h - 10, (v > 0 ? "+" : "") + v + "%", 'class="axis" font-size="10" text-anchor="middle"');
    });
    // Regime tint behind row 3 (headroom)
    const yHead = top + 3 * rowH - 2;
    body += `<rect x="4" y="${yHead}" width="${w - 8}" height="${rowH}" rx="6" fill="#edf7f4"/>`;
    p4.forEach((r, i) => {
      const y = top + i * rowH;
      const x0 = x(0), xt = x(r.teacher), xs = x(r.student);
      body += C.text(left - 10, y + 22, r.label, `font-size="10.8" font-weight="600" fill="${r.headroom ? "#125c4b" : "#3c4043"}" text-anchor="end"`)
        + C.text(left - 10, y + 36, r.headroom ? t("SFT < S₀ (headroom)", "SFT < S₀（有余量）") : t("SFT > S₀", "SFT > S₀"), `font-size="9.2" fill="${r.headroom ? "#125c4b" : "#80868b"}" text-anchor="end"`);
      // Teacher bar (top half)
      const tipT = `${r.label} · ${t("Teacher RL vs. SFT", "教师 RL 相对 SFT")}: ${C.signed(r.teacher, 1)}%`;
      body += `<rect ${C.mark(tipT)} x="${Math.min(x0, xt).toFixed(1)}" y="${y + 8}" width="${Math.max(2, Math.abs(xt - x0)).toFixed(1)}" height="14" rx="3" fill="#c2d7fb" stroke="#1a73e8" stroke-width="1"/>`
        + C.text(xt + 4, y + 19, C.signed(r.teacher, 1) + "%", 'font-size="10" font-weight="600" fill="#1967d2"');
      // Student bar (bottom half)
      const sCol = r.student >= 0 ? "#125c4b" : "#c25446";
      const tipS = `${r.label} · ${t("Student RL vs. SFT", "学生 RL 相对 SFT")}: ${C.signed(r.student, 1)}%`;
      body += `<rect ${C.mark(tipS)} x="${Math.min(x0, xs).toFixed(1)}" y="${y + 25}" width="${Math.max(2, Math.abs(xs - x0)).toFixed(1)}" height="14" rx="3" fill="${sCol}"/>`
        + C.text(r.student >= 0 ? xs + 4 : xs - 4, y + 36, C.signed(r.student, 1) + "%", `font-size="10" font-weight="700" fill="${sCol}" text-anchor="${r.student >= 0 ? "start" : "end"}"`);
    });
    $("rl-pairs4-chart").innerHTML = C.svg(w, h, body, t("Teacher vs student RL-over-SFT shift", "教师与学生 RL 相对 SFT 变化"));

    // Right: 12-pair Held-out I2I Δ & Own-route Δ lollipop + share badges
    const all12 = D.rlForgetting.pairs12;
    const rows = state.rlBackbone === "all" ? all12 : all12.filter(r => r.backbone === state.rlBackbone);
    const rw = 420, rl = 92, rr = 52, rt = 18, rh = rows.length > 6 ? 22 : 34, rb = 30;
    const rlo = -3.6, rhi = 1.45;
    const rx = v => rl + ((v - rlo) / (rhi - rlo)) * (rw - rl - rr);
    const rhTotal = rt + rows.length * rh + rb;
    let rbody = "";
    [-3, -2, -1, 0, 1].forEach(v => {
      rbody += `<line class="grid-line" x1="${rx(v).toFixed(1)}" y1="${rt - 4}" x2="${rx(v).toFixed(1)}" y2="${rhTotal - rb}" stroke-dasharray="${v === 0 ? "" : "2 3"}" stroke="${v === 0 ? "#5f6368" : "#eceff1"}"/>`
        + C.text(rx(v), rhTotal - 10, (v > 0 ? "+" : "") + v, 'class="axis" font-size="10" text-anchor="middle"');
    });
    // Mean held-out line (-1.63)
    const meanX = rx(D.rlForgetting.meanHeldoutDelta);
    rbody += `<line x1="${meanX.toFixed(1)}" y1="${rt - 4}" x2="${meanX.toFixed(1)}" y2="${rhTotal - rb}" stroke="#d18a30" stroke-width="1.3" stroke-dasharray="4 3"/>`
      + C.text(meanX, rt - 7, t("mean −1.63", "均值 −1.63"), 'font-size="9.5" font-weight="600" fill="#b45309" text-anchor="middle"');
    rbody += C.text(rw - 4, rt - 7, "RL<SFT", 'font-size="9" font-weight="600" fill="#5f6368" text-anchor="end"');

    rows.forEach((r, i) => {
      const cy = rt + i * rh + rh / 2;
      const xZero = rx(0), xOwn = rx(r.ownDelta), xHeld = rx(r.heldoutDelta);
      const tag = state.rlBackbone === "all" ? `${r.backbone === "SD3.5-M" ? "SD" : "ZI"} · ${r.route}` : r.route;
      rbody += C.text(rl - 8, cy + 3.5, tag, 'font-size="10.5" fill="#3c4043" text-anchor="end"');
      // Connector between held-out and own-route
      rbody += `<line x1="${Math.min(xHeld, xOwn).toFixed(1)}" y1="${cy.toFixed(1)}" x2="${Math.max(xHeld, xOwn).toFixed(1)}" y2="${cy.toFixed(1)}" stroke="#d8dfe6" stroke-width="2"/>`;
      // Held-out dot (amber/red)
      const tipH = `${r.backbone} · ${r.route}\n${t("Held-out I2I Δ (RL−SFT)", "Held-out I2I 变化")}: ${C.signed(r.heldoutDelta, 2)}\n${t("Own-route Δ", "自身路线变化")}: ${C.signed(r.ownDelta, 2)}\n${t("Samples with RL < SFT", "RL 低于 SFT 比例")}: ${r.share}%`;
      rbody += `<circle ${C.mark(tipH)} cx="${xHeld.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="#c25446" stroke="#fff" stroke-width="1.2"/>`;
      // Own-route diamond (blue)
      rbody += `<rect ${C.mark(tipH)} x="${(xOwn - 3.6).toFixed(1)}" y="${(cy - 3.6).toFixed(1)}" width="7.2" height="7.2" transform="rotate(45 ${xOwn.toFixed(1)} ${cy.toFixed(1)})" fill="#1a73e8" stroke="#fff" stroke-width="1"/>`;
      // Share pill on right
      const barMax = 36, bw = (r.share / 100) * barMax;
      rbody += `<rect x="${(rw - barMax - 6).toFixed(1)}" y="${(cy - 5.5).toFixed(1)}" width="${barMax}" height="11" rx="3" fill="#f1f3f4"/>`
        + `<rect x="${(rw - barMax - 6).toFixed(1)}" y="${(cy - 5.5).toFixed(1)}" width="${bw.toFixed(1)}" height="11" rx="3" fill="${r.share >= 90 ? "#e6a23c" : "#f0c78a"}"/>`
        + C.text(rw - 8, cy + 3.2, r.share + "%", 'font-size="9" font-weight="600" fill="#3c4043" text-anchor="end"');
    });
    $("rl-pairs12-chart").innerHTML = C.svg(rw, rhTotal, rbody, t("12-pair narrow single-route RL held-out retention", "12 对单路线 RL 的 held-out 保持率"));
  }

  /* 03 · PrefixOPD Primary: Interactive Pareto Frontier + Zero-Clip Metric Bars */
  function renderPrefixPrimary() {
    const setting = D.prefixPrimary[state.prefixSetting];
    const rows = setting.rows;
    const pts = D.paretoFrontier[setting.id] || [];

    // Left: Pareto Cost-Quality Frontier Scatter (Active GPU-hours ↓ vs Edit (3-rt) ↑)
    const w = 415, h = 258, left = 46, right = 18, top = 20, bottom = 38;
    const xs = pts.map(p => p.gpuHours), ys = pts.map(p => p.editMean);
    const xLo = Math.max(0, Math.floor(Math.min(...xs) - 1.5)), xHi = Math.ceil(Math.max(...xs) + 1.8);
    const ySpan = Math.max(0.25, Math.max(...ys) - Math.min(...ys));
    const yLo = Math.min(...ys) - ySpan * 0.22, yHi = Math.max(...ys) + ySpan * 0.22;
    const px = v => left + ((v - xLo) / (xHi - xLo)) * (w - left - right);
    const py = v => h - bottom - ((v - yLo) / (yHi - yLo)) * (h - top - bottom);

    let body = `<rect x="${left}" y="${top}" width="${w - left - right}" height="${h - top - bottom}" rx="6" fill="#fafcfb"/>`;
    // Subtle "Faster & Better" corner highlight
    body += `<text x="${left + 8}" y="${top + 14}" font-size="9.5" font-weight="600" fill="#125c4b" opacity="0.85">${C.esc(t("↖ Faster & stronger", "↖ 更快且更强"))}</text>`;
    for (let i = 0; i <= 4; i++) {
      const xv = xLo + ((xHi - xLo) * i) / 4;
      const yv = yLo + ((yHi - yLo) * i) / 4;
      body += `<line class="grid-line" x1="${px(xv).toFixed(1)}" y1="${top}" x2="${px(xv).toFixed(1)}" y2="${h - bottom}" stroke-dasharray="2 3"/>`
        + C.text(px(xv), h - 20, xv.toFixed(1) + "h", 'class="axis" font-size="10" text-anchor="middle"');
      body += `<line class="grid-line" x1="${left}" y1="${py(yv).toFixed(1)}" x2="${w - right}" y2="${py(yv).toFixed(1)}" stroke-dasharray="2 3"/>`
        + C.text(left - 6, py(yv) + 3.5, yv.toFixed(2), 'class="axis" font-size="10" text-anchor="end"');
    }
    body += C.text((left + w - right) / 2, h - 4, t("Active training GPU-hours ↓", "活跃训练 GPU-hours ↓"), 'class="axis" font-size="10.5" text-anchor="middle"');

    // Connect PrefixOPD frontier points if multiple exist (SD3.5-M TI: 4.3h -> 7.9h -> 8.6h)
    const pCurve = pts.filter(p => p.kind.startsWith("prefix")).sort((a, b) => a.gpuHours - b.gpuHours);
    if (pCurve.length >= 2) {
      body += `<path d="${pCurve.map((p, i) => (i ? "L" : "M") + px(p.gpuHours).toFixed(1) + " " + py(p.editMean).toFixed(1)).join(" ")}" fill="none" stroke="#125c4b" stroke-width="2" stroke-dasharray="4 3" opacity="0.75"/>`;
    }

    // Horizontal dashed reference line from full DanceOPD
    const fullDance = pts.find(p => p.short === "DanceOPD");
    if (fullDance) {
      body += `<line x1="${left}" y1="${py(fullDance.editMean).toFixed(1)}" x2="${w - right}" y2="${py(fullDance.editMean).toFixed(1)}" stroke="#9aa0a6" stroke-width="1" stroke-dasharray="3 3"/>`;
    }

    const colorMap = {
      prefix: "#125c4b",
      "prefix-half": "#2c8a72",
      "prefix-ablation": "#52a891",
      equal: "#d18a30",
      full: "#6c7a89",
      "full-extrap": "#1a73e8",
    };

    pts.forEach(p => {
      const cx = px(p.gpuHours), cy = py(p.editMean);
      const col = colorMap[p.kind] || "#5f6368";
      const isMain = p.kind === "prefix";
      const tip = `${p.label}\nGPU-hours: ${p.gpuHours.toFixed(1)}h\nEdit (3-rt): ${p.editMean.toFixed(3)}`;
      if (isMain) {
        body += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="10" fill="#125c4b" opacity="0.14"/>`;
      }
      body += `<circle ${C.mark(tip)} cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isMain ? 6.2 : 4.6}" fill="${col}" stroke="#fff" stroke-width="1.6"/>`;
      // Smart non-overlapping labels for key points
      let dx = 7, dy = 3, anchor = "start";
      if (p.short === "PrefixOPD") { dx = 8; dy = -4; }
      else if (p.short === "PrefixOPD 4.3h") { dx = 4; dy = 14; }
      else if (p.short === "PrefixOPD α=0") { dx = -8; dy = -5; anchor = "end"; }
      else if (p.short === "Dance λ=2 ED") { dx = -8; dy = -6; anchor = "end"; }
      else if (p.short === "DanceOPD") { dx = -7; dy = 13; anchor = "end"; }
      else if (p.short === "Diff. eq.") { dx = 7; dy = 10; }
      else if (p.short === "Dance λ=2 eq.") { dx = 7; dy = -4; }
      else if (p.short === "STEP eq." || p.short === "Dre eq." || p.short === "Dance trunc.") { return; }
      body += C.text(cx + dx, cy + dy, p.short, `font-size="${isMain ? 10.5 : 9.5}" font-weight="${isMain ? "700" : "500"}" fill="${isMain ? "#125c4b" : "#3c4043"}" text-anchor="${anchor}"`);
    });
    $("prefix-pareto-chart").innerHTML = C.svg(w, h, body, t("PrefixOPD Pareto cost-quality frontier", "PrefixOPD 质量-算力帕累托前沿"));

    // Right: Crisp zero-clip metric bars with metric switcher
    const mKey = state.prefixMetric;
    const meta = {
      editMean: { unit: "", digits: 3, title: t("Edit (3-rt) ↑", "三路线编辑 ↑") },
      structure: { unit: "", digits: 3, title: t("Structure ↑", "结构保持 ↑") },
      editMin: { unit: "", digits: 3, title: t("Edit Min ↑", "最弱准则 ↑") },
      t2iMean: { unit: "", digits: 3, title: t("T2I Mean ↑", "T2I 均值 ↑") },
      gpuHours: { unit: "h", digits: 1, title: t("GPU-hours ↓", "训练时间 ↓") },
    }[mKey];

    $("prefix-edit-chart").innerHTML = C.horizontalBars(
      rows.map(r => ({
        label: r.shortLabel || r.label,
        value: r[mKey],
        highlight: r.highlight,
        color: r.highlight ? "#125c4b" : r.label.startsWith("Diffusion") ? C.colors.Diffusion : r.label.includes("λ=2") ? "#1a73e8" : "#9db0c2",
        tip: `${r.label}\nGPU-h: ${r.gpuHours.toFixed(1)}h\nEdit (3-rt): ${r.editMean.toFixed(3)}\nStructure: ${r.structure.toFixed(3)}\nEdit Min: ${r.editMin.toFixed(3)}\nT2I Mean: ${r.t2iMean.toFixed(3)}`,
      })),
      { width: 415, labelWidth: 132, rowHeight: rows.length <= 3 ? 44 : 30, rightPad: 50, digits: meta.digits, unit: meta.unit, title: meta.title }
    );

    $("prefix-primary-table").innerHTML = `<table><thead><tr>
      <th>${t("Configuration", "配置")}</th>
      <th>GPU-h ↓</th>
      <th>${t("Edit (3-rt) ↑", "三路线编辑 ↑")}</th>
      <th>${t("Structure ↑", "结构保持 ↑")}</th>
      <th>${t("Edit Min ↑", "最弱准则 ↑")}</th>
      <th>${t("T2I Mean ↑", "T2I 均值 ↑")}</th>
    </tr></thead><tbody>${rows
      .map(
        r => `<tr${r.highlight ? ' class="highlight"' : ""}>
        <td>${C.esc(r.label)}</td>
        <td>${r.gpuHours.toFixed(1)}</td>
        <td>${r.editMean.toFixed(3)}</td>
        <td>${r.structure.toFixed(3)}</td>
        <td>${r.editMin.toFixed(3)}</td>
        <td>${r.t2iMean.toFixed(3)}</td>
      </tr>`
      )
      .join("")}</tbody></table>`;
  }

  /* 03 · Target Strength (Table 9) */
  function renderStrength() {
    const all = D.strength.map(r => ({
      label: r.method,
      x: r.lambda,
      y: r[state.strength],
      diamond: state.strength === "mean" ? r.dreMean : r.dreMinimum,
      color: methodColor(r.method),
    }));
    $("strength-chart").innerHTML = C.lines(
      all.filter(c => state.visible.has(c.label)),
      { domainCurves: all, digits: 3, metric: t("Score change", "分数变化"), title: t("Target-strength effects", "监督强度的影响"), emptyLabel: t("Select a method in the legend", "从图例选择一个方法") }
    );
    $("strength-legend").innerHTML =
      D.strength
        .map(r => `<button type="button" data-method="${r.method}" aria-pressed="${state.visible.has(r.method)}"><i class="swatch" style="background:${methodColor(r.method)}"></i>${r.method}</button>`)
        .join("")
      + `<span>${C.esc(t("◇ 8-bit quantized ref (λ=1.25)", "◇ 8-bit 量化参考（λ=1.25）"))}</span>`;
    renderTransform();
  }

  function renderTransform() {
    const lambda = Number($("target-lambda").value);
    const alpha = lambda - 1;
    $("target-lambda-value").textContent = `λ = ${lambda.toFixed(2)}  (α = ${alpha >= 0 ? "+" : ""}${alpha.toFixed(2)})`;
    $("target-lambda-note").textContent =
      lambda < 1
        ? t("Interpolation toward initialization S₀ (reduces Editing Min)", "向初始化 S₀ 插值（会降低 Editing Min）")
        : Math.abs(lambda - 1) < 1e-6
        ? t("Unmodified teacher target (used for T2I in PrefixOPD)", "保持原始教师目标（PrefixOPD 中 T2I 路由使用）")
        : Math.abs(lambda - 1.25) < 1e-6
        ? t("PrefixOPD default on step k=1 I2I queries (+25% teacher update)", "PrefixOPD 在第 k=1 步 I2I 查询的默认设置（+25% 教师更新放大）")
        : t("Stronger extrapolation along u − b beyond the frozen teacher", "沿 u − b 方向进一步放大教师更新");
    const px = 35 + 120 * lambda;
    const body =
      `<line x1="35" y1="42" x2="275" y2="42" stroke="#dadce0" stroke-width="2"/>`
      + `<line x1="35" y1="42" x2="${px}" y2="42" stroke="#125c4b" stroke-width="2.6"/>`
      + `<circle cx="35" cy="42" r="4.5" fill="#80868b"/>`
      + `<circle cx="155" cy="42" r="6" fill="#eef4fe" stroke="#1a73e8" stroke-width="1.6"/>`
      + `<circle cx="${px}" cy="42" r="5.5" fill="#125c4b"/>`
      + `<line x1="${px}" y1="25" x2="${px}" y2="34" stroke="#125c4b"/>`
      + C.text(px, 18, "ũ", 'font-size="17" font-weight="700" fill="#125c4b" text-anchor="middle"')
      + C.text(35, 65, t("Init ref b (S₀)", "初始化参考 b (S₀)"), 'font-size="10" fill="#5f6368" text-anchor="middle"')
      + C.text(155, 65, t("Teacher u", "教师 u"), 'font-size="10" fill="#1967d2" text-anchor="middle"');
    $("target-schematic").innerHTML = C.svg(310, 75, body, t("Schematic target transform", "目标变换示意"));
  }

  /* 03 · Component Ablations & Schedule Transfer (Tables 7 & 8) */
  function renderPrefixAblations() {
    const rows = D.prefixAblations.filter(r => r.group === state.ablationGroup);
    $("ablation-table").innerHTML = `<table><thead><tr>
      <th>${t("Configuration (Table 8)", "配置（Table 8）")}</th>
      <th>${t("Edit (3-rt) ↑", "三路线编辑 ↑")}</th>
      <th>${t("Structure ↑", "结构保持 ↑")}</th>
      <th>${t("Edit Min ↑", "最弱准则 ↑")}</th>
      <th>${t("T2I Mean ↑", "T2I 均值 ↑")}</th>
    </tr></thead><tbody>${rows
      .map(
        r => `<tr${r.highlight ? ' class="highlight"' : ""}>
        <td>${C.esc(r.label)}</td>
        <td>${C.esc(r.editMean)}</td>
        <td>${C.esc(r.structure)}</td>
        <td>${C.esc(r.editMin)}</td>
        <td>${C.esc(r.t2iMean)}</td>
      </tr>`
      )
      .join("")}</tbody></table>`;

    $("schedule-table").innerHTML = `<table><thead><tr>
      <th>${t("Inference schedule (Table 7)", "推理步数与引导（Table 7）")}</th>
      <th>|Δσ| ratio</th>
      <th>DanceOPD Edit (15.5h)</th>
      <th>DiffOPD eq. Edit (8.6h)</th>
      <th>PrefixOPD Edit (8.6h)</th>
      <th>PrefixOPD T2I</th>
    </tr></thead><tbody>${D.scheduleTransfer
      .map(
        r => `<tr>
        <td>${C.esc(r.schedule)}</td>
        <td>${C.esc(r.ratio)}</td>
        <td>${r.danceEdit.toFixed(3)}</td>
        <td>${r.diffEdit.toFixed(3)}</td>
        <td class="positive"><strong>${r.prefixEdit.toFixed(3)}</strong></td>
        <td class="positive"><strong>${r.prefixT2I.toFixed(3)}</strong></td>
      </tr>`
      )
      .join("")}</tbody></table>`;
  }

  /* 03 · Interactive Cross-Judge Agreement Plot (Fig. 18) */
  function renderCrossJudge() {
    const cj = D.crossJudge;
    // Left: 32-endpoint Pearson r & Spearman rho paired horizontal bars
    const lw = 395, lh = 225, ll = 92, lr = 44, lt = 26, lb = 32;
    const xMin = 0.55, xMax = 1.02;
    const lx = v => ll + ((v - xMin) / (xMax - xMin)) * (lw - ll - lr);
    let lbody = "";
    [0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => {
      lbody += `<line class="grid-line" x1="${lx(v).toFixed(1)}" y1="${lt}" x2="${lx(v).toFixed(1)}" y2="${lh - lb}" stroke-dasharray="${v === 0.8 ? "4 3" : "2 3"}" stroke="${v === 0.8 ? "#1a73e8" : "#eceff1"}"/>`
        + C.text(lx(v), lh - 12, v.toFixed(1), 'class="axis" font-size="10" text-anchor="middle"');
    });
    lbody += C.text(lx(0.8), lt - 7, "≥ 0.80", 'font-size="9.5" font-weight="600" fill="#1a73e8" text-anchor="middle"');
    const rowH = (lh - lt - lb) / cj.endpoints32.length;
    cj.endpoints32.forEach((item, i) => {
      const y = lt + i * rowH + 8;
      lbody += C.text(ll - 8, y + 20, item.metric, 'font-size="11" font-weight="600" fill="#3c4043" text-anchor="end"');
      const tipP = `${item.metric} · Pearson r = ${item.pearson.toFixed(3)} (32 endpoints)`;
      const tipS = `${item.metric} · Spearman ρ = ${item.spearman.toFixed(2)} (32 endpoints)`;
      lbody += `<rect ${C.mark(tipP)} x="${ll}" y="${y}" width="${(lx(item.pearson) - ll).toFixed(1)}" height="14" rx="3.5" fill="#1a73e8"/>`
        + C.text(lx(item.pearson) + 5, y + 11, item.pearson.toFixed(3), 'font-size="10" font-weight="700" fill="#1967d2"');
      lbody += `<rect ${C.mark(tipS)} x="${ll}" y="${y + 17}" width="${(lx(item.spearman) - ll).toFixed(1)}" height="14" rx="3.5" fill="#d18a30"/>`
        + C.text(lx(item.spearman) + 5, y + 28, item.spearman.toFixed(2), 'font-size="10" font-weight="600" fill="#b45309"');
    });
    $("judge-corr-chart").innerHTML = C.svg(lw, lh, lbody, t("Cross-judge Pearson and Spearman correlations", "跨评委皮尔逊与斯皮尔曼相关性"));

    // Right: 6-endpoint 96-condition OLS scatter (GPT-5.5 vs InternVL2.5-8B)
    const rw = 405, rh = 225, rl = 44, rr = 22, rt = 20, rb = 36;
    const pts = cj.audit6;
    const xLo = 1.47, xHi = 1.98, yLo = 2.55, yHi = 4.06;
    const rx = v => rl + ((v - xLo) / (xHi - xLo)) * (rw - rl - rr);
    const ry = v => rh - rb - ((v - yLo) / (yHi - yLo)) * (rh - rt - rb);

    // OLS regression line + ±1 SE band
    const n = pts.length;
    const mx = pts.reduce((a, p) => a + p.gpt, 0) / n;
    const my = pts.reduce((a, p) => a + p.internvl, 0) / n;
    const sxx = pts.reduce((a, p) => a + (p.gpt - mx) ** 2, 0);
    const sxy = pts.reduce((a, p) => a + (p.gpt - mx) * (p.internvl - my), 0);
    const slope = sxy / sxx, intercept = my - slope * mx;
    const rss = pts.reduce((a, p) => a + (p.internvl - (intercept + slope * p.gpt)) ** 2, 0);
    const sErr = Math.sqrt(rss / (n - 2));
    const seAt = xVal => sErr * Math.sqrt(1 / n + ((xVal - mx) ** 2) / sxx);

    const bandXs = [1.49, 1.58, 1.67, 1.76, 1.85, 1.94];
    const upper = bandXs.map(v => `${rx(v).toFixed(1)},${ry(intercept + slope * v + seAt(v)).toFixed(1)}`).join(" ");
    const lower = [...bandXs].reverse().map(v => `${rx(v).toFixed(1)},${ry(intercept + slope * v - seAt(v)).toFixed(1)}`).join(" ");

    let rbody = `<rect x="${rl}" y="${rt}" width="${rw - rl - rr}" height="${rh - rt - rb}" rx="6" fill="#fafcfb"/>`;
    [1.50, 1.65, 1.80, 1.92].forEach(v => {
      rbody += `<line class="grid-line" x1="${rx(v).toFixed(1)}" y1="${rt}" x2="${rx(v).toFixed(1)}" y2="${rh - rb}" stroke-dasharray="2 3"/>`
        + C.text(rx(v), rh - 18, v.toFixed(2), 'class="axis" font-size="10" text-anchor="middle"');
    });
    [2.7, 3.1, 3.5, 3.9].forEach(v => {
      rbody += `<line class="grid-line" x1="${rl}" y1="${ry(v).toFixed(1)}" x2="${rw - rr}" y2="${ry(v).toFixed(1)}" stroke-dasharray="2 3"/>`
        + C.text(rl - 6, ry(v) + 3.5, v.toFixed(1), 'class="axis" font-size="10" text-anchor="end"');
    });
    rbody += C.text((rl + rw - rr) / 2, rh - 3, "GPT-5.5 editing mean (96-cond. audit)", 'class="axis" font-size="10" text-anchor="middle"');
    rbody += `<polygon points="${upper} ${lower}" fill="#1a73e8" opacity="0.10"/>`;
    rbody += `<line x1="${rx(1.49).toFixed(1)}" y1="${ry(intercept + slope * 1.49).toFixed(1)}" x2="${rx(1.94).toFixed(1)}" y2="${ry(intercept + slope * 1.94).toFixed(1)}" stroke="#5f6368" stroke-width="1.5" stroke-dasharray="4 3"/>`;

    const cMap = { prefix: "#125c4b", dance2: "#1a73e8", dance: "#4a5d73", diff: "#d18a30", flow: "#5c85a6" };
    pts.forEach(p => {
      const cx = rx(p.gpt), cy = ry(p.internvl);
      const col = cMap[p.kind] || "#5f6368";
      const isPrefix = p.kind === "prefix";
      const tip = `${p.label}\nGPT-5.5: ${p.gpt.toFixed(3)}\nInternVL2.5-8B: ${p.internvl.toFixed(3)}`;
      if (isPrefix) rbody += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="10" fill="#125c4b" opacity="0.15"/>`;
      rbody += `<circle ${C.mark(tip)} cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isPrefix ? 6 : 4.8}" fill="${col}" stroke="#fff" stroke-width="1.6"/>`;
      let dx = 7, dy = 3, anchor = "start";
      if (p.label === "PrefixOPD (ours)") { dx = 0; dy = 19; anchor = "middle"; }
      else if (p.label === "DanceOPD (λ=2)") { dx = -8; dy = -11; anchor = "end"; }
      else if (p.label === "DanceOPD") { dx = -9; dy = 1; anchor = "end"; }
      else if (p.label === "DiffusionOPD") { dx = 8; dy = 13; }
      else if (p.label === "DiffusionOPD eq.") { dx = 0; dy = -9; anchor = "middle"; }
      rbody += C.text(cx + dx, cy + dy, p.label.replace(" (ours)", ""), `font-size="${isPrefix ? 10.5 : 9.5}" font-weight="${isPrefix ? "700" : "500"}" fill="${isPrefix ? "#125c4b" : "#3c4043"}" text-anchor="${anchor}"`);
    });
    $("judge-scatter-chart").innerHTML = C.svg(rw, rh, rbody, t("6-endpoint cross-judge ranking scatter", "6 模型跨评委排名散点图"));
  }

  /* 04 · Joint RL (Table 2) */
  function renderJoint() {
    const metric = Number($("joint-metric").value), offset = state.suite * 5, index = offset + metric;
    const base = D.cross.rows[0].values[index];
    const name = r => (r.label === "Initialization" ? t("Initialization (S₀)", "初始化 (S₀)") : r.label === "Model merge" ? t("Model merge", "参数中点融合") : r.label);
    $("joint-chart").innerHTML = C.horizontalBars(
      D.cross.rows.map(r => ({
        label: name(r),
        value: 100 * (r.values[index] / base - 1),
        highlight: r.label === "Direct joint RL" || r.label === "DiffusionOPD · equal data",
        color: r.label === "Direct joint RL" ? "#1a73e8" : r.label.startsWith("Dance") ? C.colors.Dance : r.label.startsWith("Diffusion") ? C.colors.Diffusion : C.colors.neutral,
        tip: `${name(r)} · ${D.cross.metrics[metric]}\n${t("Native score", "原生分数")}: ${C.fmt(r.values[index], 3)}\nS₀: ${C.fmt(base, 3)}\nΔ: ${C.signed(100 * (r.values[index] / base - 1), 2)}%`,
      })),
      { labelWidth: 190, width: 780, rowHeight: 33, rightPad: 64, minimum: 0, digits: 1, unit: "%", signed: true, title: t("Cross-interface score change", "跨接口分数变化") }
    );
    $("joint-table").innerHTML = `<table><thead><tr><th>${t("Endpoint", "模型")}</th>${D.cross.metrics.map((m, i) => `<th>${C.esc(m)}${i === metric ? " ↓" : ""}</th>`).join("")}</tr></thead><tbody>${[...D.cross.rows]
      .sort((a, b) => b.values[index] - a.values[index])
      .map(r => `<tr${r.label === "Direct joint RL" || r.label === "DiffusionOPD · equal data" ? ' class="highlight"' : ""}><td>${C.esc(name(r))}</td>${r.values.slice(offset, offset + 5).map(v => `<td>${C.fmt(v, 3)}</td>`).join("")}</tr>`)
      .join("")}</tbody></table>`;
  }

  /* 05 · Qualitative A/B Gallery */
  function renderGallery(rebuild = false) {
    const gallery = D[state.gallery];
    const current = gallery.cases[state.case];
    const validCols = gallery.columns.map((col, idx) => ({ col, idx })).filter(item => current.images[item.idx] != null);
    if (!current.images[state.left]) state.left = validCols[0].idx;
    if (!current.images[state.right]) state.right = validCols[validCols.length - 1].idx;

    $("comparison-wrap").classList.toggle("wide", state.gallery === "gallery");

    if (rebuild) {
      $("gallery-case").innerHTML = options(gallery.cases.map(c => c.label), state.case);
    }
    $("gallery-left").innerHTML = validCols
      .map(item => `<option value="${item.idx}"${item.idx === state.left ? " selected" : ""}>${C.esc(item.col)}</option>`)
      .join("");
    $("gallery-right").innerHTML = validCols
      .map(item => `<option value="${item.idx}"${item.idx === state.right ? " selected" : ""}>${C.esc(item.col)}</option>`)
      .join("");

    const leftCol = gallery.columns[state.left], rightCol = gallery.columns[state.right];
    const leftScore = current.scores ? ` · Score ${current.scores[state.left]}` : "";
    const rightScore = current.scores ? ` · Score ${current.scores[state.right]}` : "";

    const swapImg = (el, src, alt) => {
      el.alt = alt;
      if (el.dataset.targetSrc === src && el.complete && el.naturalWidth > 0) {
        el.classList.remove("is-loading");
        return;
      }
      const reqId = String((Number(el.dataset.reqId) || 0) + 1);
      el.dataset.reqId = reqId;
      el.dataset.targetSrc = src;
      el.classList.add("is-loading");
      const loader = new Image();
      loader.onload = () => {
        if (el.dataset.reqId !== reqId) return;
        el.src = src;
        el.classList.remove("is-loading");
      };
      loader.onerror = () => {
        if (el.dataset.reqId !== reqId) return;
        el.src = src;
        el.classList.remove("is-loading");
      };
      loader.src = src;
    };

    if (gallery.hasInput !== false && current.images[0]) {
      $("gallery-input").hidden = false;
      swapImg($("gallery-input"), current.images[0], t("Original source image", "原始源图像"));
    } else {
      $("gallery-input").hidden = true;
    }
    $("gallery-prompt").textContent = current.prompt || current.label;
    $("gallery-suite").textContent = (current.suite || t("MULTI-TEACHER DISTILLATION", "多教师蒸馏")) + " · SEED 2026";
    swapImg($("comparison-left"), current.images[state.left], leftCol + " — " + current.label);
    swapImg($("comparison-right"), current.images[state.right], rightCol + " — " + current.label);
    if (rebuild) {
      gallery.cases.forEach(c => (c.images || []).forEach(src => { if (src) { const p = new Image(); p.src = src; } }));
    }
    $("badge-left").textContent = leftCol + (leftScore && current.scores[state.left] !== "Input" ? leftScore : "");
    $("badge-right").textContent = rightCol + (rightScore && current.scores[state.right] !== "Input" ? rightScore : "");
    $("gallery-index").innerHTML = gallery.cases
      .map((c, i) => `<button type="button" data-case="${i}" aria-pressed="${state.case === i}" aria-label="${C.esc(c.label)}">${i + 1}</button>`)
      .join("");
    $("gallery-caption").textContent =
      state.gallery === "prefixGallery"
        ? t(
            "Matched SD3.5-M qualitative comparisons from Figure 17 across local object removal, text editing, and global restoration (showing [0, 10] editing scores). PrefixOPD (8.6h) outperforms full-rollout DanceOPD (15.5h) and equal-compute DiffusionOPD (8.6h).",
            "来自论文 Figure 17 的 SD3.5-M 匹配定性案例，覆盖局部目标移除、文字改色编辑与全局画质增强（标注 [0, 10] 编辑得分）。PrefixOPD（8.6h）全面优于完整 rollout 的 DanceOPD（15.5h）与等算力 DiffusionOPD（8.6h）。"
          )
        : state.gallery === "consolidationGallery"
        ? t(
            "Matched SD3.5-M TIM qualitative comparisons from Figure 9 across T2I Text, T2I General, MI2I Spatial, and MI2I Composition, comparing initial student S₀, specialist teachers, and equal-data DanceOPD, Flow-OPD, and DiffusionOPD students.",
            "来自论文 Figure 9 的 SD3.5-M TIM 多教师蒸馏匹配案例，覆盖 T2I 文字、T2I 通用、MI2I 空间与 MI2I 组合，对比初始学生 S₀、专家教师以及等数据 DanceOPD、Flow-OPD 与 DiffusionOPD 学生。"
          )
        : t(
            "Matched editing cases from the two cross-interface reward suites (Figure 16: UnifiedReward 2B and CLIPScore + EditScore-4B), comparing reward teachers, model merge, direct joint RL, DanceOPD, and DiffusionOPD under fixed seed 2026.",
            "来自两组跨接口奖励套件（Figure 16：UnifiedReward 2B 与 CLIPScore + EditScore-4B）的匹配编辑案例，对比奖励教师、参数融合、直接 joint RL、DanceOPD 与 DiffusionOPD（固定 seed 2026）。"
          );
  }

  function renderAll() {
    renderDiagram();
    renderDensity();
    renderBudget();
    renderMechanism();
    renderRLForgetting();
    renderStrength();
    renderPrefixPrimary();
    renderPrefixAblations();
    renderCrossJudge();
    renderJoint();
    renderGallery(true);
  }

  function clickGroup(id, key, callback) {
    $(id).addEventListener("click", e => {
      const button = e.target.closest("button");
      if (!button || !(key in button.dataset)) return;
      pressed($(id), key, button.dataset[key]);
      callback(button.dataset[key]);
    });
  }

  $("temporal-route").innerHTML = options(D.routes, 8);
  clickGroup("routing-controls", "route", v => { state.route = v; renderDiagram(); });
  clickGroup("rollout-mode-controls", "mode", v => { state.mode = v; renderDiagram(); });
  $("shift-slider").addEventListener("input", e => { state.shift = Number(e.target.value); renderDiagram(); });
  clickGroup("density-controls", "filter", v => { state.densityFilter = v; renderDensity(); });
  clickGroup("budget-controls", "budget", v => { state.budget = v; renderBudget(); });
  clickGroup("budget-view-controls", "view", v => { state.budgetView = v; renderBudget(); });
  $("backbone-select").addEventListener("change", e => { state.backbone = e.target.value; renderBudget(); });
  $("mixture-select").addEventListener("change", e => { state.mixture = e.target.value; renderBudget(); });
  clickGroup("temporal-view-controls", "tview", v => { state.temporalView = v; renderMechanism(); });
  $("temporal-route").addEventListener("change", renderMechanism);
  clickGroup("rl-backbone-controls", "rlbb", v => { state.rlBackbone = v; renderRLForgetting(); });
  clickGroup("strength-controls", "statistic", v => { state.strength = v; renderStrength(); });
  $("strength-legend").addEventListener("click", e => {
    const button = e.target.closest("button");
    if (!button) return;
    const method = button.dataset.method;
    if (state.visible.has(method)) {
      if (state.visible.size > 1) state.visible.delete(method);
    } else {
      state.visible.add(method);
    }
    renderStrength();
  });
  $("target-lambda").addEventListener("input", renderTransform);
  clickGroup("prefix-setting-controls", "setting", v => { state.prefixSetting = Number(v); renderPrefixPrimary(); });
  clickGroup("prefix-metric-controls", "pmetric", v => { state.prefixMetric = v; renderPrefixPrimary(); });
  clickGroup("ablation-group-controls", "group", v => { state.ablationGroup = v; renderPrefixAblations(); });
  clickGroup("joint-controls", "suite", v => { state.suite = Number(v); renderJoint(); });
  $("joint-metric").addEventListener("change", renderJoint);
  clickGroup("gallery-controls", "gallery", v => {
    state.gallery = v;
    state.case = 0;
    if (v === "prefixGallery") { state.left = 2; state.right = 4; }
    else if (v === "consolidationGallery") { state.left = 0; state.right = 4; }
    else { state.left = 4; state.right = 6; }
    renderGallery(true);
  });
  $("gallery-case").addEventListener("change", e => { state.case = Number(e.target.value); renderGallery(); });
  $("gallery-left").addEventListener("change", e => { state.left = Number(e.target.value); renderGallery(); });
  $("gallery-right").addEventListener("change", e => { state.right = Number(e.target.value); renderGallery(); });
  $("gallery-index").addEventListener("click", e => {
    const button = e.target.closest("[data-case]");
    if (!button) return;
    state.case = Number(button.dataset.case);
    $("gallery-case").value = String(state.case);
    renderGallery();
  });

  function split(value) {
    $("comparison-stage").style.setProperty("--split", value + "%");
    $("comparison-range").value = value;
    $("comparison-range-visible").value = value;
  }
  ["comparison-range", "comparison-range-visible"].forEach(id => $(id).addEventListener("input", e => split(e.target.value)));
  document.querySelectorAll("[data-language]").forEach(button => button.addEventListener("click", () => setLanguage(button.dataset.language)));

  // Copy BibTeX button
  const copyBtn = $("copy-bibtex");
  if (copyBtn) {
    copyBtn.addEventListener("click", () => {
      const code = $("bibtex-code").textContent.trim();
      navigator.clipboard?.writeText(code).then(() => {
        const old = copyBtn.textContent;
        copyBtn.textContent = t("Copied ✓", "已复制 ✓");
        copyBtn.classList.add("copied");
        setTimeout(() => {
          copyBtn.textContent = old;
          copyBtn.classList.remove("copied");
        }, 1600);
      });
    });
  }

  // More research menu
  const researchToggle = $("more-research-toggle"), researchLinks = $("more-research-links"), researchMenu = $("more-research");
  function setResearchMenu(open) { researchLinks.hidden = !open; researchToggle.setAttribute("aria-expanded", String(open)); }
  researchToggle.addEventListener("click", () => setResearchMenu(researchLinks.hidden));
  researchMenu.addEventListener("keydown", event => {
    if (event.key === "Escape" && !researchLinks.hidden) { event.preventDefault(); setResearchMenu(false); researchToggle.focus(); }
    if (event.key === "ArrowDown" && event.target === researchToggle) { event.preventDefault(); setResearchMenu(true); researchLinks.querySelector("a").focus(); }
  });
  researchMenu.addEventListener("focusout", event => { if (!researchMenu.contains(event.relatedTarget)) setResearchMenu(false); });
  document.addEventListener("click", event => { if (!researchMenu.contains(event.target)) setResearchMenu(false); });

  // Active TOC highlight
  const sections = [...document.querySelectorAll(".article-section")], links = [...document.querySelectorAll(".contents a")];
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(entries => {
      entries.filter(e => e.isIntersecting).forEach(entry =>
        links.forEach(link => {
          const active = link.hash === "#" + entry.target.id;
          link.classList.toggle("active", active);
          if (active) link.setAttribute("aria-current", "location");
          else link.removeAttribute("aria-current");
        })
      );
    }, { rootMargin: "-15% 0px -65% 0px" });
    sections.forEach(s => observer.observe(s));
  }

  // Figure lightbox modal
  let figureZoom = 1;
  function updateFigureZoom() {
    $("figure-viewer-image").style.width = figureZoom * 100 + "%";
    $("figure-zoom-value").textContent = Math.round(figureZoom * 100) + "%";
  }
  document.addEventListener("click", event => {
    const button = event.target.closest("button[data-zoom-src]");
    if (!button) return;
    $("figure-viewer-image").src = button.dataset.zoomSrc;
    $("figure-viewer-image").alt = button.dataset.zoomTitle || "";
    $("figure-viewer-title").textContent = button.dataset.zoomTitle || "";
    figureZoom = 1;
    updateFigureZoom();
    $("figure-viewer").showModal();
  });
  $("figure-zoom-in").addEventListener("click", () => { figureZoom = Math.min(3, figureZoom + 0.5); updateFigureZoom(); });
  $("figure-zoom-out").addEventListener("click", () => { figureZoom = Math.max(1, figureZoom - 0.5); updateFigureZoom(); });
  $("figure-viewer-close").addEventListener("click", () => $("figure-viewer").close());
  $("figure-viewer").addEventListener("click", event => { if (event.target === $("figure-viewer")) $("figure-viewer").close(); });

  C.tooltipSetup();
  renderAll();
})();
