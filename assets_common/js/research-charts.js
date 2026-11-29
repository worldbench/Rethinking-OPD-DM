/* Crisp native-SVG chart helpers (Epoch/editorial style). Zero external dependencies. */
(() => {
  "use strict";
  const colors = {
    Dance: "#125c4b",
    Diffusion: "#d18a30",
    Flow: "#5c85a6",
    Accent: "#1a73e8",
    Selected: "#202124",
    neutral: "#b8c4ce",
    negative: "#c25446",
  };
  const esc = value => String(value).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (value, digits = 3) => Number(value).toFixed(digits);
  const signed = (value, digits = 2) => (value > 0 ? "+" : "") + fmt(value, digits);
  const text = (x, y, label, attrs = "") => `<text x="${x}" y="${y}" ${attrs}>${esc(label)}</text>`;
  const mark = tip => `class="mark" tabindex="0" role="img" aria-label="${esc(tip)}" data-tip="${esc(tip)}"`;
  const svg = (w, h, body, title, description = "") =>
    `<svg viewBox="0 0 ${w} ${h}" role="group" aria-label="${esc(title)}"><title>${esc(title)}</title><desc>${esc(description)}</desc>${body}</svg>`;

  function horizontalBars(rows, options = {}) {
    const {
      width = 480,
      labelWidth = 148,
      rowHeight = 32,
      rightPad = 62,
      title = "",
      unit = "",
      digits = 2,
      minimum = 0,
      symmetric = false,
      barHeight = 20,
    } = options;
    const left = labelWidth, right = rightPad, top = 16, bottom = 32;
    const values = rows.map(r => r.value);
    let lo = Math.min(minimum, ...values), hi = Math.max(0, ...values);
    if (symmetric) { const extent = Math.max(Math.abs(lo), Math.abs(hi)) || 1; lo = -extent; hi = extent; }
    const extent = hi - lo || 1;
    hi += extent * 0.14;
    if (lo < 0) lo -= extent * 0.14;
    const plotWidth = Math.max(120, width - left - right);
    const height = top + rowHeight * rows.length + bottom;
    const x = v => left + ((v - lo) / (hi - lo)) * plotWidth;
    let body = "";
    for (let i = 0; i <= 4; i++) {
      const v = lo + ((hi - lo) * i) / 4, px = x(v);
      body += `<line class="grid-line" x1="${px.toFixed(1)}" y1="${top - 6}" x2="${px.toFixed(1)}" y2="${height - bottom + 2}" stroke-dasharray="${i === 0 ? "" : "2 3"}"/>`
        + text(px, height - 12, fmt(v, digits > 1 ? 1 : digits), 'class="axis" font-size="10.5" text-anchor="middle"');
    }
    body += `<line x1="${x(0).toFixed(1)}" y1="${top - 6}" x2="${x(0).toFixed(1)}" y2="${height - bottom + 2}" stroke="#bdc1c6" stroke-width="1.2"/>`;
    rows.forEach((r, i) => {
      const y = top + rowHeight * i, px = x(r.value), zero = x(0);
      const yBar = y + (rowHeight - barHeight) / 2;
      const isHighlight = Boolean(r.highlight);
      body += text(
        left - 10,
        y + rowHeight / 2 + 4,
        r.label,
        `font-size="11.5" font-weight="${isHighlight ? "600" : "400"}" fill="${isHighlight ? "#125c4b" : "#3c4043"}" text-anchor="end"`
      );
      body += `<rect ${mark(r.tip || `${r.label}\n${fmt(r.value, digits)}${unit}`)} x="${Math.min(px, zero).toFixed(1)}" y="${yBar.toFixed(1)}" width="${Math.max(2, Math.abs(px - zero)).toFixed(1)}" height="${barHeight}" rx="4" fill="${r.color || (r.value < 0 ? colors.negative : colors.Dance)}"><title>${esc(r.tip || r.label)}</title></rect>`;
      const valText = (options.signed ? signed(r.value, digits) : fmt(r.value, digits)) + unit;
      body += text(
        r.value < 0 ? px - 6 : px + 6,
        y + rowHeight / 2 + 4,
        valText,
        `font-size="11" font-weight="${isHighlight ? "700" : "500"}" fill="${r.value < 0 ? colors.negative : isHighlight ? "#125c4b" : "#3c4043"}" text-anchor="${r.value < 0 ? "end" : "start"}"`
      );
    });
    return svg(width, height, body, title);
  }

  function groupedBars(groups, series, options = {}) {
    const width = options.width || 440;
    const height = options.height || 235;
    const top = 26, left = 40, right = 14, bottom = 38;
    const unit = options.unit || "";
    const digits = options.digits ?? 3;
    const signedVals = Boolean(options.signed);
    const flat = groups.flatMap(g => g.values);
    const minVal = Math.min(0, ...flat);
    const maxVal = Math.max(0, ...flat);
    const span = (maxVal - minVal) || 1;
    const lo = minVal < 0 ? minVal - span * 0.16 : 0;
    const hi = maxVal + span * 0.2;
    const y = v => height - bottom - ((v - lo) / (hi - lo)) * (height - top - bottom);
    const groupWidth = (width - left - right) / groups.length;
    let body = "";
    for (let i = 0; i <= 4; i++) {
      const v = lo + ((hi - lo) * i) / 4, py = y(v);
      body += `<line class="grid-line" x1="${left}" y1="${py.toFixed(1)}" x2="${width - right}" y2="${py.toFixed(1)}" stroke-dasharray="2 3"/>`
        + text(left - 7, py + 3.5, fmt(v, digits > 1 ? 2 : digits) + unit, 'class="axis" font-size="10.5" text-anchor="end"');
    }
    body += `<line x1="${left}" y1="${y(0).toFixed(1)}" x2="${width - right}" y2="${y(0).toFixed(1)}" stroke="#bdc1c6" stroke-width="1.2"/>`;
    groups.forEach((g, i) => {
      const gap = options.gap ?? (series.length === 2 && width >= 600 ? 14 : 7);
      const barWidth = Math.min(34, (groupWidth * 0.66 - gap * (series.length - 1)) / series.length);
      const start = left + groupWidth * (i + 0.5) - (barWidth * series.length + gap * (series.length - 1)) / 2;
      g.values.forEach((v, j) => {
        const px = start + j * (barWidth + gap);
        const y0 = y(0), yv = y(v);
        const rectY = Math.min(y0, yv), rectH = Math.max(2, Math.abs(y0 - yv));
        const valStr = (signedVals ? signed(v, digits) : fmt(v, digits)) + unit;
        const tip = `${g.label} · ${series[j].label}\n${valStr}`;
        body += `<rect ${mark(tip)} x="${px.toFixed(1)}" y="${rectY.toFixed(1)}" width="${barWidth.toFixed(1)}" height="${rectH.toFixed(1)}" rx="4" fill="${series[j].color}"/>`
          + text(
            px + barWidth / 2,
            v >= 0 ? rectY - 6 : rectY + rectH + 12,
            valStr,
            `font-size="10.5" font-weight="600" fill="${v < 0 ? colors.negative : "#3c4043"}" text-anchor="middle"`
          );
      });
      body += text(left + groupWidth * (i + 0.5), height - 14, g.label, 'class="axis" font-size="11" font-weight="500" text-anchor="middle"');
    });
    return svg(width, height, body, options.title || "Grouped score comparison");
  }

  function lines(curves, options = {}) {
    const width = 820, height = 285, left = 60, right = 34, top = 22, bottom = 46;
    const domainCurves = options.domainCurves || curves;
    const all = domainCurves.flatMap(c => [...c.y, c.diamond]).filter(Number.isFinite);
    let lo = Math.min(0, ...all), hi = Math.max(0, ...all), extent = hi - lo || 0.1;
    lo -= extent * 0.17;
    hi += extent * 0.15;
    const x = v => left + ((v - 0.65) / 1.5) * (width - left - right);
    const y = v => height - bottom - ((v - lo) / (hi - lo)) * (height - top - bottom);
    let body = "";
    for (let i = 0; i <= 4; i++) {
      const v = lo + ((hi - lo) * i) / 4, py = y(v);
      body += `<line class="grid-line" x1="${left}" y1="${py.toFixed(1)}" x2="${width - right}" y2="${py.toFixed(1)}" stroke-dasharray="2 3"/>`
        + text(left - 10, py + 4, signed(v, options.digits || 3), 'class="axis" text-anchor="end"');
    }
    body += `<line x1="${left}" y1="${y(0).toFixed(1)}" x2="${width - right}" y2="${y(0).toFixed(1)}" stroke="#9aa0a6" stroke-dasharray="4 4"/>`;
    for (const v of [0.75, 1, 1.25, 1.5, 2]) {
      body += `<line x1="${x(v).toFixed(1)}" y1="${top}" x2="${x(v).toFixed(1)}" y2="${height - bottom}" stroke="#f1f3f4"/>`
        + text(x(v), height - 20, String(v), 'class="axis" text-anchor="middle"');
    }
    body += text(width - right, height - 4, "Target strength λ", 'class="axis" font-size="10.5" text-anchor="end"');
    curves.forEach(c => {
      body += `<path d="${c.x.map((v, i) => (i ? "L" : "M") + x(v).toFixed(1) + " " + y(c.y[i]).toFixed(1)).join(" ")}" fill="none" stroke="${c.color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>`;
      c.x.forEach((v, i) => {
        const tip = `${c.label} · λ=${v}\n${options.metric || "Score change"}: ${signed(c.y[i], 4)}`;
        body += `<circle ${mark(tip)} cx="${x(v).toFixed(1)}" cy="${y(c.y[i]).toFixed(1)}" r="5" fill="${c.color}" stroke="#fff" stroke-width="1.6"/>`;
      });
      if (Number.isFinite(c.diamond)) {
        const dx = x(1.25), dy = y(c.diamond);
        body += `<rect ${mark(`${c.label} · 8-bit quantized ref (λ=1.25)\n${options.metric || "Score change"}: ${signed(c.diamond, 4)}`)} x="${(dx - 4.5).toFixed(1)}" y="${(dy - 4.5).toFixed(1)}" width="9" height="9" transform="rotate(45 ${dx.toFixed(1)} ${dy.toFixed(1)})" fill="#fff" stroke="${c.color}" stroke-width="2.1"/>`;
      }
    });
    if (!curves.length) body += text(width / 2, height / 2, options.emptyLabel || "Select a method in the legend", 'font-size="14" fill="#5f6368" text-anchor="middle"');
    return svg(width, height, body, options.title || "Target-strength curves");
  }

  function tooltipSetup() {
    const tip = document.getElementById("chart-tip");
    if (!tip) return;
    function show(el, x, y) {
      tip.textContent = el.dataset.tip;
      tip.hidden = false;
      tip.style.left = Math.max(8, Math.min(x + 14, window.innerWidth - tip.offsetWidth - 12)) + "px";
      tip.style.top = Math.max(8, Math.min(y + 14, window.innerHeight - tip.offsetHeight - 12)) + "px";
    }
    document.addEventListener("pointerover", e => { const el = e.target.closest?.("[data-tip]"); if (el) show(el, e.clientX, e.clientY); });
    document.addEventListener("pointermove", e => { const el = e.target.closest?.("[data-tip]"); if (el) show(el, e.clientX, e.clientY); });
    document.addEventListener("pointerout", e => { if (e.target.closest?.("[data-tip]")) tip.hidden = true; });
    document.addEventListener("focusin", e => { const el = e.target.closest?.("[data-tip]"); if (el) { const r = el.getBoundingClientRect(); show(el, r.left + r.width / 2, r.bottom); } });
    document.addEventListener("focusout", () => { tip.hidden = true; });
    document.addEventListener("keydown", e => { if (e.key === "Escape") tip.hidden = true; });
    document.addEventListener("pointerdown", e => { const el = e.target.closest?.("[data-tip]"); if (el) show(el, e.clientX, e.clientY); else tip.hidden = true; });
    window.addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });
  }

  window.ResearchCharts = { colors, esc, fmt, signed, text, mark, svg, horizontalBars, groupedBars, lines, tooltipSetup };
})();
