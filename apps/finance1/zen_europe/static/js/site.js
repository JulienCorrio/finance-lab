/* Zen European Equities - Site Interactions & Command Palette */

/* Offline-safe chart fallback for pages that normally use the optional ECharts CDN. */
(function () {
  "use strict";
  const svgNs = "http://www.w3.org/2000/svg";
  function node(tag, attrs = {}) {
    const el = document.createElementNS(svgNs, tag);
    Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, value));
    return el;
  }
  function renderLine(container, labels, series) {
    if (!container) return;
    container.replaceChildren();
    const width = Math.max(360, container.clientWidth || 720);
    const height = 260, left = 48, right = 16, top = 14, bottom = 34;
    const values = series.flatMap(item => item.data.map(Number).filter(Number.isFinite));
    if (!values.length) {
      container.textContent = "Aucune série exploitable pour ce graphique.";
      return;
    }
    let min = Math.min(...values), max = Math.max(...values);
    if (min === max) { min -= 1; max += 1; }
    const svg = node("svg", {viewBox:`0 0 ${width} ${height}`, role:"img", "aria-label":"Graphique de séries financières", style:"width:100%;height:260px;display:block"});
    for (let grid = 0; grid < 4; grid++) {
      const y = top + grid * (height - top - bottom) / 3;
      svg.appendChild(node("line", {x1:left,y1:y,x2:width-right,y2:y,stroke:"#374151","stroke-dasharray":"4 4"}));
    }
    series.forEach((item, index) => {
      const clean = item.data.map(Number).filter(Number.isFinite);
      if (clean.length < 2) return;
      const points = clean.map((value, i) => {
        const x = left + i * (width-left-right) / (clean.length-1);
        const y = top + (max-value) * (height-top-bottom) / (max-min);
        return `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(" ");
      svg.appendChild(node("path", {d:points,fill:"none",stroke:item.color || ["#2dd4bf","#60a5fa","#f87171","#fbbf24"][index%4],"stroke-width":"2"}));
    });
    const start = node("text", {x:left,y:height-9,fill:"#9ca3af","font-size":"11"});
    start.textContent = labels[0] || "Début";
    const end = node("text", {x:width-right,y:height-9,fill:"#9ca3af","font-size":"11","text-anchor":"end"});
    end.textContent = labels[labels.length-1] || "Fin";
    svg.append(start,end);
    container.appendChild(svg);
    const legend = document.createElement("div");
    legend.style.cssText = "display:flex;gap:.8rem;flex-wrap:wrap;font-size:.78rem;color:#9ca3af;margin:.4rem .5rem";
    series.forEach((item,index) => {
      const label = document.createElement("span");
      label.textContent = `● ${item.name || `Série ${index+1}`}`;
      label.style.color = item.color || ["#2dd4bf","#60a5fa","#f87171","#fbbf24"][index%4];
      legend.appendChild(label);
    });
    container.appendChild(legend);
  }
  function renderBars(container, series) {
    if (!container) return;
    container.replaceChildren();
    const rows = series.flatMap((item, idx) => {
      if (!Array.isArray(item.data) && item.value !== undefined) {
        return [{name:item.name || `Série ${idx+1}`, value:Number(item.value), color:item.color || ["#2dd4bf","#60a5fa","#f87171","#fbbf24"][idx%4]}];
      }
      return (item.data || []).map((value, i) => {
      const row = typeof value === "object" && value !== null ? value : {value, name:(item.labels || [])[i]};
      return {name:row.name || `${item.name || "Série"} ${i+1}`, value:Number(row.value ?? row), color:item.color || ["#2dd4bf","#60a5fa","#f87171","#fbbf24"][idx%4]};
      });
    }).filter(row => Number.isFinite(row.value));
    if (!rows.length) { container.textContent = "Aucune donnée disponible pour ce graphique."; return; }
    const max = Math.max(1, ...rows.map(row => Math.abs(row.value)));
    rows.slice(0,30).forEach(row => {
      const line = document.createElement("div");
      line.style.cssText = "display:grid;grid-template-columns:minmax(100px,1fr) 3fr auto;gap:.6rem;align-items:center;margin:.45rem 0;font-size:.8rem";
      const name = document.createElement("span"); name.textContent=row.name;
      const track = document.createElement("span"); track.style.cssText="height:8px;background:#1f2937;border-radius:8px;overflow:hidden";
      const fill = document.createElement("span"); fill.style.cssText=`display:block;height:100%;width:${Math.max(1,Math.abs(row.value)/max*100)}%;background:${row.color}`; track.appendChild(fill);
      const number = document.createElement("span"); number.textContent=row.value.toLocaleString("fr-FR",{maximumFractionDigits:2});
      line.append(name,track,number); container.appendChild(line);
    });
  }
  function renderOption(container, option) {
    const series = option && Array.isArray(option.series) ? option.series : [];
    if (series.some(item => item.type === "heatmap")) {
      const xs = option.xAxis && option.xAxis.data || [], ys = option.yAxis && option.yAxis.data || [];
      const heat = series.flatMap(item => (item.data || []).map(point => ({name:`${xs[point[0]] || point[0]} / ${ys[point[1]] || point[1]}`, value:point[2]})));
      return renderBars(container, [{name:"Corrélation", data:heat}]);
    }
    if (series.some(item => item.type === "pie" || item.type === "bar")) {
      const labels = option.xAxis && option.xAxis.data || [];
      return renderBars(container, series.map(item => ({...item, labels})));
    }
    const labels = option && option.xAxis && Array.isArray(option.xAxis.data) ? option.xAxis.data : [];
    renderLine(container, labels, series.map((item,index) => ({
      name:item.name || `Série ${index+1}`, data:Array.isArray(item.data) ? item.data.map(value => (value && typeof value === "object") ? (value.value ?? value[1]) : value) : [],
      color:item.lineStyle && item.lineStyle.color || item.itemStyle && item.itemStyle.color
    })));
  }
  window.ZenCharts = {line:renderLine, bars:renderBars};
  if (!window.echarts) {
    window.echarts = {init(container) { return {setOption(option) { renderOption(container, option); }, resize() {}}; }};
  }
  window.chartFor = container =>
    window.echarts.getInstanceByDom?.(container) || window.echarts.init(container, null, { renderer: "svg" });
})();

(function () {
  "use strict";

  // 1. THEME TOGGLE
  const themeToggleBtn = document.querySelector("[data-theme-toggle]");
  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    themeToggleBtn?.setAttribute("aria-label", theme === "dark" ? "Activer le thème clair" : "Activer le thème sombre");
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    const next = current === "dark" ? "light" : "dark";
    applyTheme(next);
    try { localStorage.setItem("zp-theme", next); } catch { /* La préférence reste appliquée à la page. */ }
  }

  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", toggleTheme);
  }
  try { applyTheme(localStorage.getItem("zp-theme") === "light" ? "light" : "dark"); } catch { applyTheme("dark"); }

  const sectionMenu = document.querySelector(".section-menu");
  const currentPage = location.pathname.split("/").pop() || "index.html";
  document.querySelectorAll(".topbar a[href]").forEach(link => {
    if (link.getAttribute("href") === currentPage) {
      link.setAttribute("aria-current", "page");
      link.closest(".section-menu")?.setAttribute("data-current", "");
    }
  });
  document.addEventListener("click", event => {
    if (sectionMenu?.open && !sectionMenu.contains(event.target)) sectionMenu.open = false;
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && sectionMenu?.open) {
      sectionMenu.open = false;
      sectionMenu.querySelector("summary").focus();
    }
  });

  // 2. COMMAND PALETTE (CTRL+K)
  const palette = document.createElement("dialog");
  palette.className = "palette";
  palette.setAttribute("aria-label", "Rechercher dans Zen Europe");
  palette.innerHTML = `
    <div class="palette-search">
      <input type="search" aria-label="Page, société ou symbole" placeholder="Page, société ou symbole…" autocomplete="off">
      <button type="button" class="icon-btn" aria-label="Fermer la recherche">×</button>
    </div>
    <ul class="palette-list"></ul>
  `;
  document.body.append(palette);
  const paletteInput = palette.querySelector("input");
  const paletteList = palette.querySelector("ul");
  const openButtons = document.querySelectorAll("[data-palette-open]");

  const SEARCH_ITEMS = [
    { title: "Accueil", url: "index.html", type: "Page" },
    { title: "Portefeuille papier", url: "overview.html", type: "Portefeuille" },
    { title: "Suivi des cours", url: "monitor.html", type: "Marché" },
    { title: "Backtest européen", url: "backtest-v1.html", type: "Backtest" },
    { title: "Recherche et filtre d’actifs", url: "research.html", type: "Recherche" },
    { title: "Brief européen", url: "brief.html", type: "Marché" },
    { title: "Case Study · ASML Holding (EUV Monopole)", url: "case-asml.html", type: "Case Study" },
    { title: "Case Study · LVMH (Luxe & Pricing Power)", url: "case-lvmh.html", type: "Case Study" },
    { title: "Case Study · SAP SE (Enterprise Cloud ERP)", url: "case-sap.html", type: "Case Study" },
    { title: "Methodology & Look-Ahead Leak Detector", url: "methodology.html", type: "Method" },
    { title: "Activity & Live Paper Trades", url: "activity.html", type: "Activity" },
    { title: "Factsheet (One-page summary)", url: "factsheet.html", type: "Factsheet" },
    { title: "Quant Lab · DCF Valuation & Models", url: "quant-lab.html#valuation", type: "Quant Tool" },
    { title: "Analyse technique avancée", url: "/advanced", type: "Analyse" },
    { title: "Quant Lab · QuantStats Risk Tear Sheet", url: "quant-lab.html#quantstats", type: "Quant Tool" },
    { title: "Quant Lab · Portfolio Optimization (SKFolio & Riskfolio)", url: "quant-lab.html#portfolio", type: "Quant Tool" },
    { title: "Projets GitHub · Finance Toolkit, FinRL, Wealthfolio", url: "integrations.html", type: "Integration" },
    { title: "Stock · ASML Holding N.V. (ASML.AS)", url: "research.html?ticker=ASML.AS", type: "Stock" },
    { title: "Stock · LVMH Moët Hennessy (MC.PA)", url: "research.html?ticker=MC.PA", type: "Stock" },
    { title: "Stock · SAP SE (SAP.DE)", url: "research.html?ticker=SAP.DE", type: "Stock" },
    { title: "Stock · Schneider Electric (SU.PA)", url: "research.html?ticker=SU.PA", type: "Stock" },
    { title: "Stock · Safran S.A. (SAF.PA)", url: "research.html?ticker=SAF.PA", type: "Stock" },
    { title: "Stock · Hermès International (RMS.PA)", url: "research.html?ticker=RMS.PA", type: "Stock" },
    { title: "Stock · TotalEnergies SE (TTE.PA)", url: "research.html?ticker=TTE.PA", type: "Stock" },
    { title: "Stock · Novo Nordisk (NOVO-B.CO)", url: "research.html?ticker=NOVO-B.CO", type: "Stock" },
    { title: "Benchmark · STOXX Europe 600 (^STOXX)", url: "backtest-v1.html", type: "Benchmark" },
    { title: "Benchmark · CAC 40 (^FCHI)", url: "backtest-v1.html", type: "Benchmark" },
  ];

  function openPalette() {
    if (palette.open) return;
    paletteInput.value = "";
    renderPaletteList(SEARCH_ITEMS);
    palette.showModal();
    paletteInput.focus();
  }

  function renderPaletteList(items) {
    paletteList.innerHTML = "";
    if (items.length === 0) {
      paletteList.innerHTML = `<li style="padding:1rem;color:var(--text-muted);text-align:center;">Aucun résultat.</li>`;
      return;
    }
    items.forEach((item, idx) => {
      const li = document.createElement("li");
      if (idx === 0) li.classList.add("selected");
      li.innerHTML = `
        <a href="${item.url}">
          <span>${item.title}</span>
          <span style="font-size:0.75rem;padding:0.15rem 0.45rem;border-radius:4px;background:var(--bg-card);border:1px solid var(--border-color);color:var(--text-muted);">${item.type}</span>
        </a>
      `;
      paletteList.appendChild(li);
    });
  }

  openButtons.forEach(btn => btn.addEventListener("click", openPalette));
  palette.querySelector("button").addEventListener("click", () => palette.close());
  palette.addEventListener("click", event => {
    if (event.target === palette || event.target.closest("a")) palette.close();
  });
  paletteInput.addEventListener("input", event => {
    const normalize = value => value.toLowerCase().normalize("NFD").replace(/\p{Diacritic}/gu, "");
    const query = normalize(event.target.value.trim());
    renderPaletteList(SEARCH_ITEMS.filter(item => normalize(`${item.title} ${item.type}`).includes(query)));
  });
  palette.addEventListener("keydown", event => {
    const items = [...paletteList.querySelectorAll("li:has(a)")];
    if (!items.length) return;
    const current = items.findIndex(item => item.classList.contains("selected"));
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      const next = (current + step + items.length) % items.length;
      items.forEach((item, index) => item.classList.toggle("selected", index === next));
      items[next].scrollIntoView({ block: "nearest" });
    } else if (event.key === "Enter" && event.target === paletteInput && current >= 0) {
      event.preventDefault();
      items[current].querySelector("a").click();
    }
  });

  // Keyboard shortcut Ctrl+K / Cmd+K and Esc
  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (palette.open) palette.close();
      else openPalette();
    }
  });

})();
