/**
 * QuantBacktest Pro - Advanced Quantitative Frontend Logic v2.2
 * Fixes chart centering, adds deep-dive Solver details modal with equity curves & asset breakdowns,
 * fixes QuantStats date truncation and supports configurable technical indicators.
 */

let currentBacktestResult = null;
let currentReportId = null;
let currentMode = 'dynamic';
let currentResultsSubTab = 'charts';
let solverRequest = null;
let searchRequest = 0;
let currentSolverStrategyType = 'rsi_grid';
let indicatorsCatalog = {};
let solverWinnerData = null;
let currentSolverResults = null;
let activeModalCombo = null;

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, character => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[character]);
}

function setFeedback(message = '', error = false) {
  const status = document.getElementById('workspace-feedback');
  status.classList.toggle('hidden', !message);
  status.classList.toggle('feedback-error', error);
  status.textContent = message;
  if (error) status.scrollIntoView({ block: 'nearest' });
}

function apiError(data, fallback) {
  if (Array.isArray(data?.detail)) return data.detail.map(issue => issue.msg).join(' ');
  return typeof data?.detail === 'string' ? data.detail : fallback;
}

function tickerList(value) {
  return [...new Set(value.split(',').map(ticker => ticker.trim().toUpperCase()).filter(Boolean))];
}

function addToUniverse(ticker) {
  const input = document.getElementById('param-universe-tickers');
  const tickers = tickerList(input.value);
  const exists = tickers.includes(ticker);
  input.value = [...new Set([...tickers, ticker])].join(', ');
  return !exists;
}

function renderWarnings(containerId, warnings) {
  const container = document.getElementById(containerId);
  if (!container) return;
  const messages = Array.isArray(warnings) ? warnings.filter(Boolean) : [];
  container.classList.toggle('hidden', messages.length === 0);
  if (!messages.length) {
    container.textContent = '';
    return;
  }
  container.innerHTML = `<div class="rounded-lg border border-amber-700/60 bg-amber-950/40 p-3 text-xs text-amber-100"><ul class="list-disc pl-5">${messages.map(message => `<li>${escapeHtml(message)}</li>`).join('')}</ul></div>`;
}

document.addEventListener('DOMContentLoaded', async () => {
  const initialTicker = (new URLSearchParams(location.search).get('ticker') || '').trim().toUpperCase();
  if (/^[A-Z0-9][A-Z0-9.^=_/-]{0,19}$/.test(initialTicker)) {
    document.getElementById('param-universe-tickers').value = initialTicker;
    document.getElementById('preset-universe-select').selectedIndex = -1;
  }
  await fetchIndicatorsCatalog();
  initializeDefaultRules();
  initializeDefaultFixedAssets();
  renderCatalogDocs();
  renderSolverParamsInputs('rsi_grid');
  renderQbotClassicParams('turtle_donchian');
  document.addEventListener('keydown', event => {
    const modal = document.getElementById('solver-detail-modal');
    if (event.key === 'Escape' && !modal.classList.contains('hidden')) closeSolverDetailModal();
  });

  // Window resize handler to keep Plotly charts centered and 100% wide
  window.addEventListener('resize', () => {
    const eq = document.getElementById('plotly-equity-container');
    const dd = document.getElementById('plotly-drawdown-container');
    if (eq && eq.data) Plotly.Plots.resize(eq);
    if (dd && dd.data) Plotly.Plots.resize(dd);
    const modalPlot = document.getElementById('modal-plotly-container');
    if (modalPlot && modalPlot.data) Plotly.Plots.resize(modalPlot);
    const mfmPlot = document.getElementById('plotly-qbot-mfm-container');
    if (mfmPlot && mfmPlot.data) Plotly.Plots.resize(mfmPlot);
    const classicPlot = document.getElementById('plotly-qbot-classic-container');
    if (classicPlot && classicPlot.data) Plotly.Plots.resize(classicPlot);
  });
});

// ==================== NAVIGATION TABS ====================

function switchTab(tabId) {
  const tabs = {
    backtest: ['Simulation de portefeuille', 'Configurez une stratégie et mesurez son comportement sur les cours historiques.'],
    solver: ['Optimisation de stratégie', 'Comparez les paramètres sur une période d’entraînement, puis évaluez les meilleurs sur la période de test.'],
    qbot: ['Stratégies Qbot', 'Explorez le modèle multifactoriel, le filtre d’actifs et les stratégies classiques.'],
    search: ['Recherche d’actifs', 'Recherchez un symbole et ajoutez-le à votre univers de simulation.'],
    quantstats: ['Rapports de performance', 'Consultez les métriques et les graphiques de la dernière simulation sélectionnée.'],
    catalogue: ['Indicateurs techniques', 'Consultez les paramètres et le rôle de chaque indicateur disponible.'],
  };
  if (!tabs[tabId]) return;
  Object.keys(tabs).forEach(id => {
    document.getElementById(`tab-content-${id}`).classList.toggle('hidden', id !== tabId);
    document.getElementById(`tab-btn-${id}`).setAttribute('aria-pressed', id === tabId);
  });
  const [title, description] = tabs[tabId];
  document.getElementById('workspace-title').textContent = title;
  document.getElementById('workspace-description').textContent = description;
  document.getElementById(`tab-btn-${tabId}`).scrollIntoView({ block: 'nearest', inline: 'nearest' });
  setFeedback();

  if (tabId === 'backtest' && currentBacktestResult) {
    setTimeout(renderCurrentResults, 80);
  }
}

function setMode(mode) {
  currentMode = mode;
  const isDynamic = mode === 'dynamic';
  document.getElementById('dynamic-config-section').classList.toggle('hidden', !isDynamic);
  document.getElementById('fixed-config-section').classList.toggle('hidden', isDynamic);

  const btnDynamic = document.getElementById('mode-btn-dynamic');
  const btnFixed = document.getElementById('mode-btn-fixed');

  if (isDynamic) {
    btnDynamic.className = "px-3 py-1 rounded-md font-semibold bg-sky-600 text-white transition";
    btnFixed.className = "px-3 py-1 rounded-md font-semibold text-gray-400 hover:text-white transition";
  } else {
    btnFixed.className = "px-3 py-1 rounded-md font-semibold bg-sky-600 text-white transition";
    btnDynamic.className = "px-3 py-1 rounded-md font-semibold text-gray-400 hover:text-white transition";
  }
}

function setTimeHorizon(years) {
  const endInput = document.getElementById('param-end-date');
  const startInput = document.getElementById('param-start-date');

  let endDate = new Date();
  if (endInput.value) {
    const parsed = new Date(endInput.value);
    if (!isNaN(parsed)) endDate = parsed;
  }

  const startDate = new Date(endDate);
  const month = startDate.getUTCMonth();
  startDate.setUTCFullYear(startDate.getUTCFullYear() - years);
  if (startDate.getUTCMonth() !== month) startDate.setUTCDate(0);

  startInput.value = startDate.toISOString().split('T')[0];
}

// ==================== RESULTS SUB-TABS ====================

function setResultsSubTab(subTabId) {
  currentResultsSubTab = subTabId;
  const subTabs = ['charts', 'allocations', 'matrix', 'trades'];

  subTabs.forEach(s => {
    const view = document.getElementById(`subtab-view-${s}`);
    const btn = document.getElementById(`subtab-btn-${s}`);
    if (view) view.classList.toggle('hidden', s !== subTabId);
    if (btn) {
      if (s === subTabId) {
        btn.className = "px-3.5 py-1.5 rounded-lg bg-sky-600 text-white shadow";
      } else {
        btn.className = "px-3.5 py-1.5 rounded-lg text-gray-400 hover:text-white";
      }
    }
  });

  if (currentBacktestResult) {
    setTimeout(() => {
      if (subTabId === 'charts') renderEquityAndDrawdownCharts();
      else if (subTabId === 'allocations') renderAllocationsChart();
    }, 60);
  }
}

// ==================== ASSET SEARCH & TICKER RESOLUTION ====================

async function quickResolveAndAdd() {
  const input = document.getElementById('quick-add-input');
  const status = document.getElementById('quick-add-status');
  const query = input.value.trim();
  if (!query) return;

  status.innerHTML = `<span class="text-sky-400"><i class="fa-solid fa-spinner fa-spin"></i> Recherche de "${escapeHtml(query)}"...</span>`;

  try {
    const res = await fetch(`./api/tickers/search?query=${encodeURIComponent(query)}`);
    const data = await res.json();
    if (data.results && data.results.length > 0) {
      const topMatch = data.results[0];
      const ticker = topMatch.symbol;

      if (addToUniverse(ticker.toUpperCase())) {
        status.textContent = `Ajouté : ${ticker} (${topMatch.name})`;
      } else {
        status.textContent = `${ticker} est déjà présent dans l’univers.`;
      }
      input.value = '';
    } else {
      status.innerHTML = `<span class="text-rose-400">Aucun actif trouvé pour "${escapeHtml(query)}".</span>`;
    }
  } catch (err) {
    status.innerHTML = `<span class="text-rose-400">Erreur réseau : ${escapeHtml(err.message)}</span>`;
  }
}

async function triggerUniversalSearch() {
  const input = document.getElementById('universal-search-input');
  const container = document.getElementById('search-results-container');
  const query = input.value.trim();
  if (!query) return;

  const request = ++searchRequest;
  container.innerHTML = `
    <div class="text-center py-8 text-sky-400 text-xs">
      <i class="fa-solid fa-spinner fa-spin text-lg mb-2"></i>
      <p>Recherche multi-marchés pour "${escapeHtml(query)}"...</p>
    </div>
  `;

  try {
    const res = await fetch(`./api/tickers/search?query=${encodeURIComponent(query)}`);
    const data = await res.json();

    if (request !== searchRequest) return;
    if (!res.ok) throw new Error(apiError(data, 'Recherche indisponible.'));
    if (!data.results || data.results.length === 0) {
      container.innerHTML = `<p class="text-gray-500 text-center py-6 text-xs">Aucun actif trouvé pour "${escapeHtml(query)}". Vérifiez le ticker ou code ISIN.</p>`;
      return;
    }

    container.innerHTML = `
      <div class="overflow-x-auto rounded-xl border border-slate-800">
        <table class="w-full text-xs text-left text-gray-300">
          <thead class="bg-slate-950 text-gray-400 border-b border-slate-800">
            <tr>
              <th class="py-2.5 px-3">Ticker Symbole</th>
              <th class="py-2.5 px-3">Nom de l'Actif</th>
              <th class="py-2.5 px-3">Type</th>
              <th class="py-2.5 px-3">Place Boursière</th>
              <th class="py-2.5 px-3 text-right">Actions</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-slate-800 font-mono">
            ${data.results.map(item => `
              <tr class="hover:bg-slate-900/50">
                <td class="py-2 px-3 font-bold text-sky-400">${escapeHtml(item.symbol)}</td>
                <td class="py-2 px-3 text-white font-sans">${escapeHtml(item.name)}</td>
                <td class="py-2 px-3"><span class="px-2 py-0.5 rounded bg-slate-800 text-[10px] text-gray-300">${escapeHtml(item.type)}</span></td>
                <td class="py-2 px-3 text-gray-400">${escapeHtml(item.exchange)}</td>
                <td class="py-2 px-3 text-right">
                  <button type="button" data-add-ticker="${escapeHtml(item.symbol)}" class="px-2.5 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-semibold text-[11px] shadow transition">
                    + Ajouter
                  </button>
                </td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    `;
    container.querySelectorAll('[data-add-ticker]').forEach(button => {
      button.addEventListener('click', () => addTickerToStrategy(button.dataset.addTicker));
    });
  } catch (err) {
    if (request !== searchRequest) return;
    container.innerHTML = `<p class="text-rose-400 text-center py-6 text-xs">Erreur de recherche : ${escapeHtml(err.message)}</p>`;
  }
}

function handleUniversalSearch(e) {
  if (e.key === 'Enter') triggerUniversalSearch();
}

function addTickerToStrategy(ticker) {
  const added = addToUniverse(ticker.trim().toUpperCase());
  setFeedback(added ? `${ticker} a été ajouté à l’univers de simulation.` : `${ticker} est déjà présent dans l’univers.`);
}

// ==================== CATALOG & INDICATORS ====================

async function fetchIndicatorsCatalog() {
  try {
    const res = await fetch('./api/indicators');
    if (res.ok) indicatorsCatalog = await res.json();
  } catch (e) {
    console.error("Could not fetch indicator catalog:", e);
  }
}

function renderCatalogDocs() {
  const container = document.getElementById('indicators-catalog-container');
  if (!container || !indicatorsCatalog) return;

  container.innerHTML = Object.entries(indicatorsCatalog).map(([key, ind]) => `
    <div class="glass-card p-4 rounded-xl border border-slate-800 space-y-2 hover:border-slate-700 transition">
      <div class="flex items-center justify-between">
        <span class="text-[10px] font-bold px-2 py-0.5 rounded bg-purple-950 text-purple-400 border border-purple-800 uppercase">${escapeHtml(ind.category)}</span>
        <span class="text-xs font-mono text-gray-400 font-bold">${escapeHtml(ind.name)}</span>
      </div>
      <h4 class="text-xs font-bold text-white">${escapeHtml(ind.label)}</h4>
      <p class="text-[11px] text-gray-400 leading-relaxed">${escapeHtml(ind.description)}</p>
      <div class="pt-2 border-t border-slate-800 text-[10px] text-gray-500 font-mono">
        Paramètres : ${ind.params.map(p => `<span class="text-slate-300">${escapeHtml(p.label)} (${escapeHtml(p.default)})</span>`).join(', ') || 'Aucun'}
      </div>
    </div>
  `).join('');
}

// ==================== DYNAMIC RULES BUILDER (30+ INDICATORS) ====================

const defaultRuleOutputs = {
  macd: 'macd_diff', bbands: 'bb_pband', stoch: 'stoch_k', stoch_rsi: 'stochrsi_k',
};

function addEntryRuleRow(indicator = 'rsi', period = 14, operator = '<', threshold = 30) {
  return addRuleRow('entry', { indicator, params: { period }, operator, threshold });
}

function addExitRuleRow(indicator = 'rsi', period = 14, operator = '>', threshold = 70) {
  return addRuleRow('exit', { indicator, params: { period }, operator, threshold });
}

function addRuleRow(kind, rule) {
  const row = document.createElement('div');
  row.className = 'rule-row flex flex-wrap items-end gap-2 bg-slate-900 p-3 rounded-xl text-sm';
  const options = Object.entries(indicatorsCatalog).map(([id, indicator]) =>
    `<option value="${escapeHtml(id)}">${escapeHtml(indicator.label)}</option>`
  ).join('');
  row.innerHTML = `
    <label>Indicateur<select class="rule-indicator">${options}</select></label>
    <label>Condition<select class="rule-operator">
      <option value="&lt;">&lt;</option><option value="&lt;=">&le;</option>
      <option value="&gt;">&gt;</option><option value="&gt;=">&ge;</option>
    </select></label>
    <div class="rule-fields"></div>
    <button type="button" aria-label="Supprimer la règle" class="rule-remove" title="Supprimer la règle">
      <i class="fa-solid fa-trash-can" aria-hidden="true"></i>
    </button>`;
  const indicatorInput = row.querySelector('.rule-indicator');
  indicatorInput.value = rule.indicator;
  row.querySelector('.rule-operator').value = rule.operator;
  row.querySelector('.rule-remove').addEventListener('click', () => row.remove());
  const fields = row.querySelector('.rule-fields');
  const renderFields = (values = {}) => {
    const indicator = indicatorsCatalog[indicatorInput.value];
    if (!indicator) {
      fields.textContent = 'Catalogue indisponible.';
      return;
    }
    const output = values.output || defaultRuleOutputs[indicatorInput.value] || indicator.outputs[0].id;
    const outputs = indicator.outputs.map(item =>
      `<option value="${escapeHtml(item.id)}" ${item.id === output ? 'selected' : ''}>${escapeHtml(item.label)}</option>`
    ).join('');
    const params = indicator.params.map(param =>
      `<label>${escapeHtml(param.label)}<input type="number" data-param="${escapeHtml(param.id)}"
        min="${param.min}" max="${param.max}" step="${param.type === 'int' ? 1 : 'any'}"
        value="${values.params?.[param.id] ?? param.default}" required></label>`
    ).join('');
    const comparison = values.target_indicator
      ? `<label>Période de comparaison<input type="number" class="rule-target" min="2" max="500" step="1"
          value="${values.target_params.period}" required></label>`
      : `<label>Seuil<input type="number" class="rule-threshold" step="any"
          value="${values.threshold ?? 0}" required></label>`;
    fields.innerHTML = `${indicator.outputs.length > 1 ? `<label>Sortie<select class="rule-output">${outputs}</select></label>` : ''}
      ${params}${comparison}`;
  };
  renderFields(rule);
  indicatorInput.addEventListener('change', () => renderFields());
  document.getElementById(`${kind}-rules-container`).appendChild(row);
}

function readRules(kind) {
  return Array.from(document.querySelectorAll(`#${kind}-rules-container .rule-row`), row => {
    const indicator = row.querySelector('.rule-indicator').value;
    if (!indicatorsCatalog[indicator]) throw new Error('Le catalogue des indicateurs est indisponible.');
    const output = row.querySelector('.rule-output')?.value || indicatorsCatalog[indicator].outputs[0].id;
    const operator = row.querySelector('.rule-operator').value;
    for (const input of row.querySelectorAll('input')) {
      if (!input.reportValidity()) throw new Error('Vérifiez les paramètres de la règle.');
    }
    const params = Object.fromEntries([...row.querySelectorAll('[data-param]')].map(input =>
      [input.dataset.param, input.valueAsNumber]
    ));
    const target = row.querySelector('.rule-target');
    if (target) {
      return { indicator, output, operator, params, target_indicator: indicator, target_output: output,
        target_params: { period: target.valueAsNumber } };
    }
    return { indicator, output, operator, params, threshold: row.querySelector('.rule-threshold').valueAsNumber };
  });
}

function initializeDefaultRules() {
  const entryContainer = document.getElementById('entry-rules-container');
  const exitContainer = document.getElementById('exit-rules-container');
  if (entryContainer) entryContainer.innerHTML = '';
  if (exitContainer) exitContainer.innerHTML = '';

  addEntryRuleRow('rsi', 14, '<', 30);
  addExitRuleRow('rsi', 14, '>', 70);
}

// ==================== FIXED ASSETS BUILDER ====================

let fixedCounter = 0;

function addFixedAssetRow(ticker = '', weightPct = 0) {
  const container = document.getElementById('fixed-assets-container');
  if (!container) return;
  const id = `fixed-asset-${++fixedCounter}`;

  const row = document.createElement('div');
  row.id = id;
  row.className = "flex items-center gap-2 bg-slate-900/80 p-2 rounded-xl border border-slate-800 text-xs";
  row.innerHTML = `
    <input type="text" value="${escapeHtml(ticker)}" placeholder="Symbole" aria-label="Symbole" class="w-20 uppercase font-mono font-bold bg-slate-950 border border-slate-700 rounded px-2 py-1 text-white text-xs fixed-ticker">
    <input type="range" min="0" max="100" step="0.1" value="${weightPct}" aria-label="Ajuster le poids" oninput="this.closest('div[id]').querySelector('.fixed-num').value = this.value; updateFixedTotal()" class="flex-1 accent-sky-500 fixed-slider">
    <div class="flex items-center gap-1 w-14">
      <input type="number" min="0" max="100" step="0.1" value="${weightPct}" aria-label="Poids en pourcentage" oninput="syncSlider(this)" class="w-12 bg-slate-950 border border-slate-700 rounded px-1.5 py-1 text-white text-xs font-bold font-mono text-right fixed-num">
      <span class="text-gray-400">%</span>
    </div>
    <button type="button" aria-label="Supprimer cet actif" onclick="document.getElementById('${id}').remove(); updateFixedTotal();" class="text-gray-500 hover:text-rose-400 px-1">
      <i class="fa-solid fa-times"></i>
    </button>
  `;
  container.appendChild(row);
  updateFixedTotal();
}

function syncSlider(numInput) {
  const row = numInput.closest('div[id^="fixed-asset-"]');
  const slider = row.querySelector('.fixed-slider');
  slider.value = numInput.value;
  updateFixedTotal();
}

function updateFixedTotal() {
  const rows = document.querySelectorAll('#fixed-assets-container > div');
  let total = 0;
  rows.forEach(r => {
    total += r.querySelector('.fixed-num').valueAsNumber || 0;
  });

  const totalEl = document.getElementById('fixed-total-pct');
  if (totalEl) {
    total = Math.round(total * 10) / 10;
    totalEl.textContent = `${total}%`;
    totalEl.className = total === 100 ? "font-mono font-bold text-sm text-emerald-400" : "font-mono font-bold text-sm text-amber-400";
  }
}

function initializeDefaultFixedAssets() {
  const container = document.getElementById('fixed-assets-container');
  if (!container) return;
  container.innerHTML = '';
  addFixedAssetRow('SPY', 40);
  addFixedAssetRow('QQQ', 30);
  addFixedAssetRow('TLT', 20);
  addFixedAssetRow('GLD', 10);
}

// ==================== PRESET LOADERS ====================

function loadPresetUniverse(presetKey) {
  const textarea = document.getElementById('param-universe-tickers');
  const map = {
    tech_leaders_20: "AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA, AVGO, AMD, NFLX, ADBE, CRM, INTC, CSCO, QCOM, ORCL, IBM, TXN, NOW, AMAT",
    sp500_top_40: "AAPL, MSFT, NVDA, AMZN, GOOGL, META, BRK-B, LLY, AVGO, JPM, TSLA, UNH, V, PG, MA, COST, HD, JNJ, ABBV, WMT, BAC, KO, MRK, PEP, CVX, XOM, DIS, ADBE, MCD, CSCO, ACN, ABT, LIN, CRM, VZ, TMO, NFLX, AMD, NKE, INTC",
    etf_global_macro: "SPY, QQQ, IWM, EEM, VGK, TLT, IEF, LQD, HYG, GLD, SLV, DBC, VNQ",
    cac40_leaders: "MC.PA, OR.PA, RMS.PA, TTE.PA, AIR.PA, SAN.PA, SU.PA, BNP.PA, AI.PA, EL.PA, SAF.PA, CS.PA, DG.PA",
    crypto_top_15: "BTC-USD, ETH-USD, SOL-USD, BNB-USD, ADA-USD, XRP-USD, AVAX-USD, LINK-USD, DOT-USD, NEAR-USD, MATIC-USD, LTC-USD"
  };
  if (map[presetKey]) textarea.value = map[presetKey];
}

function applyPreset(name) {
  if (name === 'rsi_mean_reversion') {
    setMode('dynamic');
    loadPresetUniverse('tech_leaders_20');
    document.getElementById('preset-universe-select').value = 'tech_leaders_20';
    document.getElementById('param-max-positions').value = '3';
    document.getElementById('param-ranking-metric').value = 'rsi_asc';
    document.getElementById('param-stop-loss').value = '8';
    document.getElementById('param-take-profit').value = '20';
    initializeDefaultRules();
  } else if (name === 'tech_momentum') {
    setMode('dynamic');
    loadPresetUniverse('tech_leaders_20');
    document.getElementById('preset-universe-select').value = 'tech_leaders_20';
    document.getElementById('param-max-positions').value = '3';
    document.getElementById('param-ranking-metric').value = 'roc_desc';
    document.getElementById('param-stop-loss').value = '10';
    document.getElementById('param-take-profit').value = '';

    const entryContainer = document.getElementById('entry-rules-container');
    const exitContainer = document.getElementById('exit-rules-container');
    entryContainer.innerHTML = '';
    exitContainer.innerHTML = '';
    addEntryRuleRow('roc', 12, '>', 5);
    addExitRuleRow('roc', 12, '<', -2);
  } else if (name === 'fixed_all_weather') {
    setMode('fixed');
    const container = document.getElementById('fixed-assets-container');
    container.innerHTML = '';
    addFixedAssetRow('SPY', 30);
    addFixedAssetRow('TLT', 40);
    addFixedAssetRow('GLD', 15);
    addFixedAssetRow('DBC', 7.5);
    addFixedAssetRow('IWM', 7.5);
    document.getElementById('fixed-rebalance-freq').value = 'quarterly';
  } else if (name === 'crypto_swing') {
    setMode('dynamic');
    loadPresetUniverse('crypto_top_15');
    document.getElementById('preset-universe-select').value = 'crypto_top_15';
    document.getElementById('param-max-positions').value = '3';
    document.getElementById('param-ranking-metric').value = 'rsi_asc';
    document.getElementById('param-stop-loss').value = '12';
    document.getElementById('param-take-profit').value = '35';

    const entryContainer = document.getElementById('entry-rules-container');
    const exitContainer = document.getElementById('exit-rules-container');
    entryContainer.innerHTML = '';
    exitContainer.innerHTML = '';
    addEntryRuleRow('rsi', 14, '<', 35);
    addExitRuleRow('rsi', 14, '>', 75);
  }
}

// ==================== EXECUTE BACKTEST ====================

async function executeBacktest() {
  const btn = document.getElementById('btn-run-backtest');
  if (btn.disabled) return;
  setFeedback();
  const originalText = btn.innerHTML;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Simulation Quantitative en cours...`;
  btn.disabled = true;

  try {
    const startDate = document.getElementById('param-start-date').value;
    const endDate = document.getElementById('param-end-date').value;
    const capital = document.getElementById('param-capital').valueAsNumber;
    const benchmark = document.getElementById('param-benchmark').value;

    let payload = {
      mode: currentMode,
      start_date: startDate,
      end_date: endDate,
      initial_capital: capital,
      benchmark: benchmark,
      commission_pct: 0.0005,
      slippage_pct: 0.0002
    };

    if (currentMode === 'fixed') {
      const weights = new Map();
      for (const row of document.querySelectorAll('#fixed-assets-container > div')) {
        const ticker = row.querySelector('.fixed-ticker').value.trim().toUpperCase();
        const input = row.querySelector('.fixed-num');
        if (!ticker && (!input.value || input.valueAsNumber === 0)) continue;
        if (!ticker || !input.value || !input.reportValidity()) {
          throw new Error('Saisissez un symbole et un poids valide pour chaque ligne.');
        }
        if (weights.has(ticker)) throw new Error(`Le symbole ${ticker} figure plusieurs fois dans le portefeuille.`);
        weights.set(ticker, input.valueAsNumber / 100);
      }
      if (![...weights.values()].some(weight => weight > 0)) throw new Error('Ajoutez au moins un actif avec un poids positif.');
      payload.fixed_weights = Object.fromEntries(weights);
      payload.rebalance_freq = document.getElementById('fixed-rebalance-freq').value;
    } else {
      payload.universe = tickerList(document.getElementById('param-universe-tickers').value);
      payload.max_positions = Number(document.getElementById('param-max-positions').value);
      payload.ranking_metric = document.getElementById('param-ranking-metric').value;
      payload.entry_rules = readRules('entry');
      payload.exit_rules = readRules('exit');
      payload.stop_loss_pct = Number(document.getElementById('param-stop-loss').value) / 100 || null;
      payload.take_profit_pct = Number(document.getElementById('param-take-profit').value) / 100 || null;
    }

    const res = await fetch('./api/backtest/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    const data = await res.json();
    if (!res.ok) throw new Error(apiError(data, 'La simulation a échoué.'));

    currentBacktestResult = data;
    document.getElementById('results-display-area').classList.remove('hidden');
    renderWarnings('backtest-warnings', data.warnings || []);

    // Render results
    renderKPIs(data.metrics);
    renderCurrentResults();
    renderMonthlyReturns(data.metrics.monthly_returns);
    renderTradesLog(data.trades);
    setupQuantStatsReport(data.report_id);

    // Scroll smoothly to results
    document.getElementById('results-display-area').scrollIntoView({ behavior: 'smooth' });

  } catch (err) {
    setFeedback(`Simulation : ${err.message}`, true);
  } finally {
    btn.innerHTML = originalText;
    btn.disabled = false;
  }
}

// ==================== RENDERING RESULTS (CENTERED PLOTLY CHARTS) ====================

function renderKPIs(metrics) {
  if (!metrics) return;

  const totalReturn = document.getElementById('kpi-total-return');
  const benchReturn = document.getElementById('kpi-bench-return');
  totalReturn.textContent = `${metrics.total_return_pct > 0 ? '+' : ''}${metrics.total_return_pct}%`;
  totalReturn.className = `text-lg font-black ${metrics.total_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'} mt-0.5`;
  benchReturn.textContent = `vs SPY: ${metrics.benchmark_return_pct > 0 ? '+' : ''}${metrics.benchmark_return_pct}%`;

  document.getElementById('kpi-sharpe').textContent = metrics.sharpe_ratio;
  document.getElementById('kpi-sortino').textContent = `Sortino: ${metrics.sortino_ratio}`;

  document.getElementById('kpi-max-dd').textContent = `${metrics.max_drawdown_pct}%`;
  document.getElementById('kpi-calmar').textContent = `Calmar: ${metrics.calmar_ratio}`;
  document.getElementById('drawdown-legend-label').textContent = `Max Drawdown : ${metrics.max_drawdown_pct}%`;

  document.getElementById('kpi-cagr').textContent = `${metrics.cagr_pct > 0 ? '+' : ''}${metrics.cagr_pct}%`;
  document.getElementById('kpi-volatility').textContent = `Vol: ${metrics.annualized_volatility_pct}%`;

  document.getElementById('kpi-winrate').textContent = `${metrics.win_rate_pct}%`;
  document.getElementById('kpi-trades-count').textContent = `${metrics.closed_trades} clôturés`;

  document.getElementById('kpi-profit-factor').textContent = metrics.profit_factor;
  document.getElementById('kpi-var').textContent = `${metrics.var_95_pct}%`;
  document.getElementById('kpi-cvar').textContent = `CVaR: ${metrics.cvar_95_pct}%`;

  document.getElementById('kpi-final-equity').textContent = `$${metrics.final_equity.toLocaleString('fr-FR')}`;
  document.getElementById('kpi-pnl-total').textContent = `PnL: ${metrics.total_pnl >= 0 ? '+' : ''}$${metrics.total_pnl.toLocaleString('fr-FR')}`;

  document.getElementById('subtab-trades-badge').textContent = `${metrics.total_trades}`;
}

function renderCurrentResults() {
  if (!currentBacktestResult) return;
  if (currentResultsSubTab === 'charts') renderEquityAndDrawdownCharts();
  else if (currentResultsSubTab === 'allocations') renderAllocationsChart();
  else if (currentResultsSubTab === 'matrix') renderMonthlyReturns(currentBacktestResult.metrics.monthly_returns);
  else if (currentResultsSubTab === 'trades') renderTradesLog(currentBacktestResult.trades);
}

function renderEquityAndDrawdownCharts() {
  if (!currentBacktestResult) return;

  const dates = currentBacktestResult.dates;
  const eqContainer = document.getElementById('plotly-equity-container');
  const ddContainer = document.getElementById('plotly-drawdown-container');

  // Enforce centered block width on containers
  eqContainer.className = "w-full h-80 chart-container-center";
  ddContainer.className = "w-full h-48 chart-container-center";
  eqContainer.innerHTML = '';
  ddContainer.innerHTML = '';

  // 1. Equity Curve
  const tracePortfolio = {
    x: dates,
    y: currentBacktestResult.equity,
    name: 'Portefeuille Stratégie',
    type: 'scatter',
    mode: 'lines',
    line: { color: '#54dfc3', width: 2.5 }
  };
  const traceBenchmark = {
    x: dates,
    y: currentBacktestResult.benchmark_equity,
    name: 'Benchmark (SPY)',
    type: 'scatter',
    mode: 'lines',
    line: { color: '#878e8a', width: 1.5, dash: 'dot' }
  };

  const layoutEq = {
    autosize: true,
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    font: { color: '#a7afab', family: '-apple-system, sans-serif' },
    margin: { l: 65, r: 35, t: 15, b: 35 },
    xaxis: { gridcolor: '#2d3331', zerolinecolor: '#334155' },
    yaxis: { gridcolor: '#2d3331', zerolinecolor: '#334155', tickprefix: '$' },
    legend: { orientation: 'h', y: 1.14, x: 0 },
    hovermode: 'x unified'
  };

  Plotly.newPlot(eqContainer, [tracePortfolio, traceBenchmark], layoutEq, { responsive: true, displayModeBar: false })
    .then(() => Plotly.Plots.resize(eqContainer));

  // 2. Drawdown Underwater Chart
  const ddValues = currentBacktestResult.metrics.drawdown_series;
  const traceDD = {
    x: dates,
    y: ddValues,
    name: 'Drawdown (%)',
    type: 'scatter',
    mode: 'lines',
    fill: 'tozeroy',
    fillcolor: 'rgba(244, 63, 94, 0.22)',
    line: { color: '#f6f7f5', width: 1.5 }
  };

  const layoutDD = {
    autosize: true,
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    font: { color: '#a7afab', family: '-apple-system, sans-serif' },
    margin: { l: 65, r: 35, t: 10, b: 35 },
    xaxis: { gridcolor: '#2d3331' },
    yaxis: { gridcolor: '#2d3331', ticksuffix: '%' },
    hovermode: 'x unified'
  };

  Plotly.newPlot(ddContainer, [traceDD], layoutDD, { responsive: true, displayModeBar: false })
    .then(() => Plotly.Plots.resize(ddContainer));
}

function renderAllocationsChart() {
  if (!currentBacktestResult) return;
  const container = document.getElementById('plotly-allocations-container');
  const timeline = currentBacktestResult.allocations_timeline || [];
  if (timeline.length === 0) return;

  container.className = "w-full h-80 chart-container-center";
  container.innerHTML = '';

  const allSymbols = new Set();
  timeline.forEach(t => Object.keys(t.weights).forEach(s => allSymbols.add(s)));

  const dates = timeline.map(t => t.date);
  const traces = Array.from(allSymbols).map(sym => ({
    x: dates,
    y: timeline.map(t => (t.weights[sym] || 0) * 100.0),
    name: sym,
    stackgroup: 'one',
    type: 'scatter',
    mode: 'none'
  }));

  const layout = {
    autosize: true,
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    font: { color: '#a7afab', family: '-apple-system, sans-serif' },
    margin: { l: 65, r: 35, t: 15, b: 35 },
    xaxis: { gridcolor: '#2d3331' },
    yaxis: { gridcolor: '#2d3331', ticksuffix: '%', range: [0, 100] },
    legend: { orientation: 'h', y: 1.15, x: 0 },
    hovermode: 'x unified'
  };

  Plotly.newPlot(container, traces, layout, { responsive: true, displayModeBar: false })
    .then(() => Plotly.Plots.resize(container));
}

function renderMonthlyReturns(matrix) {
  const container = document.getElementById('monthly-returns-container');
  if (!matrix || Object.keys(matrix).length === 0) {
    container.innerHTML = `<p class="text-gray-500 text-center py-6 text-xs">Aucune donnée mensuelle disponible.</p>`;
    return;
  }

  const months = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"];
  const years = Object.keys(matrix).sort().reverse();

  let html = `
    <table class="w-full text-[11px] text-center border-collapse">
      <thead class="text-gray-400 bg-slate-950 border-b border-slate-800">
        <tr>
          <th class="py-2 px-2 font-semibold text-left">Année</th>
          ${months.map(m => `<th class="py-2 px-1 font-semibold">${m}</th>`).join('')}
          <th class="py-2 px-2 font-bold text-sky-400">YTD</th>
        </tr>
      </thead>
      <tbody class="divide-y divide-slate-800/60 font-mono">
  `;

  years.forEach(year => {
    const row = matrix[year];
    html += `<tr><td class="py-2 px-2 font-bold text-gray-300 text-left">${escapeHtml(year)}</td>`;
    months.forEach(m => {
      const val = row[m] || 0.0;
      let colorClass = "text-gray-500";
      if (val > 0) colorClass = "text-emerald-400 font-semibold bg-emerald-950/25";
      else if (val < 0) colorClass = "text-rose-400 font-semibold bg-rose-950/25";
      html += `<td class="py-2 px-1 ${colorClass}">${val !== 0.0 ? val.toFixed(1) + '%' : '-'}</td>`;
    });
    const ytd = row.YTD || 0.0;
    const ytdColor = ytd >= 0 ? "text-emerald-300 font-bold bg-emerald-950/40" : "text-rose-300 font-bold bg-rose-950/40";
    html += `<td class="py-2 px-2 ${ytdColor}">${ytd.toFixed(1)}%</td></tr>`;
  });

  html += `</tbody></table>`;
  container.innerHTML = html;
}

let cachedTradesList = [];

function renderTradesLog(trades) {
  cachedTradesList = trades || [];
  filterTradesTable('');
}

function filterTradesTable(query) {
  const container = document.getElementById('trades-table-container');
  query = (query || '').trim().toUpperCase();

  const filtered = cachedTradesList.filter(t => {
    if (!query) return true;
    return t.ticker.toUpperCase().includes(query) || t.type.toUpperCase().includes(query) || (t.reason && t.reason.toUpperCase().includes(query));
  });

  if (filtered.length === 0) {
    container.innerHTML = `<p class="text-gray-500 text-center py-6 text-xs">Aucune transaction trouvée.</p>`;
    return;
  }

  let html = `
    <table class="w-full text-[11px] text-left border-collapse">
      <thead class="text-gray-400 bg-slate-950 border-b border-slate-800 sticky top-0">
        <tr>
          <th class="py-2 px-3">Date</th>
          <th class="py-2 px-3">Actif</th>
          <th class="py-2 px-3">Type</th>
          <th class="py-2 px-3">Prix</th>
          <th class="py-2 px-3">Volume ($)</th>
          <th class="py-2 px-3">PnL Réalisé</th>
          <th class="py-2 px-3">Motif / Signal</th>
        </tr>
      </thead>
      <tbody class="divide-y divide-slate-800/80 font-mono">
  `;

  [...filtered].reverse().slice(0, 100).forEach(t => {
    const isBuy = t.type === 'ACHAT';
    const typeBadge = isBuy
      ? `<span class="px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-400 border border-emerald-800 text-[10px]">ACHAT</span>`
      : `<span class="px-1.5 py-0.5 rounded bg-rose-950 text-rose-400 border border-rose-800 text-[10px]">VENTE</span>`;

    let pnlStr = '-';
    if (!isBuy && t.pnl !== undefined) {
      const pnlColor = t.pnl >= 0 ? 'text-emerald-400' : 'text-rose-400';
      pnlStr = `<span class="${pnlColor} font-bold">${t.pnl > 0 ? '+' : ''}$${t.pnl.toFixed(2)} (${t.pnl_pct.toFixed(1)}%)</span>`;
    }

    html += `
      <tr class="hover:bg-slate-900/50">
        <td class="py-2 px-3 text-gray-400">${escapeHtml(t.date)}</td>
        <td class="py-2 px-3 font-bold text-white">${escapeHtml(t.ticker)}</td>
        <td class="py-2 px-3">${typeBadge}</td>
        <td class="py-2 px-3 text-gray-300">$${t.price}</td>
        <td class="py-2 px-3 text-gray-400">$${t.value ? t.value.toLocaleString('fr-FR') : '-'}</td>
        <td class="py-2 px-3">${pnlStr}</td>
        <td class="py-2 px-3 text-gray-400 font-sans truncate max-w-[200px]" title="${escapeHtml(t.reason)}">${escapeHtml(t.reason)}</td>
      </tr>
    `;
  });

  html += `</tbody></table>`;
  container.innerHTML = html;
}

// ==================== QUANTSTATS INTEGRATION ====================

function loadQuantStatsReport(reportId) {
  currentReportId = reportId || null;
  const iframe = document.getElementById('quantstats-iframe');
  iframe.src = currentReportId ? `./api/report/${encodeURIComponent(currentReportId)}` : 'about:blank';
  document.getElementById('quantstats-placeholder').classList.toggle('hidden', Boolean(currentReportId));
  document.getElementById('quantstats-open').classList.toggle('hidden', !currentReportId);
}

function setupQuantStatsReport(reportId) {
  const container = document.getElementById('subtab-quick-qs-link');
  container.replaceChildren();
  loadQuantStatsReport(reportId);
  if (!reportId) return;
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'secondary-action';
  button.textContent = 'Voir le rapport QuantStats';
  button.addEventListener('click', () => {
    loadQuantStatsReport(reportId);
    switchTab('quantstats');
  });
  container.append(button);
}

function openReportInNewTab() {
  if (currentReportId) window.open(`./api/report/${encodeURIComponent(currentReportId)}`, '_blank', 'noopener');
}

// ==================== MULTI-STRATEGY SOLVER & DETAIL MODAL ====================

function setSolverStrategyType(stype) {
  currentSolverStrategyType = stype;
  const types = ['rsi_grid', 'ma_cross_grid', 'macd_grid', 'bbands_grid', 'momentum_roc_grid', 'best_assets'];
  types.forEach(t => {
    const btn = document.getElementById(`solver-type-btn-${t}`);
    if (btn) {
      if (t === stype) {
        btn.className = "px-3 py-1.5 rounded-lg bg-sky-600 text-white font-semibold shadow";
      } else {
        btn.className = "px-3 py-1.5 rounded-lg text-gray-400 hover:text-white font-semibold";
      }
    }
  });

  renderSolverParamsInputs(stype);
}

function renderSolverParamsInputs(stype) {
  const container = document.getElementById('solver-dynamic-params-container');
  if (!container) return;

  if (stype === 'rsi_grid') {
    container.innerHTML = `
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Périodes RSI</label>
        <input type="text" id="solver-rsi-periods" value="7, 14, 21" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Seuils Achat (Survendu)</label>
        <input type="text" id="solver-buy-th" value="25, 30, 35" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Seuils Vente (Suracheté)</label>
        <input type="text" id="solver-sell-th" value="65, 70, 75" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Max Actifs Détenus (K)</label>
        <input type="text" id="solver-max-pos" value="2, 3, 5" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
    `;
  } else if (stype === 'ma_cross_grid') {
    container.innerHTML = `
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Périodes Fast MA</label>
        <input type="text" id="solver-fast-ma" value="10, 20, 50" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Périodes Slow MA</label>
        <input type="text" id="solver-slow-ma" value="50, 100, 200" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Type de Moyenne</label>
        <select id="solver-ma-type" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white">
          <option value="ema" selected>EMA (Exponentielle)</option>
          <option value="sma">SMA (Simple)</option>
        </select>
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Max Actifs Détenus (K)</label>
        <input type="text" id="solver-max-pos" value="2, 3, 5" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
    `;
  } else if (stype === 'macd_grid') {
    container.innerHTML = `
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Périodes Fast MACD</label>
        <input type="text" id="solver-fast-macd" value="8, 12" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Périodes Slow MACD</label>
        <input type="text" id="solver-slow-macd" value="21, 26" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Périodes Signal</label>
        <input type="text" id="solver-sig-macd" value="5, 9" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Max Actifs Détenus</label>
        <input type="text" id="solver-max-pos" value="2, 3" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
    `;
  } else if (stype === 'bbands_grid') {
    container.innerHTML = `
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Périodes Bandes Bollinger</label>
        <input type="text" id="solver-bb-periods" value="14, 20" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Écarts-Types (Std Dev)</label>
        <input type="text" id="solver-bb-devs" value="1.5, 2.0, 2.5" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Déclencheur %B</label>
        <input type="text" value="Achat < 0.15 / Vente > 0.85" disabled class="w-full bg-slate-900 border border-slate-800 rounded-lg p-2 text-gray-400">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Max Actifs Détenus</label>
        <input type="text" id="solver-max-pos" value="2, 3" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
    `;
  } else if (stype === 'momentum_roc_grid') {
    container.innerHTML = `
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Périodes ROC (Jours)</label>
        <input type="text" id="solver-roc-periods" value="5, 12, 21" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Seuils ROC Entrée (%)</label>
        <input type="text" id="solver-roc-ths" value="2.0, 5.0, 8.0" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Sortie en Position</label>
        <input type="text" value="ROC < 0% (Perte de Momentum)" disabled class="w-full bg-slate-900 border border-slate-800 rounded-lg p-2 text-gray-400">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Max Actifs Détenus</label>
        <input type="text" id="solver-max-pos" value="2, 3, 5" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white font-mono">
      </div>
    `;
  } else if (stype === 'best_assets') {
    container.innerHTML = `
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Critère de Sélection</label>
        <select id="solver-asset-criterion" class="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-white">
          <option value="rsi">RSI Mean Reversion (Survendu &lt; 35)</option>
          <option value="ma_cross">Croisement EMA (20 > 50 Golden Cross)</option>
          <option value="momentum">Momentum Fort (ROC 12 > +5%)</option>
        </select>
      </div>
      <div class="sm:col-span-3">
        <label class="block text-gray-400 mb-1 font-semibold">Description du Solver d'Actifs</label>
        <p class="text-gray-300 bg-slate-950 p-2 rounded-lg border border-slate-800 text-xs">
          Teste individuellement chaque actif de votre univers sur 10-20 ans pour ce critère et sélectionne automatiquement le meilleur panier d'actifs gagnant.
        </p>
      </div>
    `;
  }
}

async function executeSolver() {
  const btn = document.getElementById('btn-run-solver');
  if (btn.disabled) return;
  setFeedback();
  const originalText = btn.innerHTML;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Résolution du Solver en cours...`;
  btn.disabled = true;

  try {
    const rawTickers = document.getElementById('param-universe-tickers').value;
    const universe = tickerList(rawTickers);
    const startDate = document.getElementById('param-start-date').value;
    const endDate = document.getElementById('param-end-date').value;
    const objective = document.getElementById('solver-objective').value;
    const trainRatioPercent = Number(document.getElementById('solver-train-ratio').value);
    if (!Number.isFinite(trainRatioPercent) || trainRatioPercent < 50 || trainRatioPercent > 90) {
      throw new Error('La part entraînement doit être comprise entre 50 % et 90 %.');
    }
    const capital = document.getElementById('param-capital').valueAsNumber;

    let paramsConfig = {};

    if (currentSolverStrategyType === 'rsi_grid') {
      paramsConfig.rsi_periods = document.getElementById('solver-rsi-periods').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
      paramsConfig.rsi_buy_thresholds = document.getElementById('solver-buy-th').value.split(',').map(s => parseFloat(s.trim())).filter(n => !isNaN(n));
      paramsConfig.rsi_sell_thresholds = document.getElementById('solver-sell-th').value.split(',').map(s => parseFloat(s.trim())).filter(n => !isNaN(n));
      paramsConfig.max_positions_list = document.getElementById('solver-max-pos').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
    } else if (currentSolverStrategyType === 'ma_cross_grid') {
      paramsConfig.fast_periods = document.getElementById('solver-fast-ma').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
      paramsConfig.slow_periods = document.getElementById('solver-slow-ma').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
      paramsConfig.ma_type = document.getElementById('solver-ma-type').value;
      paramsConfig.max_positions_list = document.getElementById('solver-max-pos').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
    } else if (currentSolverStrategyType === 'macd_grid') {
      paramsConfig.fast_list = document.getElementById('solver-fast-macd').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
      paramsConfig.slow_list = document.getElementById('solver-slow-macd').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
      paramsConfig.signal_list = document.getElementById('solver-sig-macd').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
      paramsConfig.max_positions_list = document.getElementById('solver-max-pos').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
    } else if (currentSolverStrategyType === 'bbands_grid') {
      paramsConfig.periods = document.getElementById('solver-bb-periods').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
      paramsConfig.std_devs = document.getElementById('solver-bb-devs').value.split(',').map(s => parseFloat(s.trim())).filter(n => !isNaN(n));
      paramsConfig.max_positions_list = document.getElementById('solver-max-pos').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
    } else if (currentSolverStrategyType === 'momentum_roc_grid') {
      paramsConfig.roc_periods = document.getElementById('solver-roc-periods').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
      paramsConfig.roc_thresholds = document.getElementById('solver-roc-ths').value.split(',').map(s => parseFloat(s.trim())).filter(n => !isNaN(n));
      paramsConfig.max_positions_list = document.getElementById('solver-max-pos').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
    } else if (currentSolverStrategyType === 'best_assets') {
      paramsConfig.criterion_type = document.getElementById('solver-asset-criterion').value;
    }

    const payload = {
      solver_type: currentSolverStrategyType,
      universe: universe,
      start_date: startDate,
      end_date: endDate,
      initial_capital: capital,
      objective: objective,
      train_ratio: trainRatioPercent / 100,
      benchmark: document.getElementById('param-benchmark').value,
      params_config: paramsConfig
    };

    const res = await fetch('./api/solver/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    const data = await res.json();
    if (!res.ok) throw new Error(apiError(data, 'L’optimisation a échoué.'));

    solverRequest = payload;
    currentSolverResults = data.data;
    renderSolverResults(data.data);
    renderWarnings('solver-warnings', data.warnings || []);

  } catch (err) {
    setFeedback(`Optimiseur : ${err.message}`, true);
  } finally {
    btn.innerHTML = originalText;
    btn.disabled = false;
  }
}

function renderSolverResults(solverData) {
  const section = document.getElementById('solver-results-section');
  const winner = solverData.best_combination || solverData.top_10?.[0];
  section.classList.toggle('hidden', !winner);
  solverWinnerData = null;
  if (!winner) {
    setFeedback('Aucun résultat admissible. Élargissez la période ou adaptez les paramètres.');
    return;
  }
  document.getElementById('solver-apply-winner').classList.toggle('hidden', solverData.solver_type === 'best_assets');
  solverWinnerData = { solver_type: solverData.solver_type, ...winner };

  const winnerBadge = document.getElementById('solver-winner-badge');
  const winnerDesc = document.getElementById('solver-winner-desc');

  if (solverData.solver_type === 'best_assets') {
    winnerBadge.textContent = `Actifs les mieux classés : ${solverData.best_basket_top5.join(', ')}`;
    winnerDesc.textContent = `${winner.ticker} · score d’entraînement (${solverData.objective}) : ${winner.score}`;
  } else {
    const val = winner.validation || {};
    const oosText = val.test_score !== undefined ? ` | Test (OOS): ${val.test_score}` : '';
    winnerBadge.textContent = `Score Train (${solverData.objective}) : ${winner.score}${oosText}`;
    
    let desc = winner.display_name || JSON.stringify(winner.params);
    if (val.overfitting_warning) {
      desc += ` ⚠️ ${val.warning_message}`;
    }
    winnerDesc.textContent = desc;
  }

  const tbody = document.getElementById('solver-leaderboard-body');
  tbody.innerHTML = (solverData.top_10 || []).map((item, idx) => `
    <tr class="hover:bg-slate-900/60 font-mono">
      <td class="py-2.5 px-3 font-bold ${idx === 0 ? 'text-amber-400' : 'text-gray-400'}">#${idx + 1}</td>
      <td class="py-2.5 px-3 font-semibold text-white font-sans flex items-center gap-1.5">
        <span>${escapeHtml(item.display_name || item.ticker || JSON.stringify(item.params))}</span>
        <span class="text-[10px] text-sky-400 hover:underline"><i class="fa-solid fa-chart-line ml-1"></i></span>
      </td>
      <td class="py-2.5 px-3 font-bold text-sky-400">${item.sharpe_ratio}</td>
      <td class="py-2.5 px-3 font-bold ${item.total_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}">${item.total_return_pct > 0 ? '+' : ''}${item.total_return_pct}%</td>
      <td class="py-2.5 px-3 text-purple-400">${item.cagr_pct ? item.cagr_pct + '%' : '-'}</td>
      <td class="py-2.5 px-3 text-rose-400">${item.max_drawdown_pct}%</td>
      <td class="py-2.5 px-3 text-gray-300">${item.calmar_ratio || '-'}</td>
      <td class="py-2.5 px-3 text-amber-300">${item.win_rate_pct}%</td>
      <td class="py-2.5 px-3 text-gray-400">${item.total_trades}</td>
      <td class="py-2.5 px-3 text-right">
        <button onclick="openSolverDetailModal(${idx});" class="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-sky-300 text-[10px] font-semibold border border-slate-700">
          Détail
        </button>
      </td>
    </tr>
  `).join('');

  section.scrollIntoView({ behavior: 'smooth' });
}

function openSolverDetailModal(comboIndex) {
  if (!currentSolverResults) return;
  const list = currentSolverResults.top_10 || [];
  const combo = list[comboIndex] || currentSolverResults.best_combination;
  if (!combo) return;

  activeModalCombo = combo;

  document.getElementById('modal-strategy-title').textContent = combo.display_name || combo.ticker || "Stratégie Solver";
  document.getElementById('modal-strategy-params').textContent = combo.params ? JSON.stringify(combo.params) : "Panier d'actifs";

  document.getElementById('modal-stat-sharpe').textContent = combo.sharpe_ratio;
  document.getElementById('modal-stat-return').textContent = `${combo.total_return_pct >= 0 ? '+' : ''}${combo.total_return_pct}%`;
  document.getElementById('modal-stat-cagr').textContent = `${combo.cagr_pct || 0}%`;
  document.getElementById('modal-stat-drawdown').textContent = `${combo.max_drawdown_pct}%`;
  document.getElementById('modal-stat-winrate').textContent = `${combo.win_rate_pct}%`;
  document.getElementById('modal-stat-trades').textContent = combo.total_trades;

  // Render modal equity curve if sampled series is present
  const modalPlot = document.getElementById('modal-plotly-container');
  if (combo.sampled_dates && combo.sampled_equity) {
    const traceStrat = {
      x: combo.sampled_dates,
      y: combo.sampled_equity,
      name: 'Stratégie Testée',
      type: 'scatter',
      mode: 'lines',
      line: { color: '#54dfc3', width: 2.5 }
    };
    const traceBench = {
      x: combo.sampled_dates,
      y: combo.sampled_bench || [],
      name: 'Benchmark (SPY)',
      type: 'scatter',
      mode: 'lines',
      line: { color: '#878e8a', width: 1.5, dash: 'dot' }
    };
    const layoutModal = {
      autosize: true,
      paper_bgcolor: 'transparent',
      plot_bgcolor: 'transparent',
      font: { color: '#a7afab', family: '-apple-system, sans-serif' },
      margin: { l: 65, r: 25, t: 15, b: 35 },
      xaxis: { gridcolor: '#2d3331' },
      yaxis: { gridcolor: '#2d3331', tickprefix: '$' },
      legend: { orientation: 'h', y: 1.15, x: 0 },
      hovermode: 'x unified'
    };
    Plotly.newPlot(modalPlot, [traceStrat, traceBench], layoutModal, { responsive: true, displayModeBar: false })
      .then(() => Plotly.Plots.resize(modalPlot));
  } else {
    modalPlot.innerHTML = `<p class="text-gray-500 text-center py-10 text-xs">Aperçu rapide de courbe synthétique non disponible pour cet actif.</p>`;
  }

  // Render Assets Breakdown (Quels actifs ont été gardés, vendus, etc.)
  const assetsContainer = document.getElementById('modal-assets-summary-container');
  const summary = combo.assets_summary || [];
  if (summary.length > 0) {
    assetsContainer.innerHTML = summary.map(a => {
      const isClosed = a.status.includes('VENDU') || a.status.includes('CLÔTURÉ');
      const badgeColor = isClosed ? 'bg-slate-800 text-gray-300 border-slate-700' : 'bg-emerald-950 text-emerald-300 border-emerald-700';
      const pnlColor = a.total_pnl >= 0 ? 'text-emerald-400' : 'text-rose-400';
      return `
        <div class="p-2.5 rounded-xl border border-slate-800 bg-slate-900/90 space-y-1">
          <div class="flex items-center justify-between">
            <span class="font-bold text-white font-mono">${escapeHtml(a.ticker)}</span>
            <span class="text-[9px] px-1.5 py-0.5 rounded border ${badgeColor} font-semibold">${escapeHtml(a.status)}</span>
          </div>
          <div class="flex items-center justify-between text-[10px] text-gray-400 font-mono">
            <span>Achats: ${a.buys} | Ventes: ${a.sells}</span>
          </div>
          <div class="text-[11px] font-bold font-mono ${pnlColor}">
            PnL: ${a.total_pnl >= 0 ? '+' : ''}$${a.total_pnl}
          </div>
        </div>
      `;
    }).join('');
  } else {
    assetsContainer.innerHTML = `<p class="text-gray-500 text-center col-span-full py-2 text-xs">Actif évalué en mode solo : ${escapeHtml(combo.ticker || 'N/A')}</p>`;
  }

  // Render Trades Executed Table
  const tradesContainer = document.getElementById('modal-trades-table-container');
  const trades = combo.trades || [];
  document.getElementById('modal-trades-badge').textContent = `${trades.length} trades récents`;

  if (trades.length > 0) {
    tradesContainer.innerHTML = `
      <table class="w-full text-[11px] text-left border-collapse">
        <thead class="bg-slate-950 text-gray-400 border-b border-slate-800 sticky top-0 font-mono">
          <tr>
            <th class="py-1.5 px-2">Date</th>
            <th class="py-1.5 px-2">Actif</th>
            <th class="py-1.5 px-2">Type</th>
            <th class="py-1.5 px-2">Prix</th>
            <th class="py-1.5 px-2">PnL</th>
            <th class="py-1.5 px-2">Motif</th>
          </tr>
        </thead>
        <tbody class="divide-y divide-slate-800/80 font-mono">
          ${[...trades].reverse().map(t => `
            <tr>
              <td class="py-1 px-2 text-gray-400">${escapeHtml(t.date)}</td>
              <td class="py-1 px-2 font-bold text-white">${escapeHtml(t.ticker)}</td>
              <td class="py-1 px-2">${t.type === 'ACHAT' ? '<span class="text-emerald-400 font-bold">ACHAT</span>' : '<span class="text-rose-400 font-bold">VENTE</span>'}</td>
              <td class="py-1 px-2 text-gray-300">$${t.price}</td>
              <td class="py-1 px-2 ${t.pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'}">${t.pnl ? (t.pnl > 0 ? '+' : '') + '$' + t.pnl : '-'}</td>
              <td class="py-1 px-2 text-gray-400 font-sans truncate max-w-[150px]">${escapeHtml(t.reason)}</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    `;
  } else {
    tradesContainer.innerHTML = `<p class="text-gray-500 text-center py-4 text-xs">Aucun ordre spécifique enregistré dans l'échantillon.</p>`;
  }

  const modal = document.getElementById('solver-detail-modal');
  modal.returnFocus = document.activeElement;
  document.getElementById('solver-apply-detail').classList.toggle('hidden', currentSolverResults.solver_type === 'best_assets');
  modal.classList.remove('hidden');
  modal.querySelector('[aria-label="Fermer le détail"]').focus();
}

function closeSolverDetailModal() {
  const modal = document.getElementById('solver-detail-modal');
  modal.classList.add('hidden');
  modal.returnFocus?.focus();
}

function applyCurrentModalCombo() {
  if (!activeModalCombo) return;
  closeSolverDetailModal();
  applySolverWinner({ solver_type: currentSolverResults.solver_type, ...activeModalCombo });
}

function applySolverWinner(winner = solverWinnerData) {
  if (!winner?.params || !solverRequest) return;
  const p = winner.params;
  const type = winner.solver_type;
  const periodRule = (indicator, period, operator, threshold) => (
    { indicator, params: { period }, operator, threshold }
  );
  const maRule = operator => ({
    indicator: p.ma_type.toLowerCase(), params: { period: p.fast_period }, operator,
    target_indicator: p.ma_type.toLowerCase(), target_params: { period: p.slow_period }
  });
  const macdRule = operator => ({
    indicator: 'macd', params: { fast: p.fast, slow: p.slow, signal: p.signal }, operator, threshold: 0
  });
  const bollingerRule = (operator, threshold) => ({
    indicator: 'bbands', params: { period: p.period, std_dev: p.std_dev }, operator, threshold
  });
  const config = {
    rsi_grid: () => ['rsi_asc', periodRule('rsi', p.rsi_period, '<', p.rsi_buy_threshold), periodRule('rsi', p.rsi_period, '>', p.rsi_sell_threshold)],
    ma_cross_grid: () => ['roc_desc', maRule('>'), maRule('<')],
    macd_grid: () => ['roc_desc', macdRule('>'), macdRule('<')],
    bbands_grid: () => ['rsi_asc', bollingerRule('<', 0.20), bollingerRule('>', 0.80)],
    momentum_roc_grid: () => ['roc_desc', periodRule('roc', p.roc_period, '>', p.roc_threshold), periodRule('roc', p.roc_period, '<', 0)],
  };
  if (!config[type]) return;
  const [ranking, entry, exit] = config[type]();
  switchTab('backtest');
  setMode('dynamic');
  const fields = {
    'param-universe-tickers': solverRequest.universe.join(', '), 'param-start-date': solverRequest.start_date,
    'param-end-date': solverRequest.end_date, 'param-capital': solverRequest.initial_capital,
    'param-benchmark': solverRequest.benchmark, 'param-max-positions': p.max_positions,
    'param-ranking-metric': ranking, 'param-stop-loss': '', 'param-take-profit': '',
    'preset-universe-select': ''
  };
  Object.entries(fields).forEach(([id, value]) => { document.getElementById(id).value = value; });
  document.getElementById('entry-rules-container').replaceChildren();
  document.getElementById('exit-rules-container').replaceChildren();
  addRuleRow('entry', entry);
  addRuleRow('exit', exit);
  executeBacktest();
}

// ============================================================
// QBOT INSTITUTIONAL MODULES (UFund-Me/Qbot)
// ============================================================

let currentQbotSubTab = 'mfm';
let currentScreenerData = [];
let currentQbotClassicStrategyId = 'turtle_donchian';
let currentQbotMfmResult = null;
let currentQbotClassicResult = null;

function switchQbotSubTab(subTabId) {
  currentQbotSubTab = subTabId;
  const panels = ['mfm', 'screener', 'classic'];
  panels.forEach(p => {
    const el = document.getElementById(`qbot-subtab-panel-${p}`);
    const btn = document.getElementById(`qbot-subtab-btn-${p}`);
    if (el) el.classList.toggle('hidden', p !== subTabId);
    if (btn) {
      if (p === subTabId) {
        btn.className = "px-3.5 py-1.5 rounded-lg bg-fuchsia-600 text-white transition shadow flex items-center gap-1.5";
      } else {
        btn.className = "px-3.5 py-1.5 rounded-lg text-gray-400 hover:text-white transition flex items-center gap-1.5";
      }
    }
  });

}

// ----------------- MFM Factor Weights -----------------

function updateQbotWeightDisplay(factorKey) {
  const slider = document.getElementById(`qbot-slider-${factorKey}`);
  const label = document.getElementById(`weight-val-${factorKey}`);
  if (slider && label) {
    label.innerText = `${slider.value}%`;
  }
}

function resetQbotFactorWeights() {
  const defaults = { momentum: 35, trend: 20, lowvol: 15, mfi: 15, reversion: 15 };
  Object.entries(defaults).forEach(([k, v]) => {
    const slider = document.getElementById(`qbot-slider-${k}`);
    const label = document.getElementById(`weight-val-${k}`);
    if (slider) slider.value = v;
    if (label) label.innerText = `${v}%`;
  });
}

async function executeQbotMFM() {
  const btn = document.getElementById('btn-run-qbot-mfm');
  btn.disabled = true;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Calcul Multi-Facteurs Qbot en cours...`;

  try {
    const universeStr = document.getElementById('qbot-mfm-universe').value;
    const universe = tickerList(universeStr);
    const topK = parseInt(document.getElementById('qbot-mfm-topk').value) || 5;
    const allocMode = document.getElementById('qbot-mfm-alloc-mode').value;
    const rebalanceFreq = document.getElementById('qbot-mfm-rebalance-freq').value;
    const startDate = document.getElementById('qbot-mfm-start-date').value || "2018-01-01";
    const endDate = document.getElementById('qbot-mfm-end-date').value || "2024-01-01";

    const factorWeights = {
      momentum_roc: document.getElementById('qbot-slider-momentum').valueAsNumber,
      trend_spread: document.getElementById('qbot-slider-trend').valueAsNumber,
      low_volatility: document.getElementById('qbot-slider-lowvol').valueAsNumber,
      money_flow: document.getElementById('qbot-slider-mfi').valueAsNumber,
      mean_reversion: document.getElementById('qbot-slider-reversion').valueAsNumber
    };

    const resp = await fetch('./api/qbot/multifactor/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        universe: universe,
        start_date: startDate,
        end_date: endDate,
        initial_capital: 100000.0,
        benchmark: 'SPY',
        top_k: topK,
        rebalance_freq: rebalanceFreq,
        allocation_mode: allocMode,
        factor_weights: factorWeights
      })
    });

    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(apiError(err, "Erreur lors du calcul Qbot Multi-Facteurs."));
    }

    const data = await resp.json();
    currentQbotMfmResult = data;
    renderWarnings('qbot-mfm-warnings', data.warnings || []);
    renderQbotMfmResults(data);

  } catch (err) {
    setFeedback("Erreur Qbot Multi-Facteurs : " + err.message, true);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<i class="fa-solid fa-play"></i> Lancer la Simulation Multi-Facteurs Qbot`;
  }
}

function renderQbotMfmResults(data) {
  const container = document.getElementById('qbot-mfm-results-container');
  container.classList.remove('hidden');

  const m = data.metrics || {};

  // Render KPI grid
  const kpiGrid = document.getElementById('qbot-mfm-kpi-grid');
  kpiGrid.innerHTML = `
    <div class="p-3 rounded-xl bg-slate-900 border border-slate-800">
      <span class="text-[11px] text-gray-400 block font-semibold">Rendement Total</span>
      <span class="text-base font-extrabold ${m.total_return >= 0 ? 'text-emerald-400' : 'text-rose-400'} font-mono">${(m.total_return || 0).toFixed(2)}%</span>
    </div>
    <div class="p-3 rounded-xl bg-slate-900 border border-slate-800">
      <span class="text-[11px] text-gray-400 block font-semibold">CAGR (Annuel)</span>
      <span class="text-base font-extrabold text-sky-400 font-mono">${(m.cagr || 0).toFixed(2)}%</span>
    </div>
    <div class="p-3 rounded-xl bg-slate-900 border border-slate-800">
      <span class="text-[11px] text-gray-400 block font-semibold">Ratio de Sharpe</span>
      <span class="text-base font-extrabold text-amber-300 font-mono">${(m.sharpe_ratio || 0).toFixed(2)}</span>
    </div>
    <div class="p-3 rounded-xl bg-slate-900 border border-slate-800">
      <span class="text-[11px] text-gray-400 block font-semibold">Max Drawdown</span>
      <span class="text-base font-extrabold text-rose-400 font-mono">${(m.max_drawdown || 0).toFixed(2)}%</span>
    </div>
    <div class="p-3 rounded-xl bg-slate-900 border border-slate-800">
      <span class="text-[11px] text-gray-400 block font-semibold">Calmar Ratio</span>
      <span class="text-base font-extrabold text-purple-300 font-mono">${(m.calmar_ratio || 0).toFixed(2)}</span>
    </div>
    <div class="p-3 rounded-xl bg-slate-900 border border-slate-800">
      <span class="text-[11px] text-gray-400 block font-semibold">Win Rate (Trades)</span>
      <span class="text-base font-extrabold text-emerald-400 font-mono">${(m.win_rate || 0).toFixed(1)}% (${m.total_trades || 0})</span>
    </div>
  `;

  // Plotly chart centered
  const dates = data.dates;
  const traceStrategy = {
    x: dates,
    y: data.equity,
    type: 'scatter',
    mode: 'lines',
    name: 'Qbot MFM Alpha',
    line: { color: '#91a5a1', width: 2.5 }
  };
  const traceBench = {
    x: dates,
    y: data.benchmark_equity,
    type: 'scatter',
    mode: 'lines',
    name: 'Benchmark (SPY)',
    line: { color: '#878e8a', width: 1.5, dash: 'dot' }
  };

  const layout = {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    autosize: true,
    margin: { t: 25, r: 25, b: 40, l: 60 },
    legend: { orientation: 'h', x: 0.05, y: 1.12, font: { color: '#d8dfdc', size: 11 } },
    xaxis: { gridcolor: '#2d3331', tickfont: { color: '#a7afab', size: 10 } },
    yaxis: { gridcolor: '#2d3331', tickfont: { color: '#a7afab', size: 10 }, tickprefix: '$' }
  };

  Plotly.newPlot('plotly-qbot-mfm-container', [traceBench, traceStrategy], layout, { responsive: true, displayModeBar: false });

  // Connect report button
  const repBtn = document.getElementById('btn-open-qbot-mfm-report');
  if (data.report_id) {
    repBtn.onclick = () => {
      loadQuantStatsReport(data.report_id);
      switchTab('quantstats');
    };
    repBtn.classList.remove('hidden');
  } else {
    repBtn.classList.add('hidden');
  }

  // Trades table
  const tbody = document.getElementById('qbot-mfm-trades-body');
  tbody.innerHTML = '';
  const trades = data.trades || [];
  if (trades.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" class="py-4 text-center text-gray-500">Aucun trade enregistré.</td></tr>`;
  } else {
    trades.slice().reverse().forEach(t => {
      const isBuy = t.type === 'ACHAT';
      const tr = document.createElement('tr');
      tr.className = "hover:bg-slate-900/60 transition";
      tr.innerHTML = `
        <td class="py-2 px-3 text-gray-400">${escapeHtml(t.date)}</td>
        <td class="py-2 px-3 font-bold text-white">${escapeHtml(t.ticker)}</td>
        <td class="py-2 px-3">
          <span class="px-2 py-0.5 rounded text-[10px] font-bold ${isBuy ? 'bg-emerald-500/20 text-emerald-400' : 'bg-rose-500/20 text-rose-400'}">${t.type}</span>
        </td>
        <td class="py-2 px-3">$${(t.price || 0).toFixed(2)}</td>
        <td class="py-2 px-3">$${(t.value || 0).toLocaleString()}</td>
        <td class="py-2 px-3 font-bold ${t.pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'}">
          ${!isBuy ? (t.pnl >= 0 ? '+' : '') + '$' + (t.pnl || 0).toFixed(2) + ` (${t.pnl_pct}%)` : '-'}
        </td>
        <td class="py-2 px-3 text-gray-400 text-[11px]">${escapeHtml(t.reason || '')}</td>
      `;
      tbody.appendChild(tr);
    });
  }
}

// ----------------- InvesTool Screener -----------------

const SCREENER_PRESETS = {
  tech: "AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA, AMD, NFLX, ADBE, CRM, AVGO",
  sp500: "AAPL, MSFT, NVDA, GOOGL, AMZN, META, BRK-B, LLY, AVGO, JPM, TSLA, V, UNH, XOM, MA",
  crypto: "BTC-USD, ETH-USD, SOL-USD, BNB-USD, XRP-USD, ADA-USD, DOGE-USD, AVAX-USD, LINK-USD, DOT-USD",
  cac40: "MC.PA, TTE.PA, OR.PA, SAN.PA, AIR.PA, RMS.PA, SU.PA, AI.PA, BNP.PA, EL.PA"
};

function loadScreenerPreset(key) {
  if (SCREENER_PRESETS[key]) {
    document.getElementById('qbot-screener-tickers').value = SCREENER_PRESETS[key];
  }
}

async function executeQbotScreener() {
  const btn = document.getElementById('btn-run-qbot-screener');
  btn.disabled = true;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Scan InvesTool en cours...`;

  try {
    const tickersStr = document.getElementById('qbot-screener-tickers').value;
    const tickers = tickersStr.split(',').map(s => s.trim().toUpperCase()).filter(s => s.length > 0);

    const resp = await fetch('./api/qbot/screener', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tickers: tickers, lookback_days: 365 })
    });

    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(apiError(err, "Erreur de scan InvesTool."));
    }

    const res = await resp.json();
    currentScreenerData = res.data || [];
    renderScreenerTable(currentScreenerData);

  } catch (err) {
    setFeedback("Erreur InvesTool Screener : " + err.message, true);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<i class="fa-solid fa-radar"></i> Scanner l'Univers avec InvesTool`;
  }
}

function renderScreenerTable(items) {
  const container = document.getElementById('qbot-screener-results-container');
  container.classList.remove('hidden');

  document.getElementById('screener-count-badge').innerText = items.length;
  const tbody = document.getElementById('qbot-screener-table-body');
  tbody.innerHTML = '';

  if (items.length === 0) {
    tbody.innerHTML = `<tr><td colspan="12" class="py-4 text-center text-gray-500">Aucun résultat trouvé.</td></tr>`;
    return;
  }

  // Sort by Alpha score descending
  const sorted = [...items].sort((a, b) => (b.alpha_score || 0) - (a.alpha_score || 0));

  sorted.forEach(row => {
    const tr = document.createElement('tr');
    tr.className = "hover:bg-slate-900/60 transition";

    let signalColor = "bg-gray-700 text-gray-300";
    if (row.signal === "ACHAT FORT") signalColor = "bg-emerald-500/20 text-emerald-400 border border-emerald-500/40";
    else if (row.signal === "ACHAT") signalColor = "bg-sky-500/20 text-sky-400 border border-sky-500/40";
    else if (row.signal === "REBOND SURVENDU") signalColor = "bg-purple-500/20 text-purple-300 border border-purple-500/40";
    else if (row.signal === "VENTE FORTE") signalColor = "bg-rose-500/20 text-rose-400 border border-rose-500/40";
    else if (row.signal === "VENTE") signalColor = "bg-orange-500/20 text-orange-400 border border-orange-500/40";

    const score = Math.min(100, Math.max(0, Number(row.alpha_score) || 50));
    let scoreColor = "bg-sky-500";
    if (score >= 70) scoreColor = "bg-emerald-500";
    else if (score <= 40) scoreColor = "bg-rose-500";

    tr.innerHTML = `
      <td class="py-2.5 px-3 font-bold text-white">${escapeHtml(row.ticker)}</td>
      <td class="py-2.5 px-3 font-mono">${(row.price || 0).toFixed(2)}</td>
      <td class="py-2.5 px-3 font-mono ${row.change_1d >= 0 ? 'text-emerald-400' : 'text-rose-400'}">${row.change_1d >= 0 ? '+' : ''}${(row.change_1d || 0).toFixed(2)}%</td>
      <td class="py-2.5 px-3 font-mono ${row.change_1m >= 0 ? 'text-emerald-400' : 'text-rose-400'}">${row.change_1m >= 0 ? '+' : ''}${(row.change_1m || 0).toFixed(2)}%</td>
      <td class="py-2.5 px-3 font-mono ${row.change_6m >= 0 ? 'text-emerald-400' : 'text-rose-400'}">${row.change_6m >= 0 ? '+' : ''}${(row.change_6m || 0).toFixed(2)}%</td>
      <td class="py-2.5 px-3 font-mono ${row.rsi < 35 ? 'text-purple-400 font-bold' : (row.rsi > 70 ? 'text-amber-400 font-bold' : 'text-gray-300')}">${(row.rsi || 0).toFixed(1)}</td>
      <td class="py-2.5 px-3 font-mono ${row.dist_sma50 >= 0 ? 'text-emerald-400' : 'text-rose-400'}">${row.dist_sma50 >= 0 ? '+' : ''}${(row.dist_sma50 || 0).toFixed(1)}%</td>
      <td class="py-2.5 px-3 font-mono ${row.dist_sma200 >= 0 ? 'text-emerald-400' : 'text-rose-400'}">${row.dist_sma200 >= 0 ? '+' : ''}${(row.dist_sma200 || 0).toFixed(1)}%</td>
      <td class="py-2.5 px-3 font-mono text-gray-300">${(row.volatility_ann || 0).toFixed(1)}%</td>
      <td class="py-2.5 px-3">
        <div class="flex items-center justify-center gap-2">
          <div class="w-16 bg-slate-800 rounded-full h-2 overflow-hidden">
            <div class="${scoreColor} h-2 rounded-full" style="width: ${score}%"></div>
          </div>
          <span class="font-bold text-white text-xs">${score}</span>
        </div>
      </td>
      <td class="py-2.5 px-3 text-center">
        <span class="px-2 py-0.5 rounded text-[10px] font-bold ${signalColor}">${escapeHtml(row.signal)}</span>
      </td>
      <td class="py-2.5 px-3 text-right">
        <button type="button" data-add-screener-ticker="${escapeHtml(row.ticker)}" class="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-sky-400 hover:text-white transition text-[11px] font-semibold border border-slate-700">
          + Backtest
        </button>
      </td>
    `;
    tr.querySelector('[data-add-screener-ticker]').addEventListener('click', event => {
      addScreenerTickerToBacktest(event.currentTarget.dataset.addScreenerTicker);
    });
    tbody.appendChild(tr);
  });
}

function filterScreenerTable() {
  const query = document.getElementById('screener-filter-input').value.toLowerCase().trim();
  if (!query) {
    renderScreenerTable(currentScreenerData);
    return;
  }
  const filtered = currentScreenerData.filter(d => 
    (d.ticker && d.ticker.toLowerCase().includes(query)) ||
    (d.signal && d.signal.toLowerCase().includes(query))
  );
  renderScreenerTable(filtered);
}

function addScreenerTickerToBacktest(ticker) {
  addToUniverse(ticker.trim().toUpperCase());
  switchTab('backtest');
  setMode('dynamic');
}

function addSelectedScreenerToBacktest() {
  if (!currentScreenerData || currentScreenerData.length === 0) return;
  const sorted = [...currentScreenerData].sort((a, b) => (b.alpha_score || 0) - (a.alpha_score || 0));
  const topTickers = sorted.slice(0, 5).map(s => s.ticker);
  document.getElementById('param-universe-tickers').value = topTickers.join(', ');
  switchTab('backtest');
  setMode('dynamic');
}

// ----------------- Classic Strategies -----------------

function selectQbotClassicStrategy(stratId) {
  currentQbotClassicStrategyId = stratId;
  const ids = ['turtle_donchian', 'dual_thrust', 'risk_parity'];
  ids.forEach(id => {
    const card = document.getElementById(`classic-card-${id}`);
    if (card) {
      if (id === stratId) {
        card.className = "p-4 rounded-xl bg-slate-900 border-2 border-sky-500 cursor-pointer space-y-2 transition shadow-lg shadow-sky-500/10";
      } else {
        card.className = "p-4 rounded-xl bg-slate-900 border border-slate-800 cursor-pointer space-y-2 transition hover:border-slate-700";
      }
    }
  });

  const names = {
    turtle_donchian: "Turtle Trading (Donchian Breakout)",
    dual_thrust: "Dual Thrust (Breakout de Volatilité Michael Chalek)",
    risk_parity: "Parité de Risque (All-Weather Bridgewater)"
  };
  document.getElementById('qbot-active-strategy-name').innerText = names[stratId] || stratId;

  renderQbotClassicParams(stratId);
}

function renderQbotClassicParams(stratId) {
  const container = document.getElementById('qbot-classic-params-container');
  if (!container) return;

  if (stratId === 'turtle_donchian') {
    container.innerHTML = `
      <div class="md:col-span-2">
        <label class="block text-gray-400 mb-1 font-semibold">Univers d'Actifs</label>
        <input type="text" id="qbot-classic-universe" value="AAPL, MSFT, NVDA, GOOGL, AMZN, TSLA, AMD, SPY, QQQ" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Entrée (Haut N jours)</label>
        <input type="number" id="qbot-param-turtle-entry" value="20" min="5" max="100" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Sortie (Bas N jours)</label>
        <input type="number" id="qbot-param-turtle-exit" value="10" min="2" max="50" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Période Début / Fin</label>
        <div class="grid grid-cols-2 gap-1">
          <input type="date" id="qbot-classic-start-date" value="2018-01-01" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-1.5 py-1.5 text-white font-mono text-[11px] text-center">
          <input type="date" id="qbot-classic-end-date" value="2024-01-01" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-1.5 py-1.5 text-white font-mono text-[11px] text-center">
        </div>
      </div>
    `;
  } else if (stratId === 'dual_thrust') {
    container.innerHTML = `
      <div class="md:col-span-2">
        <label class="block text-gray-400 mb-1 font-semibold">Univers d'Actifs</label>
        <input type="text" id="qbot-classic-universe" value="AAPL, MSFT, NVDA, TSLA, AMD, SPY, QQQ" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Lookback (Jours)</label>
        <input type="number" id="qbot-param-dual-lookback" value="5" min="2" max="30" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">K1 (Achat) / K2 (Vente)</label>
        <div class="grid grid-cols-2 gap-1">
          <input type="number" id="qbot-param-dual-k1" value="0.5" step="0.1" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-1.5 py-1.5 text-white font-mono text-[11px] text-center">
          <input type="number" id="qbot-param-dual-k2" value="0.5" step="0.1" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-1.5 py-1.5 text-white font-mono text-[11px] text-center">
        </div>
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Période Début / Fin</label>
        <div class="grid grid-cols-2 gap-1">
          <input type="date" id="qbot-classic-start-date" value="2018-01-01" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-1.5 py-1.5 text-white font-mono text-[11px] text-center">
          <input type="date" id="qbot-classic-end-date" value="2024-01-01" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-1.5 py-1.5 text-white font-mono text-[11px] text-center">
        </div>
      </div>
    `;
  } else if (stratId === 'risk_parity') {
    container.innerHTML = `
      <div class="md:col-span-2">
        <label class="block text-gray-400 mb-1 font-semibold">Univers d'Actifs (All-Weather)</label>
        <input type="text" id="qbot-classic-universe" value="SPY, TLT, GLD, IEF, DBC, VNQ" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Lookback Volatilité (jours)</label>
        <input type="number" id="qbot-param-rp-vollookback" value="63" min="10" max="252" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono">
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Fréquence Rééquilibrage</label>
        <select id="qbot-param-rp-freq" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white">
          <option value="monthly" selected>Mensuel</option>
          <option value="weekly">Hebdomadaire</option>
        </select>
      </div>
      <div>
        <label class="block text-gray-400 mb-1 font-semibold">Période Début / Fin</label>
        <div class="grid grid-cols-2 gap-1">
          <input type="date" id="qbot-classic-start-date" value="2015-01-01" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-1.5 py-1.5 text-white font-mono text-[11px] text-center">
          <input type="date" id="qbot-classic-end-date" value="2024-01-01" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-1.5 py-1.5 text-white font-mono text-[11px] text-center">
        </div>
      </div>
    `;
  }
}

async function executeQbotClassicStrategy() {
  const btn = document.getElementById('btn-run-qbot-classic');
  btn.disabled = true;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Simulation ${currentQbotClassicStrategyId} en cours...`;

  try {
    const universeStr = document.getElementById('qbot-classic-universe').value;
    const universe = tickerList(universeStr);
    const startDate = document.getElementById('qbot-classic-start-date').value || "2018-01-01";
    const endDate = document.getElementById('qbot-classic-end-date').value || "2024-01-01";

    let params = {};
    if (currentQbotClassicStrategyId === 'turtle_donchian') {
      params.entry_window = parseInt(document.getElementById('qbot-param-turtle-entry').value) || 20;
      params.exit_window = parseInt(document.getElementById('qbot-param-turtle-exit').value) || 10;
    } else if (currentQbotClassicStrategyId === 'dual_thrust') {
      params.lookback = parseInt(document.getElementById('qbot-param-dual-lookback').value) || 5;
      params.k1 = parseFloat(document.getElementById('qbot-param-dual-k1').value) || 0.5;
      params.k2 = parseFloat(document.getElementById('qbot-param-dual-k2').value) || 0.5;
    } else if (currentQbotClassicStrategyId === 'risk_parity') {
      params.vol_lookback = parseInt(document.getElementById('qbot-param-rp-vollookback').value) || 63;
      params.rebalance_freq = document.getElementById('qbot-param-rp-freq').value || 'monthly';
    }

    const resp = await fetch('./api/qbot/strategy/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        strategy_id: currentQbotClassicStrategyId,
        universe: universe,
        start_date: startDate,
        end_date: endDate,
        initial_capital: 100000.0,
        benchmark: 'SPY',
        params: params
      })
    });

    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(apiError(err, "Erreur de simulation stratégie classique."));
    }

    const data = await resp.json();
    currentQbotClassicResult = data;
    renderWarnings('qbot-classic-warnings', data.warnings || []);
    renderQbotClassicResults(data);

  } catch (err) {
    setFeedback("Erreur Stratégie Qbot : " + err.message, true);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<i class="fa-solid fa-play"></i> Exécuter la Stratégie Qbot`;
  }
}

function renderQbotClassicResults(data) {
  const container = document.getElementById('qbot-classic-results-container');
  container.classList.remove('hidden');

  const m = data.metrics || {};

  // Render KPI grid
  const kpiGrid = document.getElementById('qbot-classic-kpi-grid');
  kpiGrid.innerHTML = `
    <div class="p-3 rounded-xl bg-slate-900 border border-slate-800">
      <span class="text-[11px] text-gray-400 block font-semibold">Rendement Total</span>
      <span class="text-base font-extrabold ${m.total_return >= 0 ? 'text-emerald-400' : 'text-rose-400'} font-mono">${(m.total_return || 0).toFixed(2)}%</span>
    </div>
    <div class="p-3 rounded-xl bg-slate-900 border border-slate-800">
      <span class="text-[11px] text-gray-400 block font-semibold">CAGR (Annuel)</span>
      <span class="text-base font-extrabold text-sky-400 font-mono">${(m.cagr || 0).toFixed(2)}%</span>
    </div>
    <div class="p-3 rounded-xl bg-slate-900 border border-slate-800">
      <span class="text-[11px] text-gray-400 block font-semibold">Ratio de Sharpe</span>
      <span class="text-base font-extrabold text-amber-300 font-mono">${(m.sharpe_ratio || 0).toFixed(2)}</span>
    </div>
    <div class="p-3 rounded-xl bg-slate-900 border border-slate-800">
      <span class="text-[11px] text-gray-400 block font-semibold">Max Drawdown</span>
      <span class="text-base font-extrabold text-rose-400 font-mono">${(m.max_drawdown || 0).toFixed(2)}%</span>
    </div>
    <div class="p-3 rounded-xl bg-slate-900 border border-slate-800">
      <span class="text-[11px] text-gray-400 block font-semibold">Calmar Ratio</span>
      <span class="text-base font-extrabold text-purple-300 font-mono">${(m.calmar_ratio || 0).toFixed(2)}</span>
    </div>
    <div class="p-3 rounded-xl bg-slate-900 border border-slate-800">
      <span class="text-[11px] text-gray-400 block font-semibold">Win Rate (Trades)</span>
      <span class="text-base font-extrabold text-emerald-400 font-mono">${(m.win_rate || 0).toFixed(1)}% (${m.total_trades || 0})</span>
    </div>
  `;

  // Plotly chart centered
  const dates = data.dates;
  const traceStrategy = {
    x: dates,
    y: data.equity,
    type: 'scatter',
    mode: 'lines',
    name: data.strategy_name || 'Stratégie Qbot',
    line: { color: '#54dfc3', width: 2.5 }
  };
  const traceBench = {
    x: dates,
    y: data.benchmark_equity,
    type: 'scatter',
    mode: 'lines',
    name: 'Benchmark (SPY)',
    line: { color: '#878e8a', width: 1.5, dash: 'dot' }
  };

  const layout = {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    autosize: true,
    margin: { t: 25, r: 25, b: 40, l: 60 },
    legend: { orientation: 'h', x: 0.05, y: 1.12, font: { color: '#d8dfdc', size: 11 } },
    xaxis: { gridcolor: '#2d3331', tickfont: { color: '#a7afab', size: 10 } },
    yaxis: { gridcolor: '#2d3331', tickfont: { color: '#a7afab', size: 10 }, tickprefix: '$' }
  };

  Plotly.newPlot('plotly-qbot-classic-container', [traceBench, traceStrategy], layout, { responsive: true, displayModeBar: false });

  // Connect report button
  const repBtn = document.getElementById('btn-open-qbot-classic-report');
  if (data.report_id) {
    repBtn.onclick = () => {
      loadQuantStatsReport(data.report_id);
      switchTab('quantstats');
    };
    repBtn.classList.remove('hidden');
  } else {
    repBtn.classList.add('hidden');
  }

  // Trades table
  const tbody = document.getElementById('qbot-classic-trades-body');
  tbody.innerHTML = '';
  const trades = data.trades || [];
  if (trades.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" class="py-4 text-center text-gray-500">Aucun ordre spécifique enregistré.</td></tr>`;
  } else {
    trades.slice().reverse().forEach(t => {
      const isBuy = t.type === 'ACHAT';
      const tr = document.createElement('tr');
      tr.className = "hover:bg-slate-900/60 transition";
      tr.innerHTML = `
        <td class="py-2 px-3 text-gray-400">${t.date}</td>
        <td class="py-2 px-3 font-bold text-white">${t.ticker}</td>
        <td class="py-2 px-3">
          <span class="px-2 py-0.5 rounded text-[10px] font-bold ${isBuy ? 'bg-emerald-500/20 text-emerald-400' : 'bg-rose-500/20 text-rose-400'}">${t.type}</span>
        </td>
        <td class="py-2 px-3 font-mono">$${(t.price || 0).toFixed(2)}</td>
        <td class="py-2 px-3 font-mono">${(t.shares || 0).toFixed(4)}</td>
        <td class="py-2 px-3 font-mono">$${(t.value || 0).toLocaleString()}</td>
        <td class="py-2 px-3 font-mono font-bold ${t.pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'}">
          ${!isBuy ? (t.pnl >= 0 ? '+' : '') + '$' + (t.pnl || 0).toFixed(2) + ` (${t.pnl_pct}%)` : '-'}
        </td>
        <td class="py-2 px-3 text-gray-400 text-[11px]">${t.reason || ''}</td>
      `;
      tbody.appendChild(tr);
    });
  }
}

