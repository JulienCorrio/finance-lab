'use strict';

const storageKey = 'finance-lab.watchlist.v1';
const form = document.getElementById('asset-search');
const input = document.getElementById('asset-query');
const searchResults = document.getElementById('asset-results');
const status = document.getElementById('asset-status');
const list = document.getElementById('watchlist');
const exportButton = document.getElementById('export-list');
let request;
let watchlist = [];

try {
  const saved = JSON.parse(localStorage.getItem(storageKey) || '[]');
  if (Array.isArray(saved)) {
    watchlist = saved.filter(item => typeof item?.symbol === 'string' && typeof item.name === 'string').slice(0, 20);
  }
} catch { /* The list remains usable in this tab. */ }

function save() {
  try { localStorage.setItem(storageKey, JSON.stringify(watchlist)); } catch {
    status.textContent = 'Cette session conserve la liste, mais le navigateur bloque son enregistrement.';
  }
  renderWatchlist();
}

function renderWatchlist() {
  list.replaceChildren();
  for (const asset of watchlist) {
    const row = document.createElement('li');
    row.className = 'watch-row';
    const details = document.createElement('div');
    const name = document.createElement('p');
    name.textContent = [asset.name, asset.symbol === asset.name ? '' : asset.symbol].filter(Boolean).join(' · ');
    const symbol = encodeURIComponent(asset.symbol);
    const links = document.createElement('div');
    links.className = 'links';
    for (const [label, href] of [
      ['Fiche', `/research.html?ticker=${symbol}&exact=1`],
      ['Analyse', `/analyse/?ticker=${symbol}`],
      ['Simulation', `/simulations/?ticker=${symbol}`],
    ]) {
      const link = document.createElement('a');
      link.textContent = label;
      link.setAttribute('aria-label', `${label} de ${asset.symbol}`);
      link.href = href;
      links.append(link);
    }
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'quiet';
    remove.textContent = 'Retirer';
    remove.setAttribute('aria-label', `Retirer ${asset.symbol}`);
    remove.addEventListener('click', () => {
      watchlist = watchlist.filter(item => item.symbol !== asset.symbol);
      status.textContent = `${asset.symbol} retiré de la liste.`;
      save();
    });
    details.append(name, links);
    row.append(details, remove);
    list.append(row);
  }
  const empty = watchlist.length === 0;
  document.getElementById('empty-list').hidden = !empty;
  exportButton.hidden = empty;
}

function clearResults() {
  searchResults.hidden = true;
  searchResults.replaceChildren();
}

function add(asset) {
  if (watchlist.some(item => item.symbol === asset.symbol)) {
    status.textContent = `${asset.symbol} est déjà suivi.`;
    return;
  }
  if (watchlist.length >= 20) {
    status.textContent = 'La liste contient déjà 20 actifs. Retirez-en un pour continuer.';
    return;
  }
  watchlist.push(asset);
  status.textContent = `${asset.symbol} ajouté à la liste.`;
  input.value = '';
  clearResults();
  save();
  input.focus();
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  request?.abort();
  clearResults();
  const query = input.value.trim();
  if (!query) {
    status.textContent = 'Saisissez un nom, un ticker ou un code ISIN.';
    return;
  }
  request = new AbortController();
  const { signal } = request;
  status.textContent = 'Recherche des cotations…';
  try {
    const response = await fetch(`/api/stocks/search?q=${encodeURIComponent(query)}`, { signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const { matches, provider_unavailable: offline } = await response.json();
    if (signal.aborted) return;
    if (!matches.length) {
      status.textContent = offline ? 'Recherche externe indisponible. Essayez le ticker exact.' : 'Aucune cotation trouvée.';
      return;
    }
    status.textContent = matches.length > 1 ? 'Sélectionnez une cotation.' : 'Ajoutez cette cotation à votre liste.';
    for (const asset of matches) {
      const item = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = [asset.name, asset.symbol, asset.exchange].filter(Boolean).join(' · ');
      button.addEventListener('click', () => add(asset));
      item.append(button);
      searchResults.append(item);
    }
    searchResults.hidden = false;
  } catch (error) {
    if (!signal.aborted) status.textContent = 'Recherche indisponible. Réessayez dans quelques instants.';
  }
});

input.addEventListener('input', () => {
  request?.abort();
  clearResults();
  status.textContent = '';
});

exportButton.addEventListener('click', () => {
  const cell = value => {
    const text = String(value ?? '');
    const safeText = /^[\s]*[=+@-]/.test(text) ? `'${text}` : text;
    return `"${safeText.replace(/"/g, '""')}"`;
  };
  const lines = watchlist.map(asset => [asset.symbol, asset.name, asset.exchange].map(cell).join(','));
  const link = document.createElement('a');
  const url = URL.createObjectURL(new Blob(['\uFEFFSymbole,Société,Place\r\n', lines.join('\r\n')], {type: 'text/csv;charset=utf-8'}));
  link.href = url;
  link.download = 'finance-lab-liste-suivi.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

renderWatchlist();
