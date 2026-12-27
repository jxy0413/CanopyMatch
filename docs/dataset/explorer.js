(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const pairs = window.FT_PAIRS;
  if (!pairs?.length || typeof window.FT_URL !== 'function') {
    $('found').textContent = 'Missing preview files. Open the complete project folder, including assets/explorer.';
    return;
  }

  const types = [
    { name: 'Loss to hard surfaces', color: '#ed7363', idx: 1 },
    { name: 'Loss to bare ground', color: '#f0b459', idx: 2 },
    { name: 'Loss to low vegetation', color: '#7bcf8a', idx: 3 },
    { name: 'Tree cover gain', color: '#52bdd9', idx: 4 },
    { name: 'Hard negative', color: '#183438', idx: 0 },
  ];
  const labels = { train: 'Training', val: 'Validation', test: 'Test' };
  const featureIds = [
    'S047_R06C05', 'S205_R08C05', 'S186_R08C06', 'S150_R02C04',
    'S030_R01C02', 'S197_R01C02', 'S049_R08C05', 'S104_R06C05',
    'S108_R01C03', 'S177_R08C08', 'S144_R07C01', 'S005_R05C06'
  ];
  const featured = new Map(featureIds.map((id, i) => [id, i]));
  const has = (item, idx) => idx === 0 ? item.negative : item.counts[idx] > 0;
  const byId = (a, b) => a.id.localeCompare(b.id);
  const orders = {
    featured: (a, b) => (featured.get(a.id) ?? 100) - (featured.get(b.id) ?? 100) || byId(a, b),
    id: byId,
    state: (a, b) => a.stateName.localeCompare(b.stateName) || byId(a, b),
    high: (a, b) => b.coverage - a.coverage || byId(a, b),
    low: (a, b) => a.coverage - b.coverage || byId(a, b),
    newest: (a, b) => b.t2.localeCompare(a.t2) || byId(a, b),
  };
  const bin = p => p === 0 ? 0 : p < 10 ? 1 : p < 30 ? 2 : p < 50 ? 3 : 4;
  const fmt = n => n.toLocaleString('en-US');
  const pct = n => n > 0 && n < 0.05 ? '<0.1%' :
    n < 100 && n > 99.95 ? '>99.9%' : n.toFixed(1).replace(/\.0$/, '') + '%';
  const date = text => new Date(text + 'T12:00:00Z').toLocaleDateString('en-GB',
    { day:'numeric', month:'short', year:'numeric', timeZone:'UTC' });
  const icon = (id, other = '') => '<svg class="ft-icon ' + other + '" aria-hidden="true"><use href="#ft-' + id + '"/></svg>';
  const dot = color => '<span class="ft-dot" style="--c:' + color + '" aria-hidden="true"></span>';

  const state = { split: '', band: '', scheme: 'semantic', panel: 't2' };
  const step = 12;
  let results = [], page = 1, active = 0;
  const dialog = $('pair-view');
  const photoGrid = document.querySelector('.ft-triptych');
  const choice = (group, val) => {
    state[group] = val;
    $(group).querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.value === val)));
  };

  // The reference counts and gallery filters always use the five-class task.
  const states = new Map(pairs.map(p => [p.state, p.stateName]));
  const sites = new Map(pairs.map(p => [p.site, p.state]));
  [...states].sort((a, b) => a[1].localeCompare(b[1])).forEach(([key, name]) => $('state').add(new Option(name, key)));
  function fillSites() {
    const which = $('state').value;
    const selection = $('site').value;
    $('site').replaceChildren(new Option('All sites', ''));
    for (const [site, region] of sites) {
      if (!which || region === which) $('site').add(new Option(site + '  ·  ' + region, site));
    }
    if (sites.has(selection) && (!which || sites.get(selection) === which)) $('site').value = selection;
  }
  fillSites();
  $('types').innerHTML = types.map(t => '<label class="ft-check"><input type="checkbox" value="' + t.idx + '">' +
    dot(t.color) + '<span>' + t.name + '</span><span class="ft-count" aria-hidden="true"></span></label>').join('');

  const search = str => str.toLowerCase().replace(/[\s_-]+/g, '');
  const index = new Map(pairs.map(p => [p.id, [p.id, p.stateName, p.state].map(search)]));
  function filter() {
    const term = search($('query').value), coverage = $('coverage').value;
    const region = $('state').value, site = $('site').value;
    const selected = [...$('types').querySelectorAll('input:checked')].map(el => Number(el.value));
    const available = pairs.filter(p => (!region || region === p.state) &&
      (!site || site === p.site) && (!state.split || state.split === p.split) &&
      (!coverage || Number(coverage) === bin(p.coverage)) &&
      (!term || index.get(p.id).some(piece => piece.includes(term))));
    $('types').querySelectorAll('.ft-count').forEach((el, i) => {
      el.textContent = fmt(available.filter(p => has(p, types[i].idx)).length);
    });
    results = available.filter(p => !selected.length || selected.some(idx => has(p, idx))).sort(orders[$('sort').value]);
    page = 1;
    render();
  }

  function tile(row, i) {
    const node = document.createElement('button');
    node.className = 'ft-card';
    node.type = 'button';
    node.dataset.id = row.id;
    node.setAttribute('aria-haspopup', 'dialog');
    node.setAttribute('aria-label', 'Inspect ' + row.stateName + ' pair ' + row.id);
    const thumb = (kind, label) => '<span class="ft-thumb"><img alt="" loading="lazy" decoding="async" src="' +
      window.FT_URL(row.id, kind) + '"><span>' + label + '</span></span>';
    node.innerHTML = '<span class="ft-thumbs">' + thumb('t1', row.t1.slice(0,4)) + thumb('t2', row.t2.slice(0,4)) +
      thumb('semantic', 'Reference') + '</span><span class="ft-pairline"><b>' + row.stateName +
      '</b><small></small>' + icon('open') + '</span><span class="ft-subline"><code>' + row.id + '</code>　·　' +
      labels[row.split] + '</span>';
    node.querySelector('small').textContent = row.negative ? 'Hard negative' : pct(row.coverage) + ' changed';
    node.onclick = () => show(i);
    return node;
  }
  function pageButton(n, title, contents) {
    const b = document.createElement('button');
    b.type = 'button';
    b.innerHTML = contents;
    b.setAttribute('aria-label', title);
    if (page === n) b.setAttribute('aria-current', 'page');
    b.disabled = n < 1 || n > Math.ceil(results.length / step);
    b.onclick = () => {
      page = n;
      render();
      $('catalog').scrollIntoView({ block:'start' });
      $('tiles').firstElementChild?.focus({preventScroll:true});
    };
    $('pages').append(b);
  }
  function render() {
    const start = (page - 1) * step;
    const rows = results.slice(start, start + step);
    $('match-count').textContent = fmt(results.length) + (results.length === 1 ? ' matching pair' : ' matching pairs');
    $('found').innerHTML = '<b>' + fmt(results.length) + '</b> image ' + (results.length === 1 ? 'pair' : 'pairs');
    $('position').textContent = rows.length ? 'Showing ' + fmt(start + 1) + '–' + fmt(start + rows.length) : '';
    $('empty').hidden = rows.length > 0;
    $('tiles').replaceChildren(...rows.map((r,i) => tile(r,start+i)));
    const total = Math.ceil(results.length / step);
    $('pages').replaceChildren();
    $('pages').hidden = total <= 1;
    if (total <= 1) return;
    pageButton(page - 1, 'Previous page', icon('right', 'ft-reverse'));
    let last = 0;
    const center = Math.max(3, Math.min(page, total-2));
    for (let n = 1; n <= total; n++) {
      if (n !== 1 && n !== total && Math.abs(n - center) > 1) continue;
      if (n - last > 1) {
        const gap = document.createElement('span');
        gap.textContent = '…';
        $('pages').append(gap);
      }
      pageButton(n, 'Page ' + n, String(n));
      last = n;
    }
    pageButton(page + 1, 'Next page', icon('right'));
  }

  function reset() {
    $('query').value = $('state').value = $('site').value = $('coverage').value = '';
    $('sort').value = 'featured';
    $('types').querySelectorAll('input').forEach(el => el.checked = false);
    choice('split', '');
    fillSites();
    filter();
  }
  $('reset').onclick = $('reset-empty').onclick = reset;
  $('query').oninput = filter;
  for (const k of ['site','sort','coverage','types']) $(k).onchange = filter;
  $('state').onchange = () => {
    $('site').value = '';
    fillSites();
    filter();
  };
  $('show-filters').onclick = () => {
    const open = $('catalog').classList.toggle('expanded');
    $('show-filters').setAttribute('aria-expanded', String(open));
  };
  for (const k of Object.keys(state)) {
    $(k).onclick = e => {
      const b = e.target.closest('button');
      if (!b) return;
      choice(k, b.dataset.value);
      if (k === 'split') filter();
      else {
        if (k === 'scheme' && matchMedia('(max-width:670px)').matches) choice('panel','reference');
        if (k === 'band' && state.panel === 'reference') choice('panel','t2');
        layers();
      }
    };
  }

  // Recompute each legend from raw counts. Code 254 is ignored for the
  // five-class task and included as loss for both derived tasks.
  function legend(row) {
    const [bg, hard, bare, low, gain, unknown, invalid] = row.counts;
    const loss = hard + bare + low + unknown;
    const binary = state.scheme === 'loss';
    const semantic = state.scheme === 'semantic';
    const ignored = invalid + (semantic ? unknown : 0);
    const valid = 512 * 512 - ignored;
    const entries = [[binary ? 'No loss' : 'No target change', '#183438', bg + (binary ? gain : 0)]];
    if (semantic) {
      for (const t of types.slice(0,4)) entries.push([t.name, t.color, row.counts[t.idx]]);
    } else {
      entries.push(['Tree cover loss', types[0].color, loss]);
      if (!binary) entries.push(['Tree cover gain',types[3].color,gain]);
    }
    entries.push(['Ignored', '#e2e5e8', ignored]);
    $('legend').replaceChildren(...entries.map(([name,color,n]) => {
      const swatch = document.createElement('span');
      const value = document.createElement('small');
      value.textContent = name === 'Ignored' ? fmt(n) + ' px' : pct(100 * n / valid);
      swatch.innerHTML = dot(color) + name;
      swatch.append(value);
      swatch.title = fmt(n) + ' pixels';
      return swatch;
    }));
    const definition = semantic ? 'Loss with unresolved cover is ignored.' :
      binary ? 'Unresolved loss is included. Gain is counted as no loss.' :
      'Unresolved loss is included in the loss class.';
    const band = state.band === '_false' ? 'False color uses near-infrared, red and green.' :
      state.band === '_nir' ? 'Near-infrared is shown in grayscale.' : '';
    $('scheme-info').textContent = ['Percentages refer to valid pixels.', definition, band].filter(Boolean).join(' ');
  }
  function layers() {
    const row = results[active];
    const src = (id, key) => {
      const url = window.FT_URL(row.id, key);
      if ($(id).src !== url) $(id).src = url;
    };
    src('first-photo', 't1' + state.band);
    src('second-photo', 't2' + state.band);
    src('reference', state.scheme);
    src('overlay', state.scheme + '_overlay');
    $('class-name').textContent = {semantic:'Five classes',direction:'Three classes',loss:'Binary loss'}[state.scheme];
    photoGrid.dataset.view = state.panel;
    legend(row);
  }
  function zoom(enabled, x = 0.5, y = 0.5) {
    photoGrid.classList.toggle('zoomed',enabled);
    photoGrid.style.setProperty('--px', x*100 + '%');
    photoGrid.style.setProperty('--py', y*100 + '%');
    $('zoom-note').hidden = enabled;
    $('reset-zoom').hidden = !enabled;
    photoGrid.querySelectorAll('.ft-pane').forEach(el => el.setAttribute('aria-pressed', String(enabled)));
  }
  function show(i) {
    if (i < 0 || i >= results.length) return;
    active = i;
    const row = results[i];
    $('place').textContent = row.stateName;
    $('pair-details').textContent = row.id + '  ·  ' + labels[row.split];
    const fraction = document.createElement('span');
    fraction.textContent = '  ·  ' + (row.negative ? 'Hard negative' : pct(row.coverage) + ' changed');
    $('pair-details').append(fraction);
    $('first-date').textContent = date(row.t1);
    $('second-date').textContent = date(row.t2);
    $('prev-item').disabled = i === 0;
    $('next-item').disabled = i === results.length - 1;
    const items = [
      ['Center',row.lat.toFixed(5) + '°, ' + row.lon.toFixed(5) + '°'],
      ['Site / cluster',row.site + ' / ' + row.cluster],
      ['Original size','512 × 512 px at 0.6 m'],
      ['Preview size','384 × 384 px imagery · 512 × 512 px masks'],
      ['USDA NAIP · T1',row.naip1], ['USDA NAIP · T2',row.naip2]
    ];
    $('meta-list').replaceChildren(...items.flatMap(([key,value]) => {
      const dt = document.createElement('dt'), dd = document.createElement('dd');
      dt.textContent = key;
      dd.textContent = value;
      return [dt,dd];
    }));
    zoom(false);
    layers();
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop = 0;
  }
  $('prev-item').onclick = () => show(active - 1);
  $('next-item').onclick = () => show(active + 1);
  $('close-view').onclick = () => dialog.close();
  $('reset-zoom').onclick = () => zoom(false);
  $('opacity').oninput = () => {
    $('overlay').style.opacity = Number($('opacity').value)/100;
    $('opacity-value').textContent = $('opacity').value + '%';
    choice('panel', 't2');
    photoGrid.dataset.view = state.panel;
  };
  dialog.onkeydown = event => {
    if (event.target === $('opacity')) return;
    if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
      event.preventDefault();
      show(active + (event.key === 'ArrowRight' ? 1 : -1));
    }
  };
  dialog.onclick = event => { if (event.target === dialog) dialog.close(); };
  for (const pane of document.querySelectorAll('.ft-pane')) {
    pane.onclick = event => {
      const rect = pane.getBoundingClientRect();
      const x = event.detail ? (event.clientX - rect.left)/rect.width : .5;
      const y = event.detail ? (event.clientY - rect.top)/rect.height : .5;
      zoom(!photoGrid.classList.contains('zoomed'), x, y);
    };
  }
  const params = new URLSearchParams(location.search);
  const site = params.get('site')?.toUpperCase();
  const id = params.get('id')?.toUpperCase();
  if (site && sites.has(site)) $('site').value = site;
  if (site && !sites.has(site)) $('query').value = site;
  if (id) {
    const target = pairs.find(p => p.id === id);
    if (target && site !== target.site) $('site').value = '';
    $('query').value = target ? '' : id;
  }
  filter();
  if (id) {
    const i = results.findIndex(p => p.id === id);
    if (i >= 0) {
      page = Math.floor(i / step) + 1;
      render();
      show(i);
    }
  }
})();
