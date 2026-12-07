// End-to-end test of the site against live City of Seattle data.
// Usage: node tests/live_data_test.js . /tmp/out [bulk]   (needs: npm install playwright)
// Looks up real permits through the page UI, then scores every permit filed since 2025-12-01
// with the page's own code and reports AUC on the ones whose review has finished.
const { chromium } = require('playwright');
const http = require('http'), fs = require('fs'), path = require('path');
const ROOT = process.argv[2];
const OUT = process.argv[3]; const SKIP_UI = process.argv[4] === 'bulk';
const srv = http.createServer((q, r) => {
  const f = path.join(ROOT, q.url === '/' ? 'index.html' : q.url.split('?')[0]);
  fs.readFile(f, (e, b) => { if (e) { r.writeHead(404); r.end(); } else { r.writeHead(200); r.end(b); } });
}).listen(8766);

(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1440, height: 1000 } });
  const errs = [];
  p.on('pageerror', e => errs.push(e.message));
  p.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
  await p.goto('http://localhost:8766/', { waitUntil: 'networkidle' });

  // 1. Pick real permits from the API: a spread of classes and types, newest first.
  const picks = await p.evaluate(async () => {
    const q = async w => (await (await fetch('https://data.seattle.gov/resource/76t5-zqzr.json?' + new URLSearchParams(w))).json());
    const out = [];
    const combos = [["Single Family/Duplex", "New"], ["Single Family/Duplex", "Addition/Alteration"], ["Multifamily", "New"], ["Commercial", "Tenant Improvment"],
      ["Commercial", "New"], ["Single Family/Duplex", "Demolition"], ["Institutional", "Addition/Alteration"], ["Industrial", "Addition/Alteration"]];
    for (const [c, t] of combos) {
      const r = await q({ $where: `permitclass='${c}' AND permittypedesc='${t}' AND applieddate > '2026-09-01'`, $order: 'applieddate DESC', $limit: 1 });
      if (r[0]) out.push(r[0].permitnum);
    }
    const noType = await q({ $where: `permittypedesc IS NULL AND applieddate > '2026-06-01'`, $limit: 1 });
    if (noType[0]) out.push(noType[0].permitnum);
    const done = await q({ $where: `numberreviewcycles IS NOT NULL AND planreviewcompletedate IS NOT NULL AND applieddate > '2026-01-01'`, $order: 'applieddate DESC', $limit: 2 });
    done.forEach(d => out.push(d.permitnum));
    return out;
  });
  picks.push('7125356-CN', '9999999-CN', 'ABC-123');

  // 2. Drive the real UI: type each permit number, press Look up, read what a user sees.
  const ui = [];
  for (const pn of (SKIP_UI ? [] : picks)) {
    await p.fill('#lookup', pn);
    await p.click('#lookupBtn');
    await p.waitForFunction(() => !/Looking up/.test(document.getElementById('status').textContent), null, { timeout: 30000 });
    await p.waitForTimeout(150);
    ui.push(await p.evaluate(pn => ({
      pn,
      status: document.getElementById('status').textContent.trim(),
      title: document.getElementById('sheetTitle').textContent.trim(),
      pct: document.getElementById('pct').textContent.trim(),
      band: document.getElementById('band').textContent.trim(),
      issues: [...document.querySelectorAll('#issues li, #issues .issue')].map(e => e.textContent.replace(/\s+/g, ' ').trim().slice(0, 90)),
      teams: (document.getElementById('teamsCard')?.innerText || '').replace(/\s+/g, ' ').slice(0, 160),
    }), pn));
  }
  await p.fill('#lookup', picks[0]); await p.click('#lookupBtn');
  await p.waitForFunction(() => !/Looking up/.test(document.getElementById('status').textContent));
  await p.waitForTimeout(300);
  await p.screenshot({ path: OUT + '/live_lookup.png', fullPage: false });

  // 3. Bulk: score every permit applied since 2025-12-01 with the page's own code.
  const bulk = await p.evaluate(async () => {
    const all = [];
    for (let off = 0; ; off += 50000) {
      const r = await (await fetch('https://data.seattle.gov/resource/76t5-zqzr.json?' + new URLSearchParams({
        $where: "applieddate >= '2025-12-01'", $limit: 50000, $offset: off, $order: ':id' }))).json();
      all.push(...r); if (r.length < 50000) break;
    }
    let bad = 0, threw = 0; const scored = [];
    const issueCounts = {};
    for (const raw of all) {
      try {
        setDraft(normalizeRecord(raw)); const d = getDraft();
        const s = score(d);
        const iss = check(d);
        for (const i of iss) { const k = (i.title || i.msg || i.text || JSON.stringify(i)).replace(/\d[\d,.$]*/g, '#').slice(0, 60); issueCounts[k] = (issueCounts[k] || 0) + 1; }
        if (!Number.isFinite(s.p) || s.p < 0 || s.p > 1) bad++;
        const finished = raw.numberreviewcycles != null && raw.planreviewcompletedate != null && Number(raw.numberreviewcycles) >= 1;
        scored.push({ na: raw.housingcategory === 'N/A', p: s.p, y: finished ? (Number(raw.numberreviewcycles) >= 3 ? 1 : 0) : null, cls: raw.permitclass });
      } catch (e) { threw++; }
    }
    const lab = scored.filter(s => s.y !== null);
    // AUC by rank (Mann-Whitney)
    const sorted = [...lab].sort((a, b) => a.p - b.p);
    let rankSum = 0, i = 0;
    while (i < sorted.length) { let j = i; while (j + 1 < sorted.length && sorted[j + 1].p === sorted[i].p) j++; const r = (i + j + 2) / 2; for (let k = i; k <= j; k++) if (sorted[k].y) rankSum += r; i = j + 1; }
    const nPos = lab.filter(s => s.y).length, nNeg = lab.length - nPos;
    const auc = (rankSum - nPos * (nPos + 1) / 2) / (nPos * nNeg);
    const top = [...lab].sort((a, b) => b.p - a.p).slice(0, Math.round(lab.length * 0.2));
    const byNA = {}; for (const s of lab) { const k = s.na ? 'housing N/A' : 'other'; (byNA[k] = byNA[k] || []).push(s); }
    const meanBy = Object.fromEntries(Object.entries(byNA).map(([k, v]) => [k, { n: v.length, meanScore: v.reduce((a, s) => a + s.p, 0) / v.length, actual: v.filter(s => s.y).length / v.length }]));
    return { meanBy, total: all.length, bad, threw, labeled: lab.length, posRate: nPos / lab.length, auc,
      top20capture: top.filter(s => s.y).length / nPos,
      meanP: scored.reduce((a, s) => a + s.p, 0) / scored.length,
      issueCounts: Object.entries(issueCounts).sort((a, b) => b[1] - a[1]).slice(0, 12) };
  });

  fs.writeFileSync(OUT + '/livetest.json', JSON.stringify({ errs, ui, bulk }, null, 1));
  console.log(JSON.stringify({ errs, ui, bulk }, null, 1));
  await b.close(); srv.close();
})().catch(e => { console.error(e); process.exit(1); });
