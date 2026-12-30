const POOL = {
  Azir: { role: 'MID', base_wr: 0.508, n: 320 },
  Orianna: { role: 'MID', base_wr: 0.500, n: 280 },
  Ahri: { role: 'MID', base_wr: 0.494, n: 260 },
  Sejuani: { role: 'JGL', base_wr: 0.504, n: 300 },
  Vi: { role: 'JGL', base_wr: 0.498, n: 290 },
  Jinx: { role: 'ADC', base_wr: 0.507, n: 310 },
  Kaisa: { role: 'ADC', base_wr: 0.500, n: 330 },
  Varus: { role: 'ADC', base_wr: 0.496, n: 270 },
  Rell: { role: 'SUP', base_wr: 0.505, n: 305 },
  Nautilus: { role: 'SUP', base_wr: 0.499, n: 295 },
  Lulu: { role: 'SUP', base_wr: 0.497, n: 250 },
  Rumble: { role: 'TOP', base_wr: 0.502, n: 285 },
  KSante: { role: 'TOP', base_wr: 0.503, n: 340 },
};
const SYN = [
  ['Jinx', 'Lulu', 0.16, 210],
  ['Azir', 'Rell', 0.14, 180],
  ['Orianna', 'Sejuani', 0.15, 160],
  ['Vi', 'Ahri', 0.18, 140],
  ['Rumble', 'Rell', 0.11, 135],
];
const CTR = { 'Rumble|KSante': [0.11, 120] };
const logit = p => Math.log(Math.min(Math.max(p, 1e-4), 1 - 1e-4) / (1 - Math.min(Math.max(p, 1e-4), 1 - 1e-4)));
const sigmoid = x => 1 / (1 + Math.exp(-Math.max(Math.min(x, 30), -30)));
const shrink = (lo, n, ps = 100) => lo * (n / (n + ps));

function calcDuoWinProb(a, b, rList = []) {
  let s = shrink(logit(POOL[a].base_wr), POOL[a].n) + shrink(logit(POOL[b].base_wr), POOL[b].n);
  for (const r of rList) s -= shrink(logit(POOL[r].base_wr), POOL[r].n);
  for (const [x, y, lo, n] of SYN) {
    if ((x === a && y === b) || (x === b && y === a)) s += shrink(lo, n);
  }
  for (const ally of [a, b]) for (const r of rList) {
    if (CTR[ally + '|' + r]) s += shrink(CTR[ally + '|' + r][0], CTR[ally + '|' + r][1]);
  }
  return sigmoid(s);
}

function calcMacro() {
  const wp = Math.min(Math.max(Number(document.getElementById('wp').value), 0), 1);
  const ps = Math.min(Math.max(Number(document.getElementById('ps').value), 0), 1);
  const wd = Number(document.getElementById('wd').value);
  const ld = Number(document.getElementById('ld').value);
  const td = Number(document.getElementById('td').value);
  const out = document.getElementById('macroOut');
  if (![wp, ps, wd, ld, td].every(Number.isFinite)) { out.textContent = 'Invalid input (non-finite number)'; return; }
  const effWd = Math.min(Math.max(wp + wd, 0), 1) - wp;
  const effLd = Math.min(Math.max(wp + ld, 0), 1) - wp;
  const effTd = Math.min(Math.max(wp + td, 0), 1) - wp;
  const evC = ps * effWd + (1 - ps) * effLd;
  const call = evC >= effTd ? 'CONTEST OBJECTIVE' : 'CROSS-MAP TRADE';
  out.textContent = '';
  const sp = document.createElement('span');
  sp.style.color = evC >= effTd ? '#34d399' : '#fbbf24';
  sp.textContent = call;
  const sub = document.createElement('div');
  sub.style.cssText = 'font-size:12.5px;color:#94a3b8;margin-top:4px;';
  sub.textContent = 'Clamped EV(Contest)=' + (evC * 100).toFixed(2) + '% vs EV(Trade)=' + (effTd * 100).toFixed(2) + '%';
  out.appendChild(sp);
  out.appendChild(sub);
}

const rows = [
  ['Jinx + Lulu (Synergy)', calcDuoWinProb('Jinx', 'Lulu')],
  ['Azir + Rell (Engage)', calcDuoWinProb('Azir', 'Rell')],
  ['Orianna + Sejuani (Wombo)', calcDuoWinProb('Orianna', 'Sejuani')],
  ['Vi + Ahri (Pick)', calcDuoWinProb('Vi', 'Ahri')],
  ['Rumble + Rell vs KSante', calcDuoWinProb('Rumble', 'Rell', ['KSante'])],
].sort((a, b) => b[1] - a[1]);
const host = document.getElementById('draftOut');
host.textContent = '';
for (const [label, prob] of rows) {
  const row = document.createElement('div');
  row.className = 'row';
  const sp1 = document.createElement('span'); sp1.textContent = label;
  const st = document.createElement('strong'); st.style.color = '#34d399'; st.textContent = (prob * 100).toFixed(2) + '%';
  row.appendChild(sp1); row.appendChild(st); host.appendChild(row);
}
calcMacro();
