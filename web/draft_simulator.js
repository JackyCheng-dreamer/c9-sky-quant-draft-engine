function calcMacro() {
  const wp = Number(document.getElementById('wp').value);
  const ps = Math.min(Math.max(Number(document.getElementById('ps').value), 0), 1);
  const wd = Number(document.getElementById('wd').value);
  const ld = Number(document.getElementById('ld').value);
  const td = Number(document.getElementById('td').value);
  const evC = ps * wd + (1 - ps) * ld;
  const call = evC >= td ? 'CONTEST OBJECTIVE' : 'CROSS-MAP TRADE';
  const color = evC >= td ? '#34d399' : '#fbbf24';
  document.getElementById('macroOut').innerHTML = `<span style="color:${color}">${call}</span><div style="font-size:12.5px;color:#94a3b8;margin-top:4px;">EV(Contest)=${(evC*100).toFixed(2)}% vs EV(Trade)=${(td*100).toFixed(2)}%</div>`;
}
const samplePicks = [
  ['Jinx + Lulu (Synergy)', '56.1%'],
  ['Azir + Rell (Engage)', '55.4%'],
  ['Orianna + Sejuani (Wombo)', '55.2%'],
  ['Vi + Ahri (Pick)', '54.6%'],
  ['Rumble vs KSante (Counter)', '53.8%'],
];
document.getElementById('draftOut').innerHTML = samplePicks.map(([n, w]) => `<div class="row"><span>${n}</span><strong style="color:#34d399">${w}</strong></div>`).join('');
calcMacro();
