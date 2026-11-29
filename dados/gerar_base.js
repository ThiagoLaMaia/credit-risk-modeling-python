// Gera a base sintética cr_loan2.csv (mesmo esquema da base usada em cursos de risco de crédito).
// Uso: node gerar_base.js   (semente fixa -> resultado reproduzível)
// O arquivo cr_loan2.csv já vem pronto; só rode de novo se quiser recriá-lo.
const fs = require('fs');
const path = require('path');

// ---------- RNG com semente (mulberry32) ----------
let seed = 42;
function rand() {
  seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
function normal() { const u = 1 - rand(), v = rand(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
function choice(opts, probs) {
  const r = rand(); let acc = 0;
  for (let i = 0; i < opts.length; i++) { acc += probs[i]; if (r < acc) return opts[i]; }
  return opts[opts.length - 1];
}
const clip = (x, a, b) => Math.max(a, Math.min(b, x));
const sigmoid = z => 1 / (1 + Math.exp(-z));

const N = 32581;
const GRADES = ['A', 'B', 'C', 'D', 'E', 'F', 'G'];
const BASE_RATE = { A: 7.3, B: 11.0, C: 13.5, D: 15.4, E: 17.0, F: 18.6, G: 20.2 };
const INTENTS = ['EDUCATION', 'MEDICAL', 'VENTURE', 'PERSONAL', 'DEBTCONSOLIDATION', 'HOMEIMPROVEMENT'];
const INTENT_EFF = { EDUCATION: -0.25, MEDICAL: 0.30, VENTURE: -0.45, PERSONAL: 0.0, DEBTCONSOLIDATION: 0.35, HOMEIMPROVEMENT: 0.20 };
const HOME_EFF = { RENT: 0.85, MORTGAGE: 0.0, OWN: -1.30, OTHER: 0.50 };

const rows = [];
for (let i = 0; i < N; i++) {
  const age = Math.round(clip(20 + Math.exp(2.0 + 0.75 * normal()) , 20, 94));
  const income = Math.round(clip(Math.exp(Math.log(55000) + 0.55 * normal()), 4000, 2000000));
  const home = choice(['RENT', 'MORTGAGE', 'OWN', 'OTHER'], [0.505, 0.412, 0.079, 0.004]);
  const emp = Math.round(clip(Math.abs(normal()) * 3.5 + (age - 20) * 0.12 + (rand() < 0.15 ? -3 : 0), 0, 41));
  const intent = choice(INTENTS, [0.198, 0.186, 0.175, 0.169, 0.160, 0.112]);
  const priorDefault = rand() < 0.176 ? 'Y' : 'N';
  // grau de risco: piora com inadimplência anterior e com renda baixa
  let gScore = 0.9 * normal() + (priorDefault === 'Y' ? 1.9 : 0) - 0.35 * Math.log(income / 55000);
  const gIdx = gScore < -0.45 ? 0 : gScore < 0.45 ? 1 : gScore < 1.15 ? 2 : gScore < 1.9 ? 3 : gScore < 2.6 ? 4 : gScore < 3.2 ? 5 : 6;
  const grade = GRADES[gIdx];
  const rate = Math.round(clip(BASE_RATE[grade] + 0.9 * normal(), 5.42, 23.22) * 100) / 100;
  let amnt = Math.round(clip(Math.exp(Math.log(8000) + 0.6 * normal()) * (1 + 0.15 * Math.log(income / 55000)), 500, 35000) / 25) * 25;
  const pct = Math.round(Math.min(amnt / income, 0.83) * 100) / 100;
  const hist = Math.round(clip((age - 18) * 0.55 + 2 + normal() * 1.5, 2, 30));
  rows.push({ age, income, home, emp, intent, grade, gIdx, amnt, rate, pct, priorDefault, hist });
}

// ---------- probabilidade de default ----------
// Efeitos lineares + não linearidades e interações (como em dados reais),
// que modelos de árvore capturam melhor que a regressão logística.
function logit(r, b0) {
  const lin = 2.5 * (r.pct - 0.17) + 0.35 * r.gIdx + HOME_EFF[r.home] + INTENT_EFF[r.intent]
    - 0.40 * Math.log(r.income / 55000) - 0.03 * r.emp + 0.10 * (r.priorDefault === 'Y' ? 1 : 0)
    + 0.05 * (r.rate - 12);
  const naoLinear =
    1.6 * (r.pct > 0.30 ? 1 : 0) + 1.2 * (r.pct > 0.40 ? 1 : 0)        // degraus de comprometimento de renda
    + 0.9 * (r.income < 20000 ? 1 : 0)                                  // renda muito baixa
    + 0.5 * (r.emp === 0 ? 1 : 0)                                       // sem tempo de emprego
    + 1.0 * (r.home === 'RENT' && r.gIdx >= 3 ? 1 : 0)                  // aluga e nota D ou pior
    + 0.8 * (r.intent === 'MEDICAL' && r.age > 45 ? 1 : 0)              // despesa médica em idade maior
    - 0.9 * (r.home === 'MORTGAGE' && r.pct < 0.15 ? 1 : 0)             // financiado com pouco comprometimento
    + 0.7 * (r.age < 23 && r.priorDefault === 'Y' ? 1 : 0);             // jovem com default anterior
  return b0 + lin + naoLinear;
}
// calibra o intercepto para taxa de default ~21,8%
let lo = -6, hi = 2;
for (let k = 0; k < 60; k++) {
  const mid = (lo + hi) / 2;
  const m = rows.reduce((s, r) => s + sigmoid(logit(r, mid)), 0) / N;
  if (m > 0.218) hi = mid; else lo = mid;
}
const b0 = (lo + hi) / 2;
rows.forEach(r => { r.status = rand() < sigmoid(logit(r, b0)) ? 1 : 0; });

// ---------- sujeiras realistas: outliers e faltantes ----------
[[11, 144], [57, 144], [811, 123], [2023, 123]].forEach(([i, v]) => { rows[i].age = v; });
[[0, 123], [210, 123]].forEach(([i, v]) => { rows[i].emp = v; });
rows.forEach(r => {
  if (rand() < 0.0275) r.emp = '';
  if (rand() < 0.0956) r.rate = '';
});

const header = 'person_age,person_income,person_home_ownership,person_emp_length,loan_intent,loan_grade,loan_amnt,loan_int_rate,loan_status,loan_percent_income,cb_person_default_on_file,cb_person_cred_hist_length';
const lines = rows.map(r => [r.age, r.income, r.home, r.emp, r.intent, r.grade, r.amnt, r.rate, r.status, r.pct, r.priorDefault, r.hist].join(','));
const out = path.join(__dirname, 'cr_loan2.csv');
fs.writeFileSync(out, header + '\n' + lines.join('\n') + '\n');
const dr = rows.reduce((s, r) => s + r.status, 0) / N;
console.log(`Gerado ${out}: ${N} linhas, taxa de default ${(dr * 100).toFixed(2)}%`);
