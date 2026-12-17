require('dotenv').config();
const http = require('http');
const fs = require('fs');
const crypto = require('crypto');
const pg = require('pg');

// ---------- Network hardening (slow / unstable connections) ----------
try { require('dns').setDefaultResultOrder('ipv4first'); } catch {}
try {
  const { Agent, ProxyAgent, setGlobalDispatcher } = require('undici');
  const proxy = process.env.HTTPS_PROXY || process.env.PROXY_URL;
  setGlobalDispatcher(proxy ? new ProxyAgent(proxy) : new Agent({ connect: { timeout: 45000 } }));
} catch {
  console.log('Tip: run "npm install" so undici is available (longer connect timeout).');
}

async function fetchRetry(url, opts = {}, timeoutMs = 25000, tries = 3) {
  let lastErr;
  for (let i = 0; i < tries; i++) {
    try {
      const res = await fetch(url, { ...opts, signal: AbortSignal.timeout(timeoutMs) });
      if ((res.status === 429 || res.status >= 500) && i < tries - 1) {
        const ra = Math.min(Number(res.headers.get('retry-after')) || 0, 60) * 1000;
        console.log(`HTTP ${res.status} from ${new URL(url).host}, retrying (${i + 1}/${tries})`);
        await new Promise((r) => setTimeout(r, Math.max(ra, 1500 * (i + 1))));
        continue;
      }
      return res;
    } catch (e) {
      lastErr = e;
      console.log(`Network error (${(e.cause && e.cause.code) || e.message}) on attempt ${i + 1}/${tries}`);
      await new Promise((r) => setTimeout(r, 1500 * (i + 1)));
    }
  }
  throw lastErr;
}
const { Telegraf, Markup } = require('telegraf');

// =====================================================================
//  Football Predictions Bot — OPTIMIZED VERSION
//  - Handicap: confidence-ranked top N with edge/price/H2H-strict filters
//  - /odds2: edge-filtered slip builder
//  - /smart: joint-probability combo filter
//  - Calibration: always-on favourite-longshot flattening
// =====================================================================

// ---------- Config ----------
const BOT_TOKEN = process.env.BOT_TOKEN;
const FD_KEY = process.env.FOOTBALL_DATA_KEY || '';
const ODDS_KEYS = [...new Set([
  process.env.ODDS_API_KEY, process.env.ODDS_API_KEY_2, process.env.ODDS_API_KEY_3, process.env.ODDS_API_KEY_4,
  ...String(process.env.ODDS_API_KEYS || '').split(','),
].map((k) => String(k || '').trim()).filter(Boolean))];
const ODDS_KEY = ODDS_KEYS[0] || '';
const oddsPool = ODDS_KEYS.map((key, i) => ({ key, n: i + 1, remaining: null, used: null, at: 0, outUntil: 0, alertedDay: '' }));
const ODDS_KEY_RETRY_MS = Number(process.env.ODDS_KEY_RETRY_HOURS || 3) * 3600e3;
const oddsPick = () => oddsPool.find((k) => k.outUntil <= Date.now()) || null;
const AI_KEY = process.env.AI_API_KEY || '';
function detectProvider() {
  if (process.env.AI_PROVIDER) return process.env.AI_PROVIDER.toLowerCase();
  if (process.env.AI_BASE_URL) return 'custom';
  if (process.env.GROQ_API_KEY) return 'groq';
  if (process.env.OPENROUTER_API_KEY) return 'openrouter';
  if (process.env.GEMINI_API_KEY) return 'gemini';
  if (process.env.HF_TOKEN) return 'hf';
  return 'off';
}
const PROVIDER = detectProvider();
const PRESETS = {
  groq: { url: 'https://api.groq.com/openai/v1', models: 'openai/gpt-oss-20b,openai/gpt-oss-120b', key: process.env.GROQ_API_KEY || AI_KEY, conc: 2 },
  openrouter: { url: 'https://openrouter.ai/api/v1', models: 'meta-llama/llama-3.3-70b-instruct:free,qwen/qwen-2.5-72b-instruct:free', key: process.env.OPENROUTER_API_KEY || AI_KEY, conc: 2 },
  gemini: { url: 'https://generativelanguage.googleapis.com/v1beta/openai', models: 'gemini-2.0-flash,gemini-1.5-flash', key: process.env.GEMINI_API_KEY || AI_KEY, conc: 2 },
  hf: { url: 'https://router.huggingface.co/v1', models: 'meta-llama/Llama-3.1-8B-Instruct,Qwen/Qwen2.5-7B-Instruct', key: process.env.HF_TOKEN || AI_KEY, conc: 3 },
  pollinations: { url: 'https://text.pollinations.ai/openai', models: 'openai,mistral', key: '', conc: 1 },
  ollama: { url: 'http://localhost:11434/v1', models: 'qwen2.5:3b', key: '', conc: 1 },
  custom: { url: process.env.AI_BASE_URL || '', models: '', key: AI_KEY, conc: 3 },
};
const PRESET = PRESETS[PROVIDER] || PRESETS.pollinations;
const KEYED = ['groq', 'openrouter', 'gemini', 'hf'];
const AI_BASE_URL = (process.env.AI_BASE_URL || PRESET.url).replace(/\/+$/, '');
const AI_USE_KEY = PRESET.key;
const HF_MODELS = (process.env.AI_MODELS || (PROVIDER === 'hf' ? process.env.HF_MODELS : '') || PRESET.models).split(',').map((x) => x.trim()).filter(Boolean);
const AI_ON = PROVIDER !== 'off' && HF_MODELS.length > 0 && !!AI_BASE_URL && (!KEYED.includes(PROVIDER) || !!AI_USE_KEY);
const AI_TIMEOUT_MS = Number(process.env.AI_TIMEOUT_SEC || (PROVIDER === 'ollama' ? 180 : 60)) * 1000;
const AI_CONCURRENCY = Number(process.env.AI_CONCURRENCY || PRESET.conc);
const TZ = process.env.TIMEZONE || 'Africa/Lagos';
const CACHE_MS = Number(process.env.CACHE_MINUTES || 180) * 60 * 1000;
const SEASON_CACHE_MS = 6 * 60 * 60 * 1000;

// === OPTIMIZED: Combo / Smart ===
const COMBO_DC = process.env.COMBO_DC !== 'off';
const COMBO_GOALS = process.env.COMBO_GOALS !== 'off';
const COMBO_MIN_ODDS = Number(process.env.COMBO_MIN_ODDS || 1.35);           // was 1.15
const COMBO_MARGIN = Number(process.env.COMBO_MARGIN || 0.08);               // was 0.06
const COMBO_MIN_JOINT_P = Number(process.env.COMBO_MIN_JOINT_P || 0.60);     // NEW: 60%+ joint prob

// === OPTIMIZED: Handicap ===
const HCP_LINE = Math.max(1, Math.round(Number(process.env.HCP_LINE || 3)));
const HCP_N = Math.max(1, Number(process.env.HCP_N || 5));
const HCP_MAX_WINS = Math.max(0, Number(process.env.HCP_MAX_WINS ?? 0));     // was 1
const HCP_HIST_STRICT = /^(on|1|true|yes)$/i.test(String(process.env.HCP_HIST_STRICT || 'on')); // was off
const HCP_MIN_GAP = Number(process.env.HCP_MIN_GAP || 0.05);                 // was 0.03
const HCP_MIN_P = Number(process.env.HCP_MIN_P || 0.55);                     // was 0
const HCP_ODDS_ON = String(process.env.HCP_ODDS || 'on').toLowerCase() !== 'off';
const HCP_ODDS_MAX = Number(process.env.HCP_ODDS_MAX || 10);
const HCP_UNPRICED = String(process.env.HCP_UNPRICED || 'off').toLowerCase() !== 'off'; // was on
const HCP_COUNT = Number(process.env.HCP_COUNT || 15);                       // was 8
const HCP_H2H_MAX = Number(process.env.HCP_H2H_MAX || 25);
const HCP_TIE_WINS = /^(on|1|true|yes)$/i.test(String(process.env.HCP_TIE_WINS || 'off'));
const HCP_MIN_EDGE = Number(process.env.HCP_MIN_EDGE || 0.04);               // NEW: 4% edge
const HCP_MAX_ODDS = Number(process.env.HCP_MAX_ODDS || 2.10);               // NEW: no longshots

// === OPTIMIZED: Best 3 ===
const TOP_RANK_EXCLUDE = Number(process.env.TOP_RANK_EXCLUDE || 6);          // was 4
const MIN_BEST3_GAMES = Number(process.env.MIN_BEST3_GAMES || 8);            // was 5
const BEST3_MIN_CONF = Number(process.env.BEST3_MIN_CONF || 0.55);           // was 0.4

// === OPTIMIZED: Weights ===
let W_MKT = Number(process.env.W_MARKET || 0.65);                            // was 0.62
let W_FORM = Number(process.env.W_FORM || 0.28);                             // was 0.30
const W_AI = Number(process.env.W_AI || 0.04);                               // was 0.05
const CAL_MIN = Number(process.env.CAL_MIN || 40);                           // was 120

// === Other config ===
const WEEK_FLOOR = Number(process.env.WEEK_FLOOR || 0.65);                   // was 0.55
const W_ELO = Number(process.env.W_ELO || 0.25);
const ELO_K = Number(process.env.ELO_K || 22);
const ELO_HA = Number(process.env.ELO_HA || 60);
const MOMENTUM = Number(process.env.MOMENTUM || 0.03);
const VENUE_ADJ_ON = process.env.VENUE_ADJ !== 'off';
const H2H_ADJ_ON = process.env.H2H_ADJ !== 'off';
const REST_ADJ_ON = process.env.REST_ADJ !== 'off';
const WEEK_DAYS = Number(process.env.WEEK_DAYS || 7);
const WEEK_PER_DAY = Number(process.env.WEEK_PER_DAY || 3);                  // was 2
const WEEK_MIN_P = Number(process.env.WEEK_MIN_P || 0.72);                   // was 0.7
const WEEK_AI_PER_DAY = Number(process.env.WEEK_AI_PER_DAY || 6);
const MIN_PICK_ODDS = Number(process.env.MIN_PICK_ODDS || 1.30);             // was 1.15
const MAX_AI_MATCHES = Number(process.env.MAX_AI_MATCHES || 40);
const JURY_SIZE = Number(process.env.JURY_SIZE || 5);
const JURY_MIN = Number(process.env.JURY_MIN || 2);
const JURY_PAR = Number(process.env.JURY_PARALLEL || 2);
const JURY_VETO = Number(process.env.JURY_VETO || 0.08);
const JURY_STRICT = process.env.JURY_STRICT === 'on';
const JURY_DEEP = process.env.JURY_DEEP !== 'off';
const JURY_REQUIRE = process.env.JURY_REQUIRE || 'all';
const JURY_POOL_TOP = Number(process.env.JURY_POOL_TOP || 40);
const JURY_WAIT_MS = Number(process.env.JURY_WAIT_SEC || 120) * 1000;
const JURY_INTEL_MS = Number(process.env.JURY_INTEL_SEC || 20) * 1000;
const PRED_KEEP_HOURS = Number(process.env.PRED_KEEP_HOURS || 30);
const AI_MAX_DEV = Number(process.env.AI_MAX_DEV || 0.08);
const FORM_HALF_LIFE_DAYS = Number(process.env.FORM_HALF_LIFE_DAYS || 75);
const DC_RHO = Number(process.env.DC_RHO || -0.1);
const GOAL_CAP = Number(process.env.GOAL_CAP || 5);
const PREV_SEASON_ON = process.env.PREV_SEASON !== 'off';
const PREV_WEIGHT = Number(process.env.PREV_WEIGHT || 0.4);
const DISAGREE_PENALTY = Number(process.env.DISAGREE_PENALTY || 0.5);
const ODDS_REGIONS = process.env.ODDS_REGIONS || 'eu';
const OUTLIER_DEV = Number(process.env.OUTLIER_DEV || 0.07);
const PRED_LOG = process.env.PRED_LOG || './predictions.json';

// === OPTIMIZED: Big clubs (25+ clubs) ===
const BIG_CLUBS = [
  'Manchester City', 'Manchester United', 'Liverpool', 'Arsenal', 'Chelsea', 'Tottenham',
  'Real Madrid', 'Barcelona', 'Atletico Madrid', 'Bayern Munich', 'Borussia Dortmund',
  'Juventus', 'Inter Milan', 'AC Milan', 'Napoli', 'Paris Saint-Germain', 'PSG',
  'Ajax', 'Benfica', 'Porto', 'Sporting CP', 'Celtic', 'Rangers',
  'Boca Juniors', 'River Plate', 'Flamengo', 'Palmeiras',
].concat((process.env.EXTRA_BIG_CLUBS || '').split(',').map((x) => x.trim()).filter(Boolean));
const PAGE_SIZE = 6;

if (!BOT_TOKEN || !FD_KEY || !process.env.DATABASE_URL) {
  console.error('Missing BOT_TOKEN, FOOTBALL_DATA_KEY or DATABASE_URL in .env');
  process.exit(1);
}

// Health server + Paystack webhook
let paystackWebhook = null;
const TG_PATH = '/tg/' + crypto.createHash('sha256').update('path:' + BOT_TOKEN).digest('hex').slice(0, 24);
const TG_SECRET = crypto.createHash('sha256').update('secret:' + BOT_TOKEN).digest('hex').slice(0, 32);
let tgWebhook = null;
if (process.env.PORT || process.env.ENABLE_HEALTH_SERVER === 'true' || process.env.PAYSTACK_SECRET_KEY) {
  const PORT = process.env.PORT || 3000;
  http
    .createServer((req, res) => {
      const path = (req.url || '').split('?')[0];
      if (req.method === 'POST' && path === '/paystack/webhook' && paystackWebhook) return paystackWebhook(req, res);
      if (req.method === 'POST' && path === TG_PATH) { if (tgWebhook) return tgWebhook(req, res); res.writeHead(503); return res.end(); }
      if (req.method === 'GET' && path === '/paystack/callback') {
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        return res.end('<meta name="viewport" content="width=device-width,initial-scale=1"><body style="font-family:sans-serif;text-align:center;padding:3em"><h2>✅ Payment received</h2><p>Go back to Telegram — Premium unlocks within seconds. If not, tap "I have paid" in the bot.</p></body>');
      }
      res.writeHead(200, { 'Content-Type': 'text/plain' });
      res.end('Football bot is running');
    })
    .listen(PORT, '0.0.0.0', () => console.log('Health server on port ' + PORT));
}

const COMP_TO_ODDS = {
  PL: 'soccer_epl', ELC: 'soccer_efl_champ', BL1: 'soccer_germany_bundesliga', SA: 'soccer_italy_serie_a',
  PD: 'soccer_spain_la_liga', FL1: 'soccer_france_ligue_one', DED: 'soccer_netherlands_eredivisie',
  PPL: 'soccer_portugal_primeira_liga', CL: 'soccer_uefa_champs_league', BSA: 'soccer_brazil_campeonato',
  EC: 'soccer_uefa_european_championship', WC: 'soccer_fifa_world_cup',
};

// ---------- Small helpers ----------
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const pct = (x) => Math.round(x * 100);
const localDate = (d) => new Intl.DateTimeFormat('en-CA', { timeZone: TZ, year: 'numeric', month: '2-digit', day: '2-digit' }).format(d);
const fmtTime = (ms) => new Intl.DateTimeFormat('en-GB', { timeZone: TZ, hour: '2-digit', minute: '2-digit', hour12: false }).format(new Date(ms));
const fmtDate = (iso) => new Intl.DateTimeFormat('en-GB', { timeZone: TZ, day: '2-digit', month: 'short' }).format(new Date(iso));

const cache = new Map();
function cached(key, ttlMs, fn) {
  const c = cache.get(key);
  if (c && c.exp > Date.now()) return Promise.resolve(c.val);
  if (c && c.pending) return c.pending;
  const pending = fn().then((val) => { cache.set(key, { val, exp: Date.now() + ttlMs }); return val; }).catch((e) => { cache.delete(key); throw e; });
  cache.set(key, { pending, exp: 0 });
  return pending;
}
setInterval(() => { const now = Date.now(); for (const [k, v] of cache) if (!v.pending && v.exp <= now) cache.delete(k); }, 30 * 60e3).unref();

async function pool(items, n, fn) {
  const out = new Array(items.length);
  let i = 0;
  await Promise.all(Array.from({ length: Math.min(n, items.length) }, async () => {
    while (i < items.length) { const idx = i++; out[idx] = await fn(items[idx], idx); }
  }));
  return out;
}

// ---------- football-data.org ----------
let fdChain = Promise.resolve();
function fdGet(path) {
  const run = async () => {
    const res = await fetchRetry('https://api.football-data.org/v4' + path, { headers: { 'X-Auth-Token': FD_KEY } });
    if (!res.ok) throw new Error(`football-data ${res.status} on ${path}`);
    return res.json();
  };
  const p = fdChain.then(run, run);
  fdChain = p.then(() => sleep(6500), () => sleep(6500));
  return p;
}
function getSeason(code) {
  if (String(code).startsWith('X:')) return Promise.resolve([]);
  return cached('season:' + code, SEASON_CACHE_MS, async () => {
    const data = await fdGet(`/competitions/${code}/matches?status=FINISHED`);
    return data.matches || [];
  });
}
function seasonStartYear(code) {
  const d = new Date();
  if (code === 'BSA') return d.getUTCFullYear();
  return d.getUTCMonth() >= 6 ? d.getUTCFullYear() : d.getUTCFullYear() - 1;
}
const prevFail = new Map();
function getPrevSeason(code) {
  if (!PREV_SEASON_ON || !(DOMESTIC.has(code) || code === 'CL') || (prevFail.get(code) || 0) > Date.now()) return Promise.resolve([]);
  return cached('prev:' + code, 24 * 3600e3, async () => {
    const data = await fdGet(`/competitions/${code}/matches?season=${seasonStartYear(code) - 1}&status=FINISHED`);
    return data.matches || [];
  }).catch((e) => { prevFail.set(code, Date.now() + 3600e3); console.log('Previous season unavailable for', code, '-', e.message); return []; });
}

// ---------- Team-name matching ----------
const STOP = new Set(['fc', 'afc', 'cf', 'sc', 'ac', 'as', 'fk', 'sv', 'the', 'and', 'de', 'club', '1', '04', '05', '09']);
const ALIASES = [
  [/\bwolves\b/g, 'wolverhampton wanderers'], [/\bspurs\b/g, 'tottenham hotspur'],
  [/\bman city\b/g, 'manchester city'], [/\bman (utd|united)\b/g, 'manchester united'],
  [/\bpsg\b/g, 'paris saint germain'], [/\bnewcastle utd\b/g, 'newcastle united'],
];
function toks(s) {
  let t = s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/&/g, ' ');
  for (const [re, rep] of ALIASES) t = t.replace(re, rep);
  return t.replace(/[^a-z0-9 ]/g, ' ').split(/\s+/).filter((x) => x && !STOP.has(x));
}
function tokMatch(a, b) { if (a === b) return true; const [s, l] = a.length <= b.length ? [a, b] : [b, a]; return s.length >= 4 && l.startsWith(s); }
function nameScore(a, b) {
  const A = toks(a), B = toks(b);
  if (!A.length || !B.length) return 0;
  let hit = 0; for (const x of A) if (B.some((y) => tokMatch(x, y))) hit++;
  return hit / Math.min(A.length, B.length);
}

// === OPTIMIZED: New helper functions ===
// Value gate — model probability must beat implied odds by minEdge
function hasValue(prob, price, minEdge = 0.04) {
  if (!price || !Number.isFinite(price)) return false;
  return prob - 1 / price >= minEdge;
}

// Handicap confidence score — ranks candidates so the best N are shown
function hcpConfidence(m, st, hcpProb, realPrice) {
  let score = hcpProb * 40;                                                    // model probability (40%)
  if (realPrice && realPrice > 1) {
    const edge = Math.max(0, hcpProb - 1 / realPrice);
    score += Math.min(edge, 0.12) * 100 * 0.25;                                // edge (30%, capped at 12%)
  }
  const favForm = (st.hs && st.hs.ppg != null) ? st.hs.ppg : 1.5;
  score += (favForm / 3) * 15;                                                 // favourite form (15%)
  if (st.h2h && st.h2h.length) {
    const hit = st.h2h.filter((x) => x.includes(m.home)).length;
    score += (hit / st.h2h.length) * 15;                                       // H2H presence (15%)
  }
  return score;
}

// Joint probability for combos (double chance + both teams to score) from the score grid
function comboJointProb(st, combo) {
  if (!st || !st.form) return null;
  const grid = scoreGrid(st.form.lh, st.form.la);
  let p = 0;
  grid.forEach((row, i) => row.forEach((cell, j) => {
    const h = i, a = j;
    const dcOk = !combo.dc ? true
      : combo.dc === '1X' ? h >= a
      : combo.dc === 'X2' ? a >= h
      : combo.dc === '12' ? h !== a : true;
    const ggOk = !combo.gg ? true
      : combo.gg === 'GG' ? (h > 0 && a > 0)
      : combo.gg === 'NG' ? (h === 0 || a === 0) : true;
    if (dcOk && ggOk) p += cell;
  }));
  return p;
}

// ---------- The Odds API ----------
function devig(inv) {
  const sum = inv.H + inv.D + inv.A;
  if (sum <= 1.0001) return { H: inv.H / sum, D: inv.D / sum, A: inv.A / sum };
  let lo = 1, hi = 6;
  for (let i = 0; i < 40; i++) {
    const c = (lo + hi) / 2;
    if (Math.pow(inv.H, c) + Math.pow(inv.D, c) + Math.pow(inv.A, c) > 1) lo = c; else hi = c;
  }
  const c = (lo + hi) / 2;
  const f = { H: Math.pow(inv.H, c), D: Math.pow(inv.D, c), A: Math.pow(inv.A, c) };
  const t = f.H + f.D + f.A;
  return { H: f.H / t, D: f.D / t, A: f.A / t };
}
const SHARP_BOOKS = { pinnacle: 4, betfair_ex_eu: 3, betfair_ex_uk: 3, matchbook: 2, smarkets: 2 };

const ODDS_GAP_MS = Number(process.env.ODDS_GAP_MS || 400);
let oddsNextAt = 0;
let oddsCooldownUntil = 0;
async function oddsGet(url, timeoutMs = 20000, tries = 2) {
  let res, attempt = 0, rotations = 0;
  while (attempt < tries) {
    const k = oddsPick();
    if (!k) return new Response('all Odds API keys are out of credits', { status: 402 });
    const start = Math.max(Date.now(), oddsCooldownUntil, oddsNextAt);
    oddsNextAt = start + ODDS_GAP_MS;
    if (start > Date.now()) await sleep(start - Date.now());
    res = await fetchRetry(url.replace('{KEY}', encodeURIComponent(k.key)), { headers: FEED_HEADERS }, timeoutMs, 1);
    res.oddsKey = k;
    if (res.status === 401 || res.status === 402) {
      let body = '';
      try { body = await res.clone().text(); } catch (e) {}
      oddsKeyOut(k, /OUT_OF_USAGE_CREDITS/i.test(body) || res.status === 402 ? 'out of credits' : 'rejected (invalid key?)', /OUT_OF_USAGE_CREDITS/i.test(body) ? ODDS_KEY_RETRY_MS : 24 * 3600e3);
      if (++rotations <= oddsPool.length && oddsPick()) continue;
      return res;
    }
    if (res.status !== 429) return res;
    attempt++;
    const ra = Number(res.headers.get('retry-after'));
    const cool = Math.min(Math.max(ra > 0 ? ra * 1000 : 20000 * attempt, 5000), 90000);
    oddsCooldownUntil = Date.now() + cool;
    console.log(`Odds API rate-limited (429) - pausing ${Math.round(cool / 1000)}s`);
  }
  return res;
}
function oddsKeyOut(k, why, retryMs) {
  if (k.outUntil > Date.now()) return;
  k.outUntil = Date.now() + retryMs; k.remaining = 0;
  const next = oddsPick();
  console.log(`Odds API key #${k.n} ${why}` + (next ? ` - switching to key #${next.n}` : ' - no keys left'));
  if (typeof notifyAdmins === 'function') {
    notifyAdmins(`⚠️ Odds API key #${k.n} ${why}. ` + (next ? `Now using key #${next.n} of ${oddsPool.length}.` : `<b>No keys left</b> - using saved odds until a key is topped up (retry in ${Math.round(retryMs / 3600e3)}h).`)).catch(() => {});
  }
  refreshOddsCredits();
}
async function fetchOddsLive(sportKey) {
  if (!ODDS_KEY) return [];
  const url = `https://api.the-odds-api.com/v4/sports/${sportKey}/odds?regions=${encodeURIComponent(ODDS_REGIONS)}&markets=h2h&oddsFormat=decimal&apiKey={KEY}`;
  const res = await oddsGet(url, 25000, 2);
  noteCredits(res);
  if (!res.ok) throw new Error('Odds API ' + res.status);
  const events = await res.json();
  const KS = ['H', 'D', 'A'];
  return events.map((ev) => {
    const books = [];
    for (const bk of ev.bookmakers || []) {
      const mk = (bk.markets || []).find((m) => m.key === 'h2h');
      if (!mk) continue;
      const o = {};
      for (const out of mk.outcomes) {
        if (out.name === ev.home_team) o.H = out.price;
        else if (out.name === ev.away_team) o.A = out.price;
        else if (out.name === 'Draw') o.D = out.price;
      }
      if (!(o.H && o.D && o.A)) continue;
      books.push({ o, fair: devig({ H: 1 / o.H, D: 1 / o.D, A: 1 / o.A }), w: SHARP_BOOKS[bk.key] || 1, title: bk.title || bk.key });
    }
    if (!books.length) return null;
    const consensus = (list) => {
      const sp = { H: 0, D: 0, A: 0 }; let sw = 0;
      for (const b of list) { for (const k of KS) sp[k] += b.fair[k] * b.w; sw += b.w; }
      return { H: sp.H / sw, D: sp.D / sw, A: sp.A / sw };
    };
    let used = books;
    let probs = consensus(used);
    if (books.length >= 5) {
      const kept = books.filter((b) => b.w > 1 || KS.every((k) => Math.abs(b.fair[k] - probs[k]) <= OUTLIER_DEV));
      if (kept.length >= 3 && kept.length < books.length) { used = kept; probs = consensus(used); }
    }
    const n = used.length;
    const avg = (k) => used.reduce((s, b) => s + b.o[k], 0) / n;
    const mx = (k) => Math.max(...used.map((b) => b.o[k]));
    const mxBk = (k) => used.reduce((a, b) => (b.o[k] > a.o[k] ? b : a)).title;
    return {
      home: ev.home_team, away: ev.away_team, id: ev.id, sport: sportKey, time: new Date(ev.commence_time).getTime(), n,
      odds: { H: avg('H'), D: avg('D'), A: avg('A') },
      best: { H: mx('H'), D: mx('D'), A: mx('A') },
      bestBk: { H: mxBk('H'), D: mxBk('D'), A: mxBk('A') },
      probs,
    };
  }).filter(Boolean);
}

const ODDS_PERSIST_MS = Number(process.env.ODDS_PERSIST_MIN || 60) * 60e3;
async function oddsDbGet(key, maxAgeMs) {
  if (!dbReady) return null;
  try {
    const r = await q('SELECT data, at FROM odds_cache WHERE key = $1', [key]);
    if (r.rows.length && Date.now() - Number(r.rows[0].at) < maxAgeMs) return { data: r.rows[0].data, at: Number(r.rows[0].at) };
  } catch (e) { console.log('odds_cache read failed:', e.message); }
  return null;
}
async function oddsDbSet(key, data) {
  if (!dbReady) return;
  try { await q('INSERT INTO odds_cache (key, data, at) VALUES ($1, $2, $3) ON CONFLICT (key) DO UPDATE SET data = EXCLUDED.data, at = EXCLUDED.at', [key, JSON.stringify(data), Date.now()]); }
  catch (e) { console.log('odds_cache write failed:', e.message); }
}
async function fetchOdds(sportKey, opts = {}) {
  const key = 'odds:' + sportKey;
  if (!opts.fresh) {
    const hit = await oddsDbGet(key, ODDS_PERSIST_MS);
    if (hit && Array.isArray(hit.data)) return hit.data;
  }
  try {
    const ev = await fetchOddsLive(sportKey);
    oddsDbSet(key, ev);
    return ev;
  } catch (e) {
    const old = await oddsDbGet(key, 6 * 3600e3);
    if (old && Array.isArray(old.data)) { console.log(`Odds API failed for ${sportKey} (${e.message}) - using saved odds from ${Math.round((Date.now() - old.at) / 60e3)} min ago`); return old.data; }
    throw e;
  }
}
function findOdds(fix, events) {
  let best = null, bestScore = 0;
  for (const ev of events) {
    if (Math.abs(ev.time - fix.utc) > 6 * 3600e3) continue;
    const a = nameScore(fix.home, ev.home), b = nameScore(fix.away, ev.away);
    if (a <= 0.5 || b <= 0.5) continue;
    if (a + b > bestScore) { bestScore = a + b; best = ev; }
  }
  return best;
}

// ---------- EXTRA fixtures (ESPN + TheSportsDB) ----------
const EXTRA_ON = process.env.EXTRA_FIXTURES !== 'false';
const EXTRA_ODDS_ON = process.env.EXTRA_ODDS !== 'false';
const EXTRA_ODDS_MAX = Number(process.env.EXTRA_ODDS_MAX || 5);
const ESPN_LEAGUES = {
  'eng.3': 'England League One', 'eng.4': 'England League Two', 'eng.fa': 'FA Cup', 'eng.league_cup': 'EFL Cup',
  'esp.2': 'Spain Segunda', 'esp.copa_del_rey': 'Copa del Rey', 'ger.2': 'Germany 2. Bundesliga', 'ita.2': 'Italy Serie B',
  'fra.2': 'France Ligue 2', 'bel.1': 'Belgium Pro League', 'sco.1': 'Scottish Premiership', 'tur.1': 'Turkey Super Lig',
  'gre.1': 'Greece Super League', 'aut.1': 'Austria Bundesliga', 'sui.1': 'Swiss Super League', 'den.1': 'Denmark Superliga',
  'nor.1': 'Norway Eliteserien', 'swe.1': 'Sweden Allsvenskan', 'rus.1': 'Russian Premier League',
  'uefa.europa': 'Europa League', 'uefa.europa.conf': 'Conference League', 'uefa.nations': 'UEFA Nations League',
  'fifa.friendly': 'International Friendly', 'conmebol.libertadores': 'Copa Libertadores', 'conmebol.sudamericana': 'Copa Sudamericana',
  'arg.1': 'Argentina Liga', 'usa.1': 'MLS', 'mex.1': 'Liga MX', 'jpn.1': 'J1 League', 'chn.1': 'Chinese Super League',
  'aus.1': 'A-League', 'ksa.1': 'Saudi Pro League', 'caf.champions': 'CAF Champions League', 'caf.confed': 'CAF Confederation Cup',
  'concacaf.champions': 'CONCACAF Champions Cup', 'rsa.1': 'South Africa PSL',
  'eng.1': 'Premier League', 'eng.2': 'Championship', 'esp.1': 'La Liga', 'ger.1': 'Bundesliga', 'ita.1': 'Serie A',
  'fra.1': 'Ligue 1', 'ned.1': 'Eredivisie', 'por.1': 'Primeira Liga', 'bra.1': 'Brasileirao', 'uefa.champions': 'Champions League',
};
for (const part of (process.env.EXTRA_LEAGUES || '').split(',')) {
  const [slug, ...nm] = part.split(':'); if (slug && slug.trim()) ESPN_LEAGUES[slug.trim()] = nm.join(':').trim() || slug.trim();
}
const ESPN_TO_ODDS = {
  'eng.3': 'soccer_england_league1', 'eng.4': 'soccer_england_league2', 'esp.2': 'soccer_spain_segunda_division',
  'ger.2': 'soccer_germany_bundesliga2', 'ita.2': 'soccer_italy_serie_b', 'fra.2': 'soccer_france_ligue_two',
  'bel.1': 'soccer_belgium_first_div', 'sco.1': 'soccer_spl', 'tur.1': 'soccer_turkey_super_league', 'gre.1': 'soccer_greece_super_league',
  'aut.1': 'soccer_austria_bundesliga', 'sui.1': 'soccer_switzerland_superleague', 'den.1': 'soccer_denmark_superliga',
  'nor.1': 'soccer_norway_eliteserien', 'swe.1': 'soccer_sweden_allsvenskan', 'uefa.europa': 'soccer_uefa_europa_league',
  'uefa.europa.conf': 'soccer_uefa_europa_conference_league', 'conmebol.libertadores': 'soccer_conmebol_copa_libertadores',
  'arg.1': 'soccer_argentina_primera_division', 'usa.1': 'soccer_usa_mls', 'mex.1': 'soccer_mexico_ligamx',
  'jpn.1': 'soccer_japan_j_league', 'chn.1': 'soccer_china_superleague', 'aus.1': 'soccer_australia_aleague',
  'eng.fa': 'soccer_fa_cup', 'eng.league_cup': 'soccer_efl_cup', 'uefa.nations': 'soccer_uefa_nations_league',
};
const ODDS_TO_ESPN = Object.fromEntries(Object.entries(ESPN_TO_ODDS).map(([slug, key]) => [key, slug]));
const ymd = (ms) => new Date(ms).toISOString().slice(0, 10).replace(/-/g, '');
const extraIdOf = (espnId) => {
  const n = Number(espnId);
  if (Number.isFinite(n) && n > 0) return 9e12 + n;
  return 9e12 + parseInt(crypto.createHash('md5').update(String(espnId)).digest('hex').slice(0, 8), 16);
};
const extraDiag = { at: 0, espnLeagues: 0, espnOk: 0, espnFail: 0, espnMissing: 0, oxCount: 0, oxErr: '', firstErr: '', espnCount: 0, sdbCount: 0, sdbErr: '', kept: 0, withOdds: 0 };
const FEED_HEADERS = { 'User-Agent': 'Mozilla/5.0 (compatible; FootballBot/1.0)', Accept: 'application/json' };
async function espnJson(slug, dateStr) {
  const base = `https://site.api.espn.com/apis/site/v2/sports/soccer/${slug}/scoreboard`;
  const variants = [`${base}?dates=${dateStr}`, base, `https://site.web.api.espn.com/apis/site/v2/sports/soccer/${slug}/scoreboard?dates=${dateStr}`];
  let last = ''; const codes = [];
  for (const url of variants) {
    try {
      const res = await fetchRetry(url, { headers: FEED_HEADERS }, 15000, 2);
      if (res.ok) return await res.json();
      last = `HTTP ${res.status}`; codes.push(res.status);
      if (res.status === 404) { const e = new Error(last); e.missing = true; throw e; }
    } catch (e) { if (e.missing) throw e; last = (e.cause && e.cause.code) || e.message; codes.push(0); }
  }
  if (codes.length && codes.every((c) => c === 400 || c === 404)) { const e = new Error(last); e.missing = true; throw e; }
  throw new Error(last);
}
async function espnLeague(slug, today) {
  const dates = [ymd(Date.now())];
  if (/^(usa|mex|arg|bra|conmebol|concacaf)/.test(slug)) dates.push(ymd(Date.now() - 864e5));
  const out = []; let answered = false;
  for (const d of dates) {
    let data;
    try { data = await espnJson(slug, d); }
    catch (e) { if (e.missing) { extraDiag.espnMissing++; return out; } if (!extraDiag.firstErr) extraDiag.firstErr = `${slug}: ${e.message}`; continue; }
    answered = true;
    for (const ev of data.events || []) {
      const st = ev.status && ev.status.type && ev.status.type.state;
      if (st && st !== 'pre') continue;
      const utc = new Date(ev.date).getTime();
      if (!Number.isFinite(utc) || localDate(new Date(utc)) !== today) continue;
      const comp = (ev.competitions || [])[0];
      const h = comp && (comp.competitors || []).find((c) => c.homeAway === 'home');
      const a = comp && (comp.competitors || []).find((c) => c.homeAway === 'away');
      if (!h || !a || !h.team || !a.team) continue;
      const id = extraIdOf(ev.id);
      if (out.some((x) => x.id === id)) continue;
      out.push({ id, comp: 'X:' + slug, compName: ESPN_LEAGUES[slug] || slug, slug, extra: true,
        home: h.team.shortDisplayName || h.team.displayName, away: a.team.shortDisplayName || a.team.displayName,
        homeFull: h.team.displayName || h.team.shortDisplayName, awayFull: a.team.displayName || a.team.shortDisplayName,
        homeId: null, awayId: null, espnHomeId: h.team.id, espnAwayId: a.team.id, utc, odds: null });
    }
  }
  if (answered) extraDiag.espnOk++; else extraDiag.espnFail++;
  return out;
}
async function sportsDbDay(dateStr, today) {
  try {
    let res = null;
    for (const key of ['3', '123']) { res = await fetchRetry(`https://www.thesportsdb.com/api/v1/json/${key}/eventsday.php?d=${dateStr}&s=Soccer`, { headers: FEED_HEADERS }, 20000, 2); if (res.ok) break; }
    if (!res.ok) { extraDiag.sdbErr = 'HTTP ' + res.status; return []; }
    const data = await res.json(); const out = [];
    for (const ev of data.events || []) {
      if (!ev.strHomeTeam || !ev.strAwayTeam) continue;
      const stt = String(ev.strStatus || '').toLowerCase();
      if (ev.intHomeScore != null && ev.intHomeScore !== '') continue;
      if (stt && !['not started', 'ns', 'scheduled', 'time to be defined', 'tbd'].includes(stt)) continue;
      const iso = ev.strTimestamp ? ev.strTimestamp : `${ev.dateEvent}T${ev.strTime || '12:00:00'}`;
      const utc = new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : iso + 'Z').getTime();
      if (!Number.isFinite(utc) || localDate(new Date(utc)) !== today) continue;
      out.push({ id: 8e12 + (Number(ev.idEvent) || 0), comp: 'X:sdb:' + (ev.idLeague || '0'), compName: ev.strLeague || 'Other football', slug: null, extra: true,
        home: ev.strHomeTeam, away: ev.strAwayTeam, homeFull: ev.strHomeTeam, awayFull: ev.strAwayTeam, homeId: null, awayId: null, utc, odds: null });
    }
    return out;
  } catch (e) { extraDiag.sdbErr = (e.cause && e.cause.code) || e.message; return []; }
}
const espnTeamFail = new Map(), espnSlugDead = new Map();
async function espnTeamGames(slug, teamId) {
  if (!slug || !teamId) return [];
  if ((espnSlugDead.get(slug) || 0) > Date.now()) return [];
  const key = 'espnteam:' + slug + ':' + teamId;
  if ((espnTeamFail.get(key) || 0) > Date.now()) return [];
  try {
    return await cached(key, 12 * 3600e3, async () => {
      const urls = [`https://site.api.espn.com/apis/site/v2/sports/soccer/${slug}/teams/${teamId}/schedule`, `https://site.web.api.espn.com/apis/site/v2/sports/soccer/${slug}/teams/${teamId}/schedule`];
      let data = null, lastStatus = '';
      for (const url of urls) { const res = await fetchRetry(url, { headers: FEED_HEADERS }, 12000, 2); if (res.ok) { data = await res.json(); break; } lastStatus = 'HTTP ' + res.status; }
      if (!data) throw new Error(lastStatus);
      const games = [];
      for (const ev of data.events || []) {
        const comp = (ev.competitions || [])[0]; if (!comp) continue;
        const stt = ((comp.status || ev.status || {}).type) || {};
        if (!(stt.completed === true || stt.state === 'post')) continue;
        const me = (comp.competitors || []).find((c) => String((c.team && c.team.id) || c.id) === String(teamId));
        const other = (comp.competitors || []).find((c) => c !== me);
        if (!me || !other) continue;
        const sc = (c) => Number(c.score && typeof c.score === 'object' ? (c.score.value != null ? c.score.value : c.score.displayValue) : c.score);
        const gf = sc(me), ga = sc(other);
        if (!Number.isFinite(gf) || !Number.isFinite(ga)) continue;
        games.push({ date: ev.date || comp.date, home: me.homeAway === 'home', gf, ga, opp: (other.team && (other.team.shortDisplayName || other.team.displayName)) || 'opponent' });
      }
      return games.sort((a, b) => new Date(b.date) - new Date(a.date));
    });
  } catch (e) {
    if (/403/.test(e.message)) { if (!((espnSlugDead.get(slug) || 0) > Date.now())) console.log(`ESPN team schedules blocked for ${slug} (${e.message}) - skipping this league for 6h`); espnSlugDead.set(slug, Date.now() + 6 * 3600e3); }
    else { espnTeamFail.set(key, Date.now() + 30 * 60e3); console.log('Team history unavailable', slug, teamId, '-', e.message); }
    return [];
  }
}
let sdbChain = Promise.resolve(), sdbBlockedUntil = 0;
const SDB_HISTORY_ON = String(process.env.SDB_HISTORY || 'on').toLowerCase() !== 'off';
function sdbJson(path) {
  const run = async () => {
    if (Date.now() < sdbBlockedUntil) throw new Error('TheSportsDB paused (rate limit)');
    let res = null;
    for (const key of ['3', '123']) { res = await fetchRetry(`https://www.thesportsdb.com/api/v1/json/${key}/${path}`, { headers: FEED_HEADERS }, 15000, 1); if (res.ok) break; if (res.status === 429) { sdbBlockedUntil = Date.now() + 10 * 60e3; console.log('TheSportsDB rate-limited (429) - team-history lookups paused for 10 min'); break; } }
    if (!res || !res.ok) throw new Error('HTTP ' + (res && res.status));
    return res.json();
  };
  const p = sdbChain.then(run, run);
  sdbChain = p.then(() => sleep(2100), () => sleep(2100));
  return p;
}
function sdbTeamId(name) {
  return cached('sdbid:' + name, 7 * 24 * 3600e3, async () => {
    const d = await sdbJson('searchteams.php?t=' + encodeURIComponent(name));
    let best = null, bs = 0;
    for (const t0 of d.teams || []) { if (!/soccer|football/i.test(t0.strSport || '')) continue; const sc = nameScore(name, t0.strTeam || ''); if (sc > bs) { bs = sc; best = t0; } }
    return best && bs >= 0.99 ? best.idTeam : null;
  });
}
const sdbHistFail = new Map();
async function sdbTeamGames(name) {
  if (!SDB_HISTORY_ON || Date.now() < sdbBlockedUntil || !name || (sdbHistFail.get(name) || 0) > Date.now()) return [];
  try {
    return await cached('sdbhist:' + name, 12 * 3600e3, async () => {
      const id = await sdbTeamId(name); if (!id) return [];
      const d = await sdbJson('eventslast.php?id=' + id); const out = [];
      for (const ev of d.results || []) {
        const gh = scoreNum(ev.intHomeScore), ga = scoreNum(ev.intAwayScore);
        if (gh == null || ga == null) continue;
        const home = String(ev.idHomeTeam) === String(id);
        const iso = ev.strTimestamp ? ev.strTimestamp : `${ev.dateEvent}T${ev.strTime || '12:00:00'}`;
        const ms = new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : iso + 'Z').getTime();
        if (!Number.isFinite(ms)) continue;
        out.push({ date: new Date(ms).toISOString(), home, gf: home ? gh : ga, ga: home ? ga : gh, opp: (home ? ev.strAwayTeam : ev.strHomeTeam) || 'opponent' });
      }
      return out.sort((a, b) => new Date(b.date) - new Date(a.date));
    });
  } catch (e) { sdbHistFail.set(name, Date.now() + 30 * 60e3); console.log('TheSportsDB team history unavailable for', name, '-', e.message); return []; }
}
async function teamHistory(slug, espnId, name) {
  let g = await espnTeamGames(slug, espnId);
  if (g.length < 3) { const f = await sdbTeamGames(name); if (f.length > g.length) g = f; }
  return g;
}
async function extraAnalysis(m) {
  const [hg, ag] = await Promise.all([teamHistory(m.slug, m.espnHomeId, m.homeFull), teamHistory(m.slug, m.espnAwayId, m.awayFull)]);
  let form = null;
  if (hg.length >= 3 && ag.length >= 3) {
    const avg = (arr, k) => arr.reduce((x, g) => x + g[k], 0) / arr.length;
    const L = (arr) => arr.slice(0, 10);
    const clampG = (x) => Math.max(0.3, Math.min(3.5, x));
    const lh = clampG(1.08 * (avg(L(hg), 'gf') + avg(L(ag), 'ga')) / 2);
    const la = clampG(0.93 * (avg(L(ag), 'gf') + avg(L(hg), 'ga')) / 2);
    form = { ...poisson1x2(lh, la), lh, la, rel: 0.6 * Math.min(1, Math.min(hg.length, ag.length) / 8) };
  }
  const h2h = hg.filter((g) => nameScore(g.opp, m.awayFull) >= 0.99).slice(0, 3).map((g) => (g.home ? `${m.home} ${g.gf}-${g.ga} ${g.opp}` : `${g.opp} ${g.ga}-${g.gf} ${m.home}`) + ` (${fmtDate(g.date)})`);
  const mkt = m.odds ? m.odds.probs : null;
  const disagree = mkt && form ? 0.5 * ['H', 'D', 'A'].reduce((x, k) => x + Math.abs(mkt[k] - form[k]), 0) : null;
  return { hs: summarise(hg), as: summarise(ag), histH: hg.slice(0, 8), histA: ag.slice(0, 8), form, h2h, mkt, disagree, finalRaw: blendRaw(mkt, form, null), final: blend(mkt, form, null), ai: null };
}

// ---------- The Odds API events day ----------
const oxCache = { day: '', at: 0, partial: false, list: [] };
async function oddsApiEventsDay(today) {
  if (!ODDS_KEY) return [];
  const copy = (l) => l.map((x) => ({ ...x }));
  if (oxCache.day !== today) { const d = await oddsDbGet('oxday:' + today, 45 * 60e3); if (d && d.data && Array.isArray(d.data.list)) Object.assign(oxCache, { day: today, at: d.at, partial: !!d.data.partial, list: d.data.list }); }
  const ttl = oxCache.partial ? 5 * 60e3 : 45 * 60e3;
  if (oxCache.day === today && Date.now() - oxCache.at < ttl) { extraDiag.oxErr = oxCache.partial ? 'rate-limited (partial, cached)' : ''; return copy(oxCache.list); }
  if (Date.now() < oddsCooldownUntil) { extraDiag.oxErr = 'cooling down after 429'; return oxCache.day === today ? copy(oxCache.list) : []; }
  try {
    const iso = (ms) => new Date(ms).toISOString().replace(/\.\d{3}Z$/, 'Z');
    const res = await oddsGet(`https://api.the-odds-api.com/v4/sports/?apiKey={KEY}`, 20000, 2);
    if (!res.ok) { extraDiag.oxErr = 'sports HTTP ' + res.status; return []; }
    const sports = (await res.json()).filter((x) => String(x.key).startsWith('soccer_') && x.active && !x.has_outrights);
    const win = `&commenceTimeFrom=${iso(Date.now())}&commenceTimeTo=${iso(Date.now() + 30 * 3600e3)}`;
    let limited = false;
    const lists = await pool(sports, 2, async (sp) => {
      if (limited) return [];
      try { const r = await oddsGet(`https://api.the-odds-api.com/v4/sports/${sp.key}/events?apiKey={KEY}&dateFormat=iso${win}`, 15000, 1); if (r.status === 429) { limited = true; return []; } if (!r.ok) return []; return (await r.json()).map((ev) => ({ ev, sp })); } catch (e) { return []; }
    });
    const out = [];
    for (const { ev, sp } of lists.flat()) {
      const utc = new Date(ev.commence_time).getTime();
      if (!Number.isFinite(utc) || utc <= Date.now() || localDate(new Date(utc)) !== today) continue;
      out.push({ id: 7e12 + parseInt(crypto.createHash('md5').update(String(ev.id)).digest('hex').slice(0, 8), 16),
        comp: ODDS_TO_ESPN[sp.key] ? 'X:' + ODDS_TO_ESPN[sp.key] : 'X:odds:' + sp.key, compName: (ODDS_TO_ESPN[sp.key] && ESPN_LEAGUES[ODDS_TO_ESPN[sp.key]]) || sp.title || sp.key, slug: null, oddsKey: sp.key, extra: true,
        home: ev.home_team, away: ev.away_team, homeFull: ev.home_team, awayFull: ev.away_team, homeId: null, awayId: null, utc, odds: null });
    }
    Object.assign(oxCache, { day: today, at: Date.now(), partial: limited, list: out });
    oddsDbSet('oxday:' + today, { partial: limited, list: out });
    extraDiag.oxErr = limited ? 'rate-limited (partial)' : '';
    return copy(out);
  } catch (e) { extraDiag.oxErr = (e.cause && e.cause.code) || e.message; return []; }
}
async function getExtraFixtures(today, existing) {
  if (!EXTRA_ON) return [];
  const slugs = Object.keys(ESPN_LEAGUES);
  Object.assign(extraDiag, { at: Date.now(), espnLeagues: slugs.length, espnOk: 0, espnFail: 0, espnMissing: 0, oxCount: 0, oxErr: '', firstErr: '', sdbErr: '' });
  const lists = await pool(slugs, 5, (slug) => espnLeague(slug, today));
  let extras = lists.flat();
  extraDiag.espnCount = extras.length;
  const sdb = (await Promise.all([-1, 0, 1].map((d) => sportsDbDay(new Date(Date.now() + d * 864e5).toISOString().slice(0, 10), today)))).flat();
  extraDiag.sdbCount = sdb.length;
  extras = extras.concat(sdb);
  extraDiag.oxErr = '';
  const ox = await oddsApiEventsDay(today);
  extraDiag.oxCount = ox.length;
  extras = extras.concat(ox);
  const same = (a, b) => Math.abs(a.utc - b.utc) < 3 * 3600e3 && nameScore(a.homeFull, b.homeFull) >= 0.99 && nameScore(a.awayFull, b.awayFull) >= 0.99;
  const seen = [];
  extras = extras.filter((x) => { if (existing.some((f) => same(x, f))) return false; const k = seen.find((f) => same(x, f)); if (k) { if (!k.oddsKey && x.oddsKey) k.oddsKey = x.oddsKey; return false; } seen.push(x); return true; });
  if (ODDS_KEY && EXTRA_ODDS_ON) {
    const keyOf = (x) => x.oddsKey || ESPN_TO_ODDS[x.slug];
    const keysToday = [...new Set(extras.map(keyOf).filter(Boolean))].slice(0, EXTRA_ODDS_MAX);
    for (const ok of keysToday) {
      try { const events = await cached('odds:' + ok, CACHE_MS, () => fetchOdds(ok)); for (const f of extras.filter((x) => keyOf(x) === ok)) f.odds = findOdds({ home: f.homeFull, away: f.awayFull, utc: f.utc }, events); }
      catch (e) { console.log('Extra odds failed for', ok, e.message); }
    }
  }
  extraDiag.kept = extras.length; extraDiag.withOdds = extras.filter((x) => x.odds).length;
  console.log(`Extra fixtures today: ${extras.length} (${extraDiag.withOdds} with odds) | ESPN ${extraDiag.espnCount} (${extraDiag.espnOk}/${extraDiag.espnLeagues} leagues ok${extraDiag.firstErr ? ', first error: ' + extraDiag.firstErr : ''}) | TheSportsDB ${extraDiag.sdbCount}${extraDiag.sdbErr ? ' (' + extraDiag.sdbErr + ')' : ''} | OddsAPI events ${extraDiag.oxCount}${extraDiag.oxErr ? ' (' + extraDiag.oxErr + ')' : ''}`);
  return extras;
}

// ---------- Score feed ----------
const FD_TO_ESPN = { PL: 'eng.1', ELC: 'eng.2', BL1: 'ger.1', SA: 'ita.1', PD: 'esp.1', FL1: 'fra.1', DED: 'ned.1', PPL: 'por.1', CL: 'uefa.champions', BSA: 'bra.1' };
const AMERICAS_RE = /^(usa|mex|arg|bra|conmebol|concacaf|col|chi|uru|per|ecu)/;
const LIVE_USE_FD = process.env.LIVE_USE_FD === 'always';
const raceTimeout = (p, ms, label = 'timeout') => Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error(label)), ms))]);
const scoreNum = (v) => { if (v && typeof v === 'object') v = v.value != null ? v.value : v.displayValue; if (v === undefined || v === null || v === '') return null; const n = Number(v); return Number.isFinite(n) ? n : null; };
function espnGame(ev, slug) {
  const comp = (ev.competitions || [])[0]; if (!comp) return null;
  const h = (comp.competitors || []).find((c) => c.homeAway === 'home');
  const a = (comp.competitors || []).find((c) => c.homeAway === 'away');
  if (!h || !a || !h.team || !a.team) return null;
  const stt = (ev.status && ev.status.type) || (comp.status && comp.status.type) || {};
  const nm = String(stt.name || ''), state = stt.state || 'pre';
  let status = 'NS';
  if (state === 'in') status = /HALFTIME/i.test(nm) ? 'HT' : 'LIVE';
  else if (state === 'post') status = stt.completed === false || /POSTPONED|CANCEL|ABANDON|SUSPEND|FORFEIT|DELAY/i.test(nm) ? 'X' : 'FT';
  if (status === 'X') return null;
  const hs = scoreNum(h.score), as = scoreNum(a.score);
  const aet = /AET|PEN|SHOOT|EXTRA/i.test(nm);
  let hs90 = null, as90 = null;
  if (status === 'FT') {
    if (!aet) { hs90 = hs; as90 = as; }
    else { const l1 = (h.linescores || []).map(scoreNum), l2 = (a.linescores || []).map(scoreNum); if (l1.length >= 2 && l2.length >= 2 && l1[0] != null && l1[1] != null && l2[0] != null && l2[1] != null) { hs90 = l1[0] + l1[1]; as90 = l2[0] + l2[1]; } }
  }
  const clock = String((ev.status && ev.status.displayClock) || '').trim();
  return { src: 'espn', slug, league: ESPN_LEAGUES[slug] || slug,
    home: h.team.shortDisplayName || h.team.displayName, away: a.team.shortDisplayName || a.team.displayName,
    homeFull: h.team.displayName || h.team.shortDisplayName, awayFull: a.team.displayName || a.team.shortDisplayName,
    hs, as, hs90, as90, status, minute: status === 'LIVE' && clock && clock !== "0'" ? clock : '', utc: new Date(ev.date).getTime(), aet };
}
async function espnFeed(dates, budgetMs = 22000) {
  const jobs = [];
  for (const slug of Object.keys(ESPN_LEAGUES)) for (const d of dates) { if (d.onlyAm && !AMERICAS_RE.test(slug)) continue; jobs.push([slug, d.s]); }
  const out = [], st = { ok: 0, fail: 0, firstErr: '' };
  const work = pool(jobs, 8, async ([slug, d]) => { try { const data = await espnJson(slug, d); st.ok++; for (const ev of data.events || []) { const g = espnGame(ev, slug); if (g && Number.isFinite(g.utc)) out.push(g); } } catch (e) { if (!e.missing) { st.fail++; if (!st.firstErr) st.firstErr = `${slug}: ${e.message}`; } } });
  await Promise.race([work, sleep(budgetMs)]);
  return { games: out.slice(), ...st, jobs: jobs.length };
}
async function sdbFeed(dayStr) {
  let res = null;
  for (const key of ['3', '123']) { res = await fetchRetry(`https://www.thesportsdb.com/api/v1/json/${key}/eventsday.php?d=${dayStr}&s=Soccer`, { headers: FEED_HEADERS }, 15000, 2); if (res.ok) break; }
  if (!res || !res.ok) throw new Error('HTTP ' + (res && res.status));
  const data = await res.json(); const out = [], now = Date.now();
  for (const ev of data.events || []) {
    if (!ev.strHomeTeam || !ev.strAwayTeam) continue;
    const s = String(ev.strStatus || '').trim().toLowerCase();
    if (/postp|cancel|abandon|susp|awarded/.test(s)) continue;
    const iso = ev.strTimestamp ? ev.strTimestamp : `${ev.dateEvent}T${ev.strTime || '12:00:00'}`;
    const utc = new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : iso + 'Z').getTime();
    if (!Number.isFinite(utc)) continue;
    const hs = scoreNum(ev.intHomeScore), as = scoreNum(ev.intAwayScore);
    let status = 'NS';
    if (/^(ft|match finished|finished|aet|aot|pen|after extra|after pen)/.test(s)) status = 'FT';
    else if (/^(ht|half ?time)/.test(s)) status = 'HT';
    else if (/^(1h|2h|et|live|in play|\d)/.test(s) || (hs != null && as != null && !/^(ns|not started)/.test(s))) status = now - utc > 3.5 * 3600e3 ? 'FT' : 'LIVE';
    const aet = /aet|aot|pen|extra/.test(s);
    out.push({ src: 'sdb', slug: null, league: ev.strLeague || 'Other football', home: ev.strHomeTeam, away: ev.strAwayTeam, homeFull: ev.strHomeTeam, awayFull: ev.strAwayTeam, hs, as, hs90: status === 'FT' && !aet ? hs : null, as90: status === 'FT' && !aet ? as : null, status, minute: '', utc, aet });
  }
  return out;
}
async function fdFeed() {
  const from = localDate(new Date(Date.now() - 864e5)), to = localDate(new Date(Date.now() + 864e5));
  const data = await fdGet(`/matches?dateFrom=${from}&dateTo=${to}`);
  return (data.matches || []).map((m) => {
    const sc = (m.score && m.score.fullTime) || {};
    const status = ['IN_PLAY', 'LIVE'].includes(m.status) ? 'LIVE' : m.status === 'PAUSED' ? 'HT' : m.status === 'FINISHED' ? 'FT' : 'NS';
    const reg = (m.score && m.score.regularTime) || sc;
    return { src: 'fd', slug: null, league: m.competition.name, home: m.homeTeam.shortName || m.homeTeam.name, away: m.awayTeam.shortName || m.awayTeam.name, homeFull: m.homeTeam.name, awayFull: m.awayTeam.name, hs: sc.home == null ? null : sc.home, as: sc.away == null ? null : sc.away, hs90: status === 'FT' && reg.home != null ? reg.home : null, as90: status === 'FT' && reg.away != null ? reg.away : null, status, minute: '', utc: new Date(m.utcDate).getTime(), aet: false };
  });
}
const gameSame = (a, b) => Math.abs(a.utc - b.utc) < 3 * 3600e3 && nameScore(a.homeFull, b.homeFull) >= 0.99 && nameScore(a.awayFull, b.awayFull) >= 0.99;
function mergeGames(lists) {
  const RANK = { NS: 0, LIVE: 1, HT: 1, FT: 2 }; const out = [];
  for (const list of lists) for (const g of list) {
    const ex = out.find((x) => gameSame(x, g));
    if (!ex) { out.push({ ...g }); continue; }
    if (RANK[g.status] > RANK[ex.status]) Object.assign(ex, { hs: g.hs, as: g.as, hs90: g.hs90, as90: g.as90, status: g.status, minute: g.minute, aet: g.aet });
    else if (RANK[g.status] === RANK[ex.status] && ex.status !== 'NS' && (ex.hs == null || ex.as == null) && g.hs != null) Object.assign(ex, { hs: g.hs, as: g.as });
  }
  return out;
}
const feedDiag = { at: 0, espn: '-', sdb: '-', fd: '-' };
function getGames() {
  return cached('feed:games', LIVE_CACHE_MS, async () => {
    const hr = new Date().getUTCHours();
    const dates = [{ s: ymd(Date.now()), onlyAm: false }, { s: ymd(Date.now() - 864e5), onlyAm: hr >= 5 }];
    const sdbDays = [0, -1].map((d) => new Date(Date.now() + d * 864e5).toISOString().slice(0, 10));
    const [e, s] = await Promise.allSettled([espnFeed(dates), Promise.all(sdbDays.map(sdbFeed)).then((a) => a.flat())]);
    const lists = [], ok = {};
    if (e.status === 'fulfilled') { lists.push(e.value.games); ok.espn = e.value.ok > 0; feedDiag.espn = `${e.value.games.length} games, ${e.value.ok}/${e.value.jobs} requests ok${e.value.firstErr ? ', first error ' + e.value.firstErr : ''}`; }
    else { ok.espn = false; feedDiag.espn = 'failed: ' + e.reason.message; }
    if (s.status === 'fulfilled') { lists.push(s.value); ok.sdb = true; feedDiag.sdb = `${s.value.length} games`; }
    else { ok.sdb = false; feedDiag.sdb = 'failed: ' + s.reason.message; }
    const espnN = e.status === 'fulfilled' ? e.value.games.length : 0;
    if (LIVE_USE_FD || !espnN) { try { const f = await raceTimeout(fdFeed(), 9000); lists.push(f); ok.fd = true; feedDiag.fd = `${f.length} games`; } catch (err) { ok.fd = false; feedDiag.fd = 'failed: ' + err.message; } }
    else { ok.fd = null; feedDiag.fd = 'not needed (ESPN answered)'; }
    feedDiag.at = Date.now();
    if (!lists.length) throw new Error('no score source reachable');
    return { at: Date.now(), games: mergeGames(lists), ok };
  });
}
async function resolveFromFeed(open) {
  const now = Date.now();
  const dayOf = (ms) => new Date(ms).toISOString().slice(0, 10);
  const espnNeeds = new Map(), sdbDays = new Set();
  for (const r of open) {
    const slug = String(r.comp).startsWith('X:') ? (ESPN_LEAGUES[String(r.comp).slice(2)] ? String(r.comp).slice(2) : null) : FD_TO_ESPN[r.comp] || null;
    const days = [...new Set([dayOf(r.utc), dayOf(r.utc + 6 * 3600e3)])];
    for (const d of days) { if (slug) espnNeeds.set(slug + '|' + d, [slug, d]); if (!slug || now - r.utc > 8 * 3600e3) sdbDays.add(d); }
  }
  const games = [];
  await pool([...espnNeeds.values()], 6, async ([slug, d]) => { try { const list = await cached(`feedres:espn:${slug}:${d}`, 15 * 60e3, async () => (((await espnJson(slug, d.replace(/-/g, ''))).events || []).map((ev) => espnGame(ev, slug)).filter(Boolean))); games.push(...list); } catch (e) { if (!e.missing) console.log('Result feed (ESPN) failed', slug, d, e.message); } });
  await pool([...sdbDays], 3, async (d) => { try { games.push(...(await cached(`feedres:sdb:${d}`, 15 * 60e3, () => sdbFeed(d)))); } catch (e) { console.log('Result feed (TheSportsDB) failed', d, e.message); } });
  const sameTeams = (r, g) => (nameScore(r.home, g.home) >= 0.99 || nameScore(r.home, g.homeFull) >= 0.99) && (nameScore(r.away, g.away) >= 0.99 || nameScore(r.away, g.awayFull) >= 0.99);
  const changed = [];
  for (const r of open) {
    const hits = games.filter((g) => g.status === 'FT' && g.hs90 != null && g.as90 != null && Math.abs(g.utc - r.utc) < 8 * 3600e3 && sameTeams(r, g));
    if (!hits.length) continue;
    const g = hits.find((x) => x.src === 'espn') || hits[0];
    r.res = g.hs90 > g.as90 ? 'H' : g.hs90 < g.as90 ? 'A' : 'D';
    r.score = `${g.hs90}-${g.as90}`;
    predDirty.add(r.id); changed.push(r);
  }
  return changed;
}

// ---------- Today's matches ----------
let nextInfo = null;
function getMatchesToday() {
  const key = 'today:' + localDate(new Date());
  return getMatchesTodayCached(key).then((list) => { if (!list.length) cache.delete(key); return list; });
}
function getMatchesTodayCached(key) {
  return cached(key, CACHE_MS, async () => {
    const day = 864e5;
    const from = localDate(new Date(Date.now() - day));
    const to = localDate(new Date(Date.now() + 2 * day));
    const data = await fdGet(`/matches?dateFrom=${from}&dateTo=${to}`);
    const today = localDate(new Date());
    const fixtures = (data.matches || []).filter((m) => ['SCHEDULED', 'TIMED'].includes(m.status) && localDate(new Date(m.utcDate)) === today).map((m) => ({
      id: m.id, comp: m.competition.code, compName: m.competition.name,
      home: m.homeTeam.shortName || m.homeTeam.name, away: m.awayTeam.shortName || m.awayTeam.name,
      homeFull: m.homeTeam.name, awayFull: m.awayTeam.name, homeId: m.homeTeam.id, awayId: m.awayTeam.id,
      utc: new Date(m.utcDate).getTime(), odds: null,
    }));
    const upcoming = (data.matches || []).filter((m) => ['SCHEDULED', 'TIMED'].includes(m.status) && localDate(new Date(m.utcDate)) > today).sort((a, b) => new Date(a.utcDate) - new Date(b.utcDate));
    if (upcoming.length) { const d0 = localDate(new Date(upcoming[0].utcDate)); nextInfo = { date: fmtDate(upcoming[0].utcDate), n: upcoming.filter((m) => localDate(new Date(m.utcDate)) === d0).length }; } else nextInfo = null;
    const comps = [...new Set(fixtures.map((f) => f.comp))].filter((c) => COMP_TO_ODDS[c]);
    for (const c of comps) { try { const events = await cached('odds:' + c, CACHE_MS, () => fetchOdds(COMP_TO_ODDS[c])); for (const f of fixtures.filter((x) => x.comp === c)) f.odds = findOdds({ home: f.homeFull, away: f.awayFull, utc: f.utc }, events); } catch (e) { console.log('Odds fetch failed for', c, e.message); } }
    try { fixtures.push(...(await getExtraFixtures(today, fixtures))); } catch (e) { console.log('Extra fixtures failed', e.message); }
    fixtures.sort((a, b) => a.compName.localeCompare(b.compName) || a.utc - b.utc);
    return fixtures;
  });
}

// ---------- Form / history model ----------
function leagueModel(matches) {
  let hg = 0, ag = 0, n = 0;
  for (const m of matches) { const s = m.score && m.score.fullTime; if (!s || s.home == null) continue; hg += s.home; ag += s.away; n++; }
  return { n, avgH: n ? hg / n : 1.45, avgA: n ? ag / n : 1.15 };
}
function teamGames(matches, id) {
  const games = [];
  for (const m of matches) {
    const s = m.score && m.score.fullTime; if (!s || s.home == null) continue;
    if (m.homeTeam.id === id) games.push({ date: m.utcDate, home: true, gf: s.home, ga: s.away, opp: m.awayTeam.shortName || m.awayTeam.name });
    else if (m.awayTeam.id === id) games.push({ date: m.utcDate, home: false, gf: s.away, ga: s.home, opp: m.homeTeam.shortName || m.homeTeam.name });
  }
  return games.sort((a, b) => new Date(b.date) - new Date(a.date));
}
function summarise(games) {
  const last = games.slice(0, 5); let pts = 0;
  const form = last.map((g) => { if (g.gf > g.ga) { pts += 3; return 'W'; } if (g.gf === g.ga) { pts += 1; return 'D'; } return 'L'; });
  const gf = last.reduce((s, g) => s + g.gf, 0), ga = last.reduce((s, g) => s + g.ga, 0);
  return { games: games.length, form: form.join(' ') || 'n/a', ppg: last.length ? pts / last.length : null, gf, ga, recent: last.slice(0, 3).map((g) => `${g.home ? 'H' : 'A'} ${g.opp} ${g.gf}-${g.ga}`) };
}
function fitRatings(season, prev = []) {
  const now = Date.now(); const games = []; let sw = 0, shg = 0, sag = 0;
  const addGame = (m, scale, halfLife) => {
    const sc = m.score && m.score.fullTime; if (!sc || sc.home == null) return;
    const hg = Math.min(sc.home, GOAL_CAP), ag = Math.min(sc.away, GOAL_CAP);
    const w = scale * Math.pow(0.5, Math.max(0, now - new Date(m.utcDate).getTime()) / 864e5 / halfLife);
    games.push({ h: m.homeTeam.id, a: m.awayTeam.id, hg, ag, w }); sw += w; shg += w * hg; sag += w * ag;
  };
  for (const m of season) addGame(m, 1, FORM_HALF_LIFE_DAYS);
  const curN = games.length;
  const prevScale = PREV_WEIGHT * Math.max(0.15, 1 - curN / 250);
  for (const m of prev) addGame(m, prevScale, FORM_HALF_LIFE_DAYS * 4);
  if (games.length < 10) return null;
  const avgH = shg / sw, avgA = sag / sw;
  const ids = new Set(); games.forEach((g) => { ids.add(g.h); ids.add(g.a); });
  const atk = new Map([...ids].map((i) => [i, 1])); const def = new Map([...ids].map((i) => [i, 1]));
  const K = 4;
  for (let it = 0; it < 30; it++) {
    const nA = new Map(), dA = new Map(), nD = new Map(), dD = new Map();
    const add = (m, k, v) => m.set(k, (m.get(k) || 0) + v);
    for (const g of games) {
      add(nA, g.h, g.w * g.hg); add(dA, g.h, g.w * avgH * def.get(g.a));
      add(nA, g.a, g.w * g.ag); add(dA, g.a, g.w * avgA * def.get(g.h));
      add(nD, g.h, g.w * g.ag); add(dD, g.h, g.w * avgA * atk.get(g.a));
      add(nD, g.a, g.w * g.hg); add(dD, g.a, g.w * avgH * atk.get(g.h));
    }
    let ma = 0, md = 0;
    for (const i of ids) { atk.set(i, ((nA.get(i) || 0) + K) / ((dA.get(i) || 0) + K)); def.set(i, ((nD.get(i) || 0) + K) / ((dD.get(i) || 0) + K)); ma += atk.get(i); md += def.get(i); }
    ma /= ids.size; md /= ids.size;
    for (const i of ids) { atk.set(i, atk.get(i) / ma); def.set(i, def.get(i) / md); }
  }
  return { avgH, avgA, atk, def };
}
function expectedGoals(rt, homeId, awayId) {
  const g = (mp, id) => (mp.has(id) ? mp.get(id) : 1);
  return { lh: rt.avgH * g(rt.atk, homeId) * g(rt.def, awayId), la: rt.avgA * g(rt.atk, awayId) * g(rt.def, homeId) };
}
function scoreGrid(lh, la, rho = DC_RHO) {
  const N = 10; const fact = [1]; for (let i = 1; i <= N; i++) fact[i] = fact[i - 1] * i;
  const pm = (l, k) => (Math.exp(-l) * Math.pow(l, k)) / fact[k];
  const grid = []; let tot = 0;
  for (let i = 0; i <= N; i++) {
    grid[i] = [];
    for (let j = 0; j <= N; j++) {
      let p = pm(lh, i) * pm(la, j);
      if (i === 0 && j === 0) p *= 1 - lh * la * rho;
      else if (i === 0 && j === 1) p *= 1 + lh * rho;
      else if (i === 1 && j === 0) p *= 1 + la * rho;
      else if (i === 1 && j === 1) p *= 1 - rho;
      p = Math.max(p, 0); grid[i][j] = p; tot += p;
    }
  }
  for (const row of grid) for (let j = 0; j < row.length; j++) row[j] /= tot;
  return grid;
}
function poisson1x2(lh, la) {
  const grid = scoreGrid(lh, la); let H = 0, D = 0, A = 0;
  grid.forEach((row, i) => row.forEach((p, j) => { if (i > j) H += p; else if (i === j) D += p; else A += p; }));
  return { H, D, A };
}
function clampToMarket(ai, mkt) {
  const out = {}; let s = 0;
  for (const k of ['H', 'D', 'A']) { out[k] = Math.max(mkt[k] - AI_MAX_DEV, Math.min(mkt[k] + AI_MAX_DEV, ai[k])); s += out[k]; }
  for (const k of ['H', 'D', 'A']) out[k] /= s;
  return out;
}
function blendRaw(mkt, form, ai) {
  const parts = [];
  if (mkt) parts.push([mkt, W_MKT]);
  if (form) parts.push([form, W_FORM * (form.rel == null ? 1 : form.rel)]);
  if (ai) parts.push([mkt ? clampToMarket(ai, mkt) : ai, W_AI]);
  if (!parts.length) return null;
  const w = parts.reduce((s, p) => s + p[1], 0);
  const out = { H: 0, D: 0, A: 0 };
  for (const [p, wt] of parts) for (const k of ['H', 'D', 'A']) out[k] += (wt / w) * Math.log(Math.max(p[k], 1e-6));
  let t = 0; for (const k of ['H', 'D', 'A']) { out[k] = Math.exp(out[k]); t += out[k]; }
  for (const k of ['H', 'D', 'A']) out[k] /= t;
  return out;
}

// === OPTIMIZED: calibrateProbs with always-on flattening ===
let CAL = { T: 1, n: 0 };
function calibrateProbs(p) {
  if (!p) return p;
  const T = (CAL && CAL.T) || 1;
  const eff = Math.max(1.08, T); // never sharpen beyond 1.08 before calibration has real data
  const out = {}; let t = 0;
  for (const k of ['H', 'D', 'A']) {
    let v = Math.pow(Math.max(p[k], 1e-6), 1 / eff);
    if (v > 0.70) v = 0.70 + (v - 0.70) * 0.85; // extra shrink on over-confident favourites
    out[k] = v; t += v;
  }
  for (const k of ['H', 'D', 'A']) out[k] /= t;
  return out;
}
const blend = (mkt, form, ai) => calibrateProbs(blendRaw(mkt, form, ai));
function fitCalibration() {
  const rows = predLog.filter((r) => r.res && (r.raw || r.final));
  if (rows.length < CAL_MIN) { CAL = { T: 1, n: rows.length }; return CAL; }
  const ll = (T) => rows.reduce((sum, r) => {
    const pr = r.raw || r.final; let t = 0; const q2 = {};
    for (const k of ['H', 'D', 'A']) { q2[k] = Math.pow(Math.max(pr[k], 1e-6), 1 / T); t += q2[k]; }
    return sum - Math.log(Math.max(q2[r.res] / t, 1e-6));
  }, 0) / rows.length;
  const base = ll(1); let best = { T: 1, v: base };
  for (let T = 0.6; T <= 1.5001; T += 0.02) { const v = ll(T); if (v < best.v) best = { T, v }; }
  const shrink = rows.length / (rows.length + 100);
  CAL = { T: 1 + (best.T - 1) * shrink, n: rows.length, fitted: best.T, gain: base - best.v };
  return CAL;
}

// ---------- AI / jury ----------
const deadModels = new Map();
let aiPausedUntil = 0;
const NOT_CHAT = /whisper|guard|tts|embed|moderat|image|imagen|veo|audio|speech|transcri|orpheus|playai|safeguard|allam|aqa|rerank|dall|vision-preview|live|robotics|qwen3|deepseek-r1|-r1|reason|think/i;
function modelScore(id) {
  const x = id.toLowerCase(); const size = x.match(/(\d+(?:\.\d+)?)b\b/);
  let sc = size ? Math.min(Number(size[1]), 120) : 30;
  if (/gemini/.test(x)) sc = /flash/.test(x) ? 60 : 20;
  if (/lite|mini|nano|tiny/.test(x)) sc -= 10;
  if (/instruct|versatile|chat|flash|turbo/.test(x)) sc += 5;
  if (/preview|exp|beta|deprecated/.test(x)) sc -= 15;
  return sc;
}
let lastDiscover = 0;
async function discoverModels() {
  if (!AI_ON || Date.now() - lastDiscover < 10 * 60e3) return false;
  lastDiscover = Date.now();
  try {
    const res = await fetch(`${AI_BASE_URL}/models`, { headers: AI_USE_KEY ? { Authorization: `Bearer ${AI_USE_KEY}` } : {}, signal: AbortSignal.timeout(20000) });
    if (!res.ok) { console.log(`Model discovery failed: HTTP ${res.status}`); return false; }
    const j = await res.json();
    let ids = (Array.isArray(j) ? j : j.data || j.models || []).map((x) => String(x.id || x.name || '').replace(/^models\//, '')).filter((id) => id && !NOT_CHAT.test(id));
    if (PROVIDER === 'openrouter') ids = ids.filter((id) => id.endsWith(':free'));
    ids.sort((a, b) => modelScore(b) - modelScore(a));
    const pref = PRESET.models.split(',').map((x) => x.trim()).filter((x) => ids.includes(x));
    const picked = [...new Set([...pref, ...ids])].slice(0, Math.max(3, JURY_SIZE));
    if (!picked.length) { console.log('Model discovery: provider returned no usable chat models.'); return false; }
    HF_MODELS.splice(0, HF_MODELS.length, ...picked);
    console.log(`AI models auto-selected from ${AI_BASE_URL}: ${picked.join(', ')}`);
    return true;
  } catch (e) { console.log('Model discovery failed:', (e.cause && e.cause.code) || e.message); return false; }
}
let discoveryDone = Promise.resolve();
const juryStance = (st, k) => {
  const a = st && st.ai;
  if (!a || a.votes < JURY_MIN) return null;
  if (k === 'H' || k === 'D' || k === 'A') return argmax(a.probs) === k ? 'for' : 'against';
  if (k === '1X' || k === 'X2' || k === '12') return mktP(k, a.probs) >= 0.5 ? 'for' : 'against';
  if (k === 'GG' || k === 'NG') return a.btts == null ? null : (k === 'GG' ? a.btts >= 0.5 : a.btts < 0.5) ? 'for' : 'against';
  return null;
};
const juryAgainst = (st, k) => juryStance(st, k) === 'against';
const juryTag = (st) => (st && st.ai && st.ai.votes >= JURY_MIN ? ` · ⚖️ Jury ${st.ai.agreeN}/${st.ai.votes}` : AI_ON ? ' · ⚖️ no jury' : '');
function juryGate(list, getSt = (x) => x.st) {
  if (!AI_ON || JURY_REQUIRE === 'off') return list;
  const ok = list.filter((x) => { const a = getSt(x) && getSt(x).ai; return a && a.votes >= JURY_MIN; });
  return ok.length ? ok : list;
}
async function juryTop(items, scoreOf, n = JURY_POOL_TOP) {
  const top = items.slice().sort((a, b) => scoreOf(b) - scoreOf(a)).slice(0, n);
  if (AI_ON) {
    const work = pool(top, AI_CONCURRENCY, async (x) => { if (!(x.st && x.st.ai)) x.st = await aiRefine(x.m, x.st).catch(() => x.st); });
    work.catch(() => {}); await Promise.race([work, sleep(JURY_WAIT_MS)]);
  }
  return top;
}
const juryUnanimous = (st, k) => !!(st && st.ai && st.ai.votes >= 3 && st.ai.agree === 1 && argmax(st.ai.probs) === k);
function juryMembers() {
  const groups = new Map();
  const add = (provider, url, key, models) => {
    for (const model of models) { const id = url.replace(/\/+$/, '') + '|' + model; if ((deadModels.get(id) || 0) > Date.now()) continue; if (!groups.has(provider)) groups.set(provider, []); const g = groups.get(provider); if (!g.some((x) => x.id === id)) g.push({ id, provider, url: url.replace(/\/+$/, ''), key, model }); }
  };
  if (AI_ON) add(PROVIDER, AI_BASE_URL, AI_USE_KEY, HF_MODELS);
  if (AI_ON) for (const p of KEYED) { if (p === PROVIDER) continue; const pr = PRESETS[p]; if (pr && pr.key) add(p, pr.url, pr.key, pr.models.split(',').map((x) => x.trim()).filter(Boolean)); }
  const out = [], lists = [...groups.values()];
  for (let i = 0; out.length < JURY_SIZE && lists.some((l) => l[i]); i++) for (const l of lists) if (l[i] && out.length < JURY_SIZE) out.push(l[i]);
  return out;
}
const tvDist = (a, b) => 0.5 * ['H', 'D', 'A'].reduce((s, k) => s + Math.abs(a[k] - b[k]), 0);
function juryVerdict(votes) {
  let v = votes.slice(); const med = {};
  for (const k of ['H', 'D', 'A']) { const x = v.map((y) => y.probs[k]).sort((a, b) => a - b); med[k] = x.length % 2 ? x[(x.length - 1) / 2] : (x[x.length / 2 - 1] + x[x.length / 2]) / 2; }
  if (v.length >= 4) { v.sort((a, b) => tvDist(b.probs, med) - tvDist(a.probs, med)); v = v.slice(1); }
  const out = { H: 0, D: 0, A: 0 }; for (const y of v) for (const k of ['H', 'D', 'A']) out[k] += Math.log(Math.max(y.probs[k], 1e-6)) / v.length;
  let t = 0; for (const k of ['H', 'D', 'A']) { out[k] = Math.exp(out[k]); t += out[k]; } for (const k of ['H', 'D', 'A']) out[k] /= t;
  const top = argmax(out); const agreeN = v.filter((y) => argmax(y.probs) === top).length;
  const spread = v.length > 1 ? v.reduce((s, y) => s + tvDist(y.probs, out), 0) / v.length : 0;
  const voice = v.find((y) => argmax(y.probs) === top && y.reason) || v[0];
  const bs = v.map((y) => y.btts).filter((x) => x != null);
  const btts = bs.length >= 2 ? bs.reduce((x, y) => x + y, 0) / bs.length : null;
  return { probs: out, btts, votes: v.length, agreeN, agree: agreeN / v.length, spread, top, reason: voice.reason || '', model: `Jury of ${v.length} (${agreeN}/${v.length} agree)` };
}
async function askJuror(mb, prompt) {
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const res = await fetch(`${mb.url}/chat/completions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...(mb.key ? { Authorization: `Bearer ${mb.key}` } : {}) },
        body: JSON.stringify({ model: mb.model, max_tokens: /gpt-oss|qwen3/i.test(mb.model) ? 1500 : 250, temperature: 0.2, ...(/gpt-oss/i.test(mb.model) ? { reasoning_effort: 'low', include_reasoning: false } : {}),
          messages: [{ role: 'system', content: 'You are a careful football analyst on a jury of analysts. Base your estimate mainly on the previous matches of both teams given below and compare with the bookmaker prices. Reply with JSON only.' }, { role: 'user', content: prompt }] }),
        signal: AbortSignal.timeout(AI_TIMEOUT_MS),
      });
      if (!res.ok) { const body = await res.text().catch(() => ''); console.log(`Juror ${mb.provider}/${mb.model} HTTP ${res.status}: ${body.slice(0, 200)}`); const err = new Error('HTTP ' + res.status); err.status = res.status; throw err; }
      const j = await res.json(); const txt = (j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content) || '';
      const o = JSON.parse((txt.match(/\{[\s\S]*\}/) || [])[0]); const h = Number(o.home), d = Number(o.draw), a = Number(o.away);
      if (![h, d, a].every((x) => Number.isFinite(x) && x >= 0) || h + d + a <= 0) throw new Error('bad numbers');
      const sum = h + d + a; const bt = o.btts == null || o.btts === '' ? NaN : Number(o.btts);
      return { probs: { H: h / sum, D: d / sum, A: a / sum }, btts: Number.isFinite(bt) && bt >= 0 && bt <= 100 ? bt / 100 : null, reason: String(o.reason || '').slice(0, 200), model: mb.model, provider: mb.provider };
    } catch (e) {
      const code = (e.cause && e.cause.code) || '';
      if (['EAI_AGAIN', 'ENOTFOUND', 'ECONNREFUSED', 'ETIMEDOUT', 'UND_ERR_CONNECT_TIMEOUT'].includes(code)) { deadModels.set(mb.id, Date.now() + 5 * 60e3); return null; }
      if (e.status === 402) { deadModels.set(mb.id, Date.now() + 6 * 3600e3); return null; }
      if (e.status === 429 && attempt === 0) { await sleep(8000); continue; }
      if (e.status === 429) { deadModels.set(mb.id, Date.now() + 10 * 60e3); return null; }
      if ([400, 401, 403, 404].includes(e.status)) { deadModels.set(mb.id, Date.now() + 24 * 3600e3); if (mb.provider === PROVIDER && [400, 404].includes(e.status)) discoverModels().catch(() => {}); return null; }
      if (attempt === 1 || e.message === 'bad numbers') { if (e.message !== 'bad numbers') console.log(`Juror ${mb.model} failed:`, code || e.message); return null; }
    }
  }
  return null;
}
const juryStats = { since: Date.now(), calls: 0, withJury: 0, noJury: 0, models: new Map(), log: new Map() };
const jStat = (mb, ok) => { const k = `${mb.provider}/${mb.model}`; const e = juryStats.models.get(k) || { ok: 0, fail: 0 }; e[ok ? 'ok' : 'fail']++; juryStats.models.set(k, e); };
function jLog(m, asked, votes, verdict, intel) {
  juryStats.calls++; if (verdict && votes.length >= JURY_MIN) juryStats.withJury++; else juryStats.noJury++;
  juryStats.log.set(m.id, { home: m.home, away: m.away, comp: m.compName, utc: m.utc, at: Date.now(), asked, votes: votes.length, agreeN: verdict ? verdict.agreeN : 0, agree: verdict ? verdict.agree : 0, spread: verdict ? verdict.spread : null, top: verdict ? verdict.top : null, models: votes.map((v) => v.model), intel: intel ? intel.items : [] });
  while (juryStats.log.size > 400) juryStats.log.delete(juryStats.log.keys().next().value);
  console.log(`Jury ${m.home} v ${m.away}: ${votes.length}/${asked} votes${verdict ? ` · ${verdict.agreeN}/${verdict.votes} agree · spread ${verdict.spread.toFixed(2)}` : ' · no verdict'}`);
}
function juryIntel(m, st) {
  return cached('jintel:' + m.id, 20 * 60e3, async () => {
    const lines = [], items = [];
    const o = m.odds;
    if (o && o.best && o.odds) { const bk = (k) => `${o.best[k].toFixed(2)}${o.bestBk && o.bestBk[k] ? ' (' + o.bestBk[k] + ')' : ''}`; const gap = Math.max(...['H', 'D', 'A'].map((k) => o.best[k] / o.odds[k] - 1)); lines.push(`Bookmaker spread: ${o.n || '?'} bookmakers; best prices home ${bk('H')}, draw ${bk('D')}, away ${bk('A')}. ${gap > 0.06 ? 'Books disagree noticeably.' : 'Books are in close agreement.'}`); items.push('bookmaker spread'); }
    if (st && st.form && st.form.elo) { const e = st.form.elo, p = st.form.poisson; lines.push(`Elo: ${m.homeFull} ${e.rH != null ? Math.round(e.rH) : '?'} vs ${m.awayFull} ${e.rA != null ? Math.round(e.rA) : '?'}. Elo model: home ${pct(e.H)}%, draw ${pct(e.D)}%, away ${pct(e.A)}%.` + (p ? ` Goal model: home ${pct(p.H)}%, draw ${pct(p.D)}%, away ${pct(p.A)}%.` : '')); items.push('Elo'); }
    if (st && st.inj) items.push('injuries');
    const d = await deepFetch(m).catch(() => null);
    if (d && d.ok) {
      if (d.venue) { lines.push(`Venue: ${d.venue}${d.city ? ', ' + d.city : ''}${d.grass === false ? ' (artificial turf)' : d.grass === true ? ' (natural grass)' : ''}.`); items.push('venue'); }
      if (d.referee) { lines.push(`Referee: ${d.referee}.`); items.push('referee'); }
      if (d.wx) { lines.push(`Weather: ${Math.round(d.wx.temp)}°C, rain ${d.wx.rain.toFixed(1)} mm/h, wind ${Math.round(d.wx.wind)} km/h.`); items.push('weather'); }
      else if (d.espnWx) { lines.push(`Weather: ${d.espnWx}.`); items.push('weather'); }
      const side = (name, x) => { if (!x) return; if (!x.announced) { lines.push(`${name}: lineup NOT announced yet.`); return; } const xi = x.xi.map((p) => p.name).join(', '); const miss = (x.missing || []).slice(0, 5).map((p) => `${p.name} (${p.pos || '?'}, ${p.status})`).join('; '); lines.push(`${name} XI${x.formation ? ' (' + x.formation + ')' : ''}: ${xi}.` + (miss ? ` Missing regulars: ${miss}.` : x.core && x.core.length ? ' All regulars in XI.' : '')); items.push('lineup ' + name); };
      side(m.homeFull, d.H); side(m.awayFull, d.A);
    }
    return { text: lines.join('\n'), items };
  });
}
async function hfPredict(m, st) {
  if (!AI_ON || Date.now() < aiPausedUntil) return null;
  await discoveryDone;
  const intel = JURY_DEEP ? await Promise.race([juryIntel(m, st), sleep(JURY_INTEL_MS).then(() => null)]).catch(() => null) : null;
  const line = (name, s) => `${name}: last5 ${s.form} (${s.ppg == null ? 'n/a' : s.ppg.toFixed(1)} pts/game, ${s.gf} scored, ${s.ga} conceded); recent: ${s.recent.join(', ') || 'n/a'}`;
  const gTxt = (g) => `${g.home ? 'home' : 'away'} vs ${g.opp} ${g.gf}-${g.ga} (${fmtDate(g.date)})`;
  const hist = (name, arr, s, isHome) => { if (!arr || !arr.length) return line(name, s); const w = arr.filter((g) => g.gf > g.ga).length, d = arr.filter((g) => g.gf === g.ga).length, l = arr.length - w - d; const gf = arr.reduce((x, g) => x + g.gf, 0) / arr.length, ga = arr.reduce((x, g) => x + g.ga, 0) / arr.length; const v = arr.filter((g) => g.home === isHome); const vt = v.length ? ` ${isHome ? 'At home' : 'Away'}: ${v.filter((g) => g.gf > g.ga).length}W ${v.filter((g) => g.gf === g.ga).length}D ${v.filter((g) => g.gf < g.ga).length}L in ${v.length}.` : ''; return `${name} previous ${arr.length} matches: ${arr.map(gTxt).join('; ')}. Record ${w}W ${d}D ${l}L, average ${gf.toFixed(1)} scored / ${ga.toFixed(1)} conceded.${vt}`; };
  const prompt = [`Match: ${m.homeFull} (home) vs ${m.awayFull} (away) — ${m.compName}`, m.odds ? `Bookmaker average odds: home ${m.odds.odds.H.toFixed(2)}, draw ${m.odds.odds.D.toFixed(2)}, away ${m.odds.odds.A.toFixed(2)}. Margin-free market chances: home ${pct(m.odds.probs.H)}%, draw ${pct(m.odds.probs.D)}%, away ${pct(m.odds.probs.A)}%.` : 'No odds available.', hist(m.homeFull, st.histH, st.hs, true), hist(m.awayFull, st.histA, st.as, false), st.form ? `Goal model expects ${st.form.lh.toFixed(2)}-${st.form.la.toFixed(2)} goals.` : '', st.h2h.length ? `Head-to-head this season: ${st.h2h.join('; ')}` : '', st.extra || '', intel && intel.text ? intel.text : '', 'Estimate home win, draw, away win, and separately both teams to score. Respond with ONLY JSON like {"home":45,"draw":28,"away":27,"btts":52,"reason":"max 25 words"}.'].filter(Boolean).join('\n');
  const members = juryMembers();
  if (!members.length) { jLog(m, 0, [], null, intel); return null; }
  const votes = [];
  for (let i = 0; i < members.length; i += Math.max(1, JURY_PAR)) { const got = await Promise.all(members.slice(i, i + Math.max(1, JURY_PAR)).map(async (mb) => { const r = await askJuror(mb, prompt); jStat(mb, !!r); return r; })); votes.push(...got.filter(Boolean)); }
  const verdict = votes.length >= Math.min(JURY_MIN, members.length) && votes.length ? juryVerdict(votes) : null;
  jLog(m, members.length, votes, verdict, intel);
  return verdict;
}

// ---------- Analysis pipeline ----------
const clampN2 = (x, a, b) => Math.max(a, Math.min(b, x));
function eloTable(season, prev) {
  const ok = (x) => x.score && x.score.fullTime && x.score.fullTime.home != null && x.score.fullTime.away != null;
  const R = new Map(); const get = (id) => (R.has(id) ? R.get(id) : 1500); let draws = 0, total = 0;
  const run = (games) => { for (const g of [...games].filter(ok).sort((a, b) => new Date(a.utcDate) - new Date(b.utcDate))) { const hs = g.score.fullTime.home, as = g.score.fullTime.away; const hId = g.homeTeam.id, aId = g.awayTeam.id; const rh = get(hId), ra = get(aId); const E = 1 / (1 + Math.pow(10, -(rh + ELO_HA - ra) / 400)); const S = hs > as ? 1 : hs === as ? 0.5 : 0; const gd = Math.abs(hs - as); const G = gd <= 1 ? 1 : gd === 2 ? 1.5 : (11 + gd) / 8; const delta = ELO_K * G * (S - E); R.set(hId, rh + delta); R.set(aId, ra - delta); total++; if (hs === as) draws++; } };
  run(prev); for (const [id, r] of R) R.set(id, 1500 + 0.7 * (r - 1500)); run(season);
  return { R, n: total, drawRate: total >= 30 ? draws / total : 0.26 };
}
function eloProbs(tbl, homeId, awayId) {
  if (!tbl.R.has(homeId) || !tbl.R.has(awayId)) return null;
  const dr = tbl.R.get(homeId) + ELO_HA - tbl.R.get(awayId);
  const E = 1 / (1 + Math.pow(10, -dr / 400));
  const pD = clampN2(tbl.drawRate * Math.exp(-Math.pow(dr / 450, 2)), 0.12, 0.36);
  let H = Math.max(0.02, E - pD / 2), A = Math.max(0.02, 1 - E - pD / 2);
  const t = H + pD + A;
  return { H: H / t, D: pD / t, A: A / t, rH: tbl.R.get(homeId), rA: tbl.R.get(awayId) };
}
async function enhanceForm(form, m, season, prev, hg, ag) {
  const tech = ['goal model']; let lh = form.lh, la = form.la;
  const avg = (a, f) => (a.length ? a.reduce((x, g) => x + f(g), 0) / a.length : null);
  const lg = leagueModel(season); const lgMean = (lg.avgH + lg.avgA) / 2;
  if (VENUE_ADJ_ON) {
    const hh = hg.filter((g) => g.home), aa = ag.filter((g) => !g.home); let used = false;
    if (hh.length >= 3 && hg.length >= 6) { const ratio = (avg(hh, (g) => g.gf) / Math.max(0.3, avg(hg, (g) => g.gf))) / (lg.avgH / lgMean); lh *= clampN2(1 + (hh.length / (hh.length + 10)) * (ratio - 1), 0.92, 1.08); used = true; }
    if (aa.length >= 3 && ag.length >= 6) { const ratio = (avg(aa, (g) => g.gf) / Math.max(0.3, avg(ag, (g) => g.gf))) / (lg.avgA / lgMean); la *= clampN2(1 + (aa.length / (aa.length + 10)) * (ratio - 1), 0.92, 1.08); used = true; }
    if (used) tech.push('home/away split');
  }
  const pts = (g) => (g.gf > g.ga ? 3 : g.gf === g.ga ? 1 : 0);
  const wppg = (g) => { let w = 0, ws = 0; g.slice(0, 5).forEach((x, i) => { w += (5 - i) * pts(x); ws += 5 - i; }); return ws ? w / ws : null; };
  const sppg = (g) => (g.length ? g.reduce((x, y) => x + pts(y), 0) / g.length : null);
  if (MOMENTUM > 0) { let used = false; if (hg.length >= 7) { lh *= clampN2(1 + MOMENTUM * (wppg(hg) - sppg(hg)), 0.95, 1.05); used = true; } if (ag.length >= 7) { la *= clampN2(1 + MOMENTUM * (wppg(ag) - sppg(ag)), 0.95, 1.05); used = true; } if (used) tech.push('momentum'); }
  if (REST_ADJ_ON) { let used = false; if (hg.length && (m.utc - new Date(hg[0].date).getTime()) / 864e5 < 3.5) { lh *= 0.96; used = true; } if (ag.length && (m.utc - new Date(ag[0].date).getTime()) / 864e5 < 3.5) { la *= 0.96; used = true; } if (used) tech.push('rest days'); }
  let probs = poisson1x2(lh, la); const pois = probs; let elo = null;
  try { const tbl = await cached('elo:' + m.comp + ':' + season.length + ':' + prev.length, CACHE_MS, async () => eloTable(season, prev)); elo = eloProbs(tbl, m.homeId, m.awayId); } catch (e) { console.log('Elo failed', m.comp, e.message); }
  if (elo) { const we = W_ELO * (form.rel == null ? 1 : form.rel); probs = pool2(pois, elo, 1 - we, we); tech.push('Elo'); }
  if (H2H_ADJ_ON) { const meet = [...prev, ...season].filter((x) => x.score && x.score.fullTime && x.score.fullTime.home != null && ((x.homeTeam.id === m.homeId && x.awayTeam.id === m.awayId) || (x.homeTeam.id === m.awayId && x.awayTeam.id === m.homeId))); if (meet.length >= 2) { const gds = meet.map((x) => (x.homeTeam.id === m.homeId ? x.score.fullTime.home - x.score.fullTime.away : x.score.fullTime.away - x.score.fullTime.home)); const shift = clampN2(0.012 * (gds.reduce((a, b) => a + b, 0) / gds.length) * (meet.length / (meet.length + 3)), -0.03, 0.03); const H = Math.max(0.02, probs.H + shift), A = Math.max(0.02, probs.A - shift), t = H + probs.D + A; probs = { H: H / t, D: probs.D / t, A: A / t }; tech.push('head-to-head'); } }
  return { H: probs.H, D: probs.D, A: probs.A, lh, la, rel: form.rel, poisson: { H: pois.H, D: pois.D, A: pois.A }, elo, tech };
}
function statAnalysis(m) {
  return cached('stat:' + m.id, CACHE_MS, async () => {
    if (m.extra) return extraAnalysis(m);
    let season = []; try { season = await getSeason(m.comp); } catch (e) { console.log('Season fetch failed', m.comp, e.message); }
    const hg = teamGames(season, m.homeId), ag = teamGames(season, m.awayId); let form = null;
    const prev = await getPrevSeason(m.comp); const rt = fitRatings(season, prev);
    if (rt && rt.atk.has(m.homeId) && rt.atk.has(m.awayId) && (prev.length || (hg.length >= 3 && ag.length >= 3))) {
      const { lh, la } = expectedGoals(rt, m.homeId, m.awayId);
      const rel = Math.min(1, (Math.min(hg.length, ag.length) + (prev.length ? 6 : 0)) / 8);
      form = await enhanceForm({ ...poisson1x2(lh, la), lh, la, rel }, m, season, prev, hg, ag);
    }
    const h2h = season.filter((x) => (x.homeTeam.id === m.homeId && x.awayTeam.id === m.awayId) || (x.homeTeam.id === m.awayId && x.awayTeam.id === m.homeId)).map((x) => `${x.homeTeam.shortName || x.homeTeam.name} ${x.score.fullTime.home}-${x.score.fullTime.away} ${x.awayTeam.shortName || x.awayTeam.name} (${fmtDate(x.utcDate)})`).slice(0, 3);
    const mkt = m.odds ? m.odds.probs : null;
    const disagree = mkt && form ? 0.5 * ['H', 'D', 'A'].reduce((s, k) => s + Math.abs(mkt[k] - form[k]), 0) : null;
    return { hs: summarise(hg), as: summarise(ag), histH: hg.slice(0, 8), histA: ag.slice(0, 8), form, h2h, mkt, disagree, finalRaw: blendRaw(mkt, form, null), final: blend(mkt, form, null), ai: null };
  });
}
const aiInflight = new Map();
function aiRefine(m, st) {
  if (m.extra && !m.odds && !(st.hs && st.hs.games >= 3)) return Promise.resolve(st);
  const key = 'ai:' + m.id; const c = cache.get(key);
  if (c && c.exp > Date.now()) return Promise.resolve(c.val);
  if (aiInflight.has(key)) return aiInflight.get(key);
  const p = hfPredict(m, st).then((ai) => { const fr = blendRaw(st.mkt, st.form, ai && ai.probs); const val = { ...st, ai, finalRaw: fr, final: calibrateProbs(fr) }; if (ai) cache.set(key, { val, exp: Date.now() + CACHE_MS }); return val; }).finally(() => aiInflight.delete(key));
  aiInflight.set(key, p);
  return p;
}
function topPick(m, final) {
  if (!final) return null;
  const [k, v] = Object.entries(final).sort((a, b) => b[1] - a[1])[0];
  const label = { H: `${m.home} win`, D: 'Draw', A: `${m.away} win` }[k];
  const sign = { H: '1', D: 'X', A: '2' }[k];
  const odds = m.odds ? m.odds.odds[k] : null;
  return { k, p: v, label, sign, odds };
}
function reasonOf(m, st) {
  if (st.ai && st.ai.reason) return st.ai.reason;
  if (st.form) return `Goal model expects ${st.form.lh.toFixed(1)}–${st.form.la.toFixed(1)}; blended with market odds.`;
  if (st.mkt) return 'Based on bookmaker market consensus.';
  return '';
}

// ---------- Ranked lists ----------
async function computeRanked() {
  const key = 'top5:' + localDate(new Date()); const c = cache.get(key);
  if (c && c.exp > Date.now()) return c.val;
  if (c && c.pending) return c.pending;
  const pending = computeTop5Raw(); cache.set(key, { pending, exp: 0 });
  try { const val = await pending; const aiOk = !AI_ON || val.all.some((x) => x.st.ai); cache.set(key, { val, exp: Date.now() + (aiOk ? CACHE_MS : 10 * 60e3) }); return val; }
  catch (e) { cache.delete(key); throw e; }
}
async function computeTop5Raw() {
  const now = Date.now();
  const matches = (await getMatchesToday()).filter((m) => m.odds && m.utc > now);
  const withStats = [];
  for (const m of matches) withStats.push({ m, st: await deepAnalysis(m) });
  const rank = (arr) => arr.map((x) => ({ ...x, sc: pickScore(x.m, x.st) })).filter((x) => x.sc).sort((a, b) => b.sc.score - a.sc.score);
  const ranked0 = rank(withStats);
  const cands = [...ranked0.filter((x) => !isPopularMatch(x.m)).slice(0, MAX_AI_MATCHES), ...ranked0.filter((x) => isPopularMatch(x.m)).slice(0, 10)];
  const refined = await pool(cands, AI_CONCURRENCY, async (x) => ({ m: x.m, st: await aiRefine(x.m, x.st).catch(() => x.st) }));
  withStats.forEach((x) => logPrediction(x.m, x.st));
  refined.forEach((x) => logPrediction(x.m, x.st));
  const all = juryGate(rank(refined)).slice(0, 40);
  const clean = all.filter((x) => !isPopularMatch(x.m));
  const top5 = clean.slice(0, 5);
  const used = new Set(top5.map((x) => x.m.id));
  const best10 = (BEST10_INCLUDES_TOP5 ? all : all.filter((x) => !used.has(x.m.id))).slice(0, 10);
  const pro10 = clean.slice(0, 10);
  if (!tagFrozen('top5')) { top5.forEach((x) => logPrediction(x.m, x.st, 'top5')); best10.forEach((x) => logPrediction(x.m, x.st, 'best10')); pro10.forEach((x) => logPrediction(x.m, x.st, 'pro10')); }
  return { all, clean, top5, best10, pro10 };
}
const computeTop5 = async () => (await computeRanked()).top5;
const computeBest10 = async () => (await computeRanked()).best10;

// ---------- Best 3 ----------
const DOMESTIC = new Set(['PL', 'ELC', 'BL1', 'SA', 'PD', 'FL1', 'DED', 'PPL', 'BSA']);
const f1 = (x, d = 1) => (x == null ? 'n/a' : x.toFixed(d));
const pctOrNA = (x) => (x == null ? 'n/a' : pct(x) + '%');
const argmax = (o) => ['H', 'D', 'A'].reduce((a, b) => (o[b] > o[a] ? b : a));
function isBigClub(...names) { return names.filter(Boolean).some((n) => BIG_CLUBS.some((b) => nameScore(n, b) >= 1 && (toks(b).length === 1 || toks(n).length >= toks(b).length))); }
const COUNTRIES = ['England', 'Scotland', 'Wales', 'Northern Ireland', 'Ireland', 'Republic of Ireland', 'France', 'Germany', 'Spain', 'Italy', 'Portugal', 'Netherlands', 'Holland', 'Belgium', 'Croatia', 'Serbia', 'Switzerland', 'Austria', 'Denmark', 'Sweden', 'Norway', 'Finland', 'Iceland', 'Poland', 'Czech Republic', 'Czechia', 'Slovakia', 'Slovenia', 'Hungary', 'Romania', 'Bulgaria', 'Greece', 'Turkey', 'Turkiye', 'Ukraine', 'Russia', 'Albania', 'Bosnia and Herzegovina', 'Bosnia', 'North Macedonia', 'Montenegro', 'Kosovo', 'Georgia', 'Armenia', 'Azerbaijan', 'Kazakhstan', 'Israel', 'Cyprus', 'Luxembourg', 'Malta', 'Estonia', 'Latvia', 'Lithuania', 'Belarus', 'Moldova', 'Faroe Islands', 'Brazil', 'Argentina', 'Uruguay', 'Colombia', 'Chile', 'Peru', 'Ecuador', 'Paraguay', 'Bolivia', 'Venezuela', 'USA', 'United States', 'Mexico', 'Canada', 'Costa Rica', 'Panama', 'Jamaica', 'Honduras', 'El Salvador', 'Haiti', 'Trinidad and Tobago', 'Nigeria', 'Ghana', 'Senegal', 'Morocco', 'Algeria', 'Tunisia', 'Egypt', 'Cameroon', 'Ivory Coast', 'Cote dIvoire', 'Cote d Ivoire', 'Mali', 'Burkina Faso', 'South Africa', 'DR Congo', 'Congo', 'Cape Verde', 'Guinea', 'Gabon', 'Zambia', 'Zimbabwe', 'Angola', 'Benin', 'Uganda', 'Kenya', 'Tanzania', 'Japan', 'South Korea', 'Korea Republic', 'North Korea', 'China', 'China PR', 'Australia', 'New Zealand', 'Iran', 'IR Iran', 'Iraq', 'Saudi Arabia', 'Qatar', 'United Arab Emirates', 'UAE', 'Jordan', 'Uzbekistan', 'Oman', 'Bahrain', 'Syria', 'Lebanon', 'India', 'Thailand', 'Vietnam'].concat((process.env.EXTRA_COUNTRIES || '').split(',').map((x) => x.trim()).filter(Boolean));
const COUNTRY_KEYS = new Set(COUNTRIES.map((c) => toks(c).join(' ')));
const NATIONAL_COMPS = new Set(['WC', 'EC']);
function isCountryName(...names) { return names.filter(Boolean).some((n) => { const t = toks(n).filter((x) => !/^u\d{2}$/.test(x) && !['women', 'w', 'national', 'team'].includes(x)); return t.length > 0 && COUNTRY_KEYS.has(t.join(' ')); }); }
const isPopularName = (...names) => isBigClub(...names) || isCountryName(...names);
const isPopularMatch = (m) => NATIONAL_COMPS.has(m.comp) || isPopularName(m.home, m.homeFull) || isPopularName(m.away, m.awayFull);
function buildTable(season) {
  const t = new Map(); const row = (id) => { if (!t.has(id)) t.set(id, { id, p: 0, pts: 0, gf: 0, ga: 0 }); return t.get(id); };
  for (const m of season) { const s = m.score && m.score.fullTime; if (!s || s.home == null) continue; const h = row(m.homeTeam.id), a = row(m.awayTeam.id); h.p++; a.p++; h.gf += s.home; h.ga += s.away; a.gf += s.away; a.ga += s.home; if (s.home > s.away) h.pts += 3; else if (s.home < s.away) a.pts += 3; else { h.pts++; a.pts++; } }
  const rows = [...t.values()].sort((x, y) => y.pts - x.pts || (y.gf - y.ga) - (x.gf - x.ga) || y.gf - x.gf);
  rows.forEach((r, i) => { r.rank = i + 1; r.gd = r.gf - r.ga; });
  return { rows, byId: new Map(rows.map((r) => [r.id, r])) };
}
function venueProfile(games, home) { const own = games.filter((g) => g.home === home); const n = own.length; const avg = (f) => (n ? own.reduce((s, g) => s + f(g), 0) / n : null); return { n, ppg: avg((g) => (g.gf > g.ga ? 3 : g.gf === g.ga ? 1 : 0)), gf: avg((g) => g.gf), ga: avg((g) => g.ga) }; }
function teamProfile(games, tbl, id, kickoff, home) {
  const n = games.length; const rate = (f) => (n ? games.filter(f).length / n : null);
  let w = 0, ws = 0; games.slice(0, 6).forEach((g, i) => { const wt = 6 - i; w += wt * (g.gf > g.ga ? 3 : g.gf === g.ga ? 1 : 0); ws += wt; });
  const row = tbl.byId.get(id);
  return { n, rank: row ? row.rank : null, pts: row ? row.pts : null, gd: row ? row.gd : null, teams: tbl.rows.length, venue: venueProfile(games, home), cleanSheets: rate((g) => g.ga === 0), failedToScore: rate((g) => g.gf === 0), btts: rate((g) => g.gf > 0 && g.ga > 0), over25: rate((g) => g.gf + g.ga > 2), wForm: ws ? w / ws : null, restDays: games.length ? (kickoff - new Date(games[0].date).getTime()) / 864e5 : null };
}
function profileLine(name, p, where) {
  const v = p.venue;
  return `${name}: ${p.rank ? `${p.rank}/${p.teams} in table (${p.pts} pts, GD ${p.gd >= 0 ? '+' : ''}${p.gd})` : 'table n/a'}; ${where} only: ${f1(v.ppg)} pts/game, ${f1(v.gf)} scored, ${f1(v.ga)} conceded (${v.n} games); recency-weighted form ${f1(p.wForm)} pts/game; clean sheets ${pctOrNA(p.cleanSheets)}, failed to score ${pctOrNA(p.failedToScore)}, both-teams-scored ${pctOrNA(p.btts)}, over 2.5 goals ${pctOrNA(p.over25)}; rest ${f1(p.restDays, 0)} days.`;
}
function poissonMarkets(lh, la) { const grid = scoreGrid(lh, la); let over25 = 0, btts = 0, best = { p: 0, i: 0, j: 0 }; grid.forEach((row, i) => row.forEach((p, j) => { if (i + j > 2) over25 += p; if (i > 0 && j > 0) btts += p; if (p > best.p) best = { p, i, j }; })); return { over25, btts, score: `${best.i}-${best.j}` }; }
function deepAnalysis(m) {
  return cached('deep:' + m.id, CACHE_MS, async () => {
    const base = await statAnalysis(m); let season = []; try { season = await getSeason(m.comp); } catch (e) {}
    const tbl = buildTable(season);
    const hp = teamProfile(teamGames(season, m.homeId), tbl, m.homeId, m.utc, true);
    const ap = teamProfile(teamGames(season, m.awayId), tbl, m.awayId, m.utc, false);
    const mk = base.form ? poissonMarkets(base.form.lh, base.form.la) : null;
    const inj = await getInjuries(m).catch(() => null);
    const extra = [injLine(inj), profileLine(m.homeFull, hp, 'at home'), profileLine(m.awayFull, ap, 'away'), mk ? `Goal model: over 2.5 goals ${pct(mk.over25)}%, both teams score ${pct(mk.btts)}%, likeliest score ${mk.score}.` : ''].filter(Boolean).join('\n');
    return { ...base, hp, ap, mk, extra, inj, table: DOMESTIC.has(m.comp) && tbl.rows.length >= 8 };
  });
}
function whyPopular(short, full, prof, tableOk) { if (isBigClub(short, full)) return 'big club'; if (isCountryName(short, full)) return 'national team'; if (tableOk && prof.rank && prof.rank <= TOP_RANK_EXCLUDE) return `top ${TOP_RANK_EXCLUDE} (#${prof.rank})`; return null; }

// === OPTIMIZED: pickScore with value gate for Best 3 ===
function pickScore(m, st, minConf = 0) {
  const pick = topPick(m, st.final);
  if (!pick || !m.odds || !pick.odds || pick.odds < MIN_PICK_ODDS || pick.p < minConf) return null;
  if (LEAGUE_GATE_MODE === 'exclude' && leagueGated(m.comp)) return null;
  // === NEW: value gate for Best 3 (when minConf >= BEST3_MIN_CONF) ===
  if (minConf >= BEST3_MIN_CONF) {
    const bestPrice = m.odds.best && m.odds.best[pick.k];
    if (bestPrice) {
      if (bestPrice < 1.50 || bestPrice > 4.00) return null;                  // price band
      if (pick.p - 1 / bestPrice < 0.05) return null;                          // 5% edge
    }
  }
  const srcs = [m.odds.probs, st.form, st.ai && st.ai.probs, st.form && st.form.elo].filter(Boolean);
  const agreeN = srcs.filter((x) => argmax(x) === pick.k).length;
  const agree = agreeN / srcs.length;
  const edge = Math.max(-0.04, Math.min(0.04, pick.p - m.odds.probs[pick.k]));
  const side = pick.k === 'H' ? st.hp : pick.k === 'A' ? st.ap : null;
  const tired = side && side.restDays != null && side.restDays < 3 ? 0.02 : 0;
  if (JURY_STRICT && juryAgainst(st, pick.k)) return null;
  const split = (st.form && argmax(st.form) !== pick.k ? 0.05 : 0) + (st.ai && argmax(st.ai.probs) !== pick.k ? (juryAgainst(st, pick.k) ? JURY_VETO : 0.02) : 0);
  const dis = st.disagree != null ? DISAGREE_PENALTY * Math.max(0, st.disagree - 0.05) : 0;
  const jb = juryUnanimous(st, pick.k) ? 0.02 : 0;
  return { pick, agreeN, total: srcs.length, score: pick.p + 0.06 * agree + edge + jb - tired - split - dis - injPenalty(st, pick.k) - leaguePen(m) };
}
const best3Score = (m, st) => pickScore(m, st, BEST3_MIN_CONF);
async function computeBest3Raw() {
  const now = Date.now();
  const matches = (await getMatchesToday()).filter((m) => m.odds && m.utc > now);
  const pool0 = []; let skipped = 0;
  for (const m of matches) {
    const d = await deepAnalysis(m);
    const big = whyPopular(m.home, m.homeFull, d.hp, d.table) || whyPopular(m.away, m.awayFull, d.ap, d.table);
    if (big) { skipped++; continue; }
    pool0.push({ m, st: d, thin: Math.max(d.hp.n, d.hs.games || 0) < MIN_BEST3_GAMES || Math.max(d.ap.n, d.as.games || 0) < MIN_BEST3_GAMES });
  }
  const rank = (arr) => arr.map((x) => { const sc = pickScore(x.m, x.st, 0); if (!sc) return null; return { ...x, sc, tier: sc.pick.p < BEST3_MIN_CONF ? 2 : x.thin ? 1 : 0 }; }).filter(Boolean).sort((a, b) => a.tier - b.tier || b.sc.score - a.sc.score);
  const cands = rank(pool0).slice(0, MAX_AI_MATCHES);
  const refined = await pool(cands, AI_CONCURRENCY, async (x) => ({ m: x.m, thin: x.thin, st: await aiRefine(x.m, x.st).catch(() => x.st) }));
  pool0.forEach((x) => logPrediction(x.m, x.st));
  refined.forEach((x) => logPrediction(x.m, x.st));
  const list = juryGate(rank(refined)).slice(0, 3);
  if (!tagFrozen('best3')) list.forEach((x, i) => { logPrediction(x.m, x.st, 'best3'); if (i === 0) logPrediction(x.m, x.st, 'best1'); });
  return { list, skipped, considered: matches.length };
}
async function computeBest3() {
  const key = 'best3:' + localDate(new Date()); const c = cache.get(key);
  if (c && c.exp > Date.now()) return c.val;
  if (c && c.pending) return c.pending;
  const pending = computeBest3Raw(); cache.set(key, { pending, exp: 0 });
  try { const val = await pending; const aiOk = !AI_ON || val.list.some((x) => x.st.ai); cache.set(key, { val, exp: Date.now() + (aiOk ? CACHE_MS : 10 * 60e3) }); return val; }
  catch (e) { cache.delete(key); throw e; }
}

// ---------- Smart picks ----------
const mktP = (k, o) => (k === 'H' ? o.H : k === 'A' ? o.A : k === 'D' ? o.D : k === '1X' ? o.H + o.D : k === 'X2' ? o.D + o.A : k === '12' ? o.H + o.A : null);
function marketPick(m, st, allow) {
  const f = st.final; if (!f || !m.odds) return null;
  const mp = m.odds.probs; const c = [];
  const add = (k, sign, label, p, odds, fair) => { if (allow && !allow.has(k)) return; if (p > 0 && odds && Number.isFinite(odds) && odds >= (fair ? COMBO_MIN_ODDS : MIN_PICK_ODDS)) c.push({ k, sign, label, p, odds, fair }); };
  add('H', '1', `${m.home} win`, f.H, m.odds.odds.H, false);
  add('A', '2', `${m.away} win`, f.A, m.odds.odds.A, false);
  if (COMBO_DC) {
    add('1X', '1X', `${m.home} or Draw`, f.H + f.D, 1 / (mp.H + mp.D), true);
    add('X2', 'X2', `${m.away} or Draw`, f.D + f.A, 1 / (mp.D + mp.A), true);
    add('12', '12', `${m.home} or ${m.away} (no draw)`, f.H + f.A, 1 / (mp.H + mp.A), true);
  }
  if (COMBO_GOALS && st.mk && st.form) {
    add('GG', 'GG', 'Both teams to score', st.mk.btts, 1 / st.mk.btts, true);
    add('NG', 'NG', 'Both teams NOT to score', 1 - st.mk.btts, 1 / (1 - st.mk.btts), true);
  }
  return c.length ? c.sort((a, b) => b.p - a.p)[0] : null;
}
function pickWon(k, r) {
  if (k === 'H' || k === 'D' || k === 'A') return k === r.res;
  if (k === '1X') return r.res === 'H' || r.res === 'D';
  if (k === 'X2') return r.res === 'A' || r.res === 'D';
  if (k === '12') return r.res === 'H' || r.res === 'A';
  if (k === 'GG' || k === 'NG') { const mt = /^(\d+)-(\d+)$/.exec(r.score || ''); if (!mt) return null; const both = Number(mt[1]) > 0 && Number(mt[2]) > 0; return k === 'GG' ? both : !both; }
  const hc = /^HC(\d+)([HA])$/.exec(k);
  if (hc) { const mt = /^(\d+)-(\d+)$/.exec(r.score || ''); if (!mt) return null; const d = hc[2] === 'H' ? Number(mt[1]) + Number(hc[1]) - Number(mt[2]) : Number(mt[2]) + Number(hc[1]) - Number(mt[1]); return d > 0 || (HCP_TIE_WINS && d === 0); }
  return null;
}
const oddsTxt = (p) => (p.fair ? `fair ${p.odds.toFixed(2)}` : `@ ${p.odds.toFixed(2)}`);
const bestPx = (m, p) => (m.odds && m.odds.best && m.odds.best[p.k]) || p.odds;
function srcLine(m, st, p) {
  if (p.k === 'GG' || p.k === 'NG') return `   📊 Goal-model chance ${pct(p.p)}% · no bookmaker price for this market, so the odds shown are fair odds${st.ai && st.ai.btts != null ? ` · jury ${pct(st.ai.btts)}% both score` : ''}${juryTag(st)}\n`;
  const v = (src) => pct(mktP(p.k, src));
  return `   📊 Market ${v(m.odds.probs)}%` + (st.form ? ` · Form ${v(st.form)}%` : '') + (st.form && st.form.elo ? ` · Elo ${v(st.form.elo)}%` : '') + (st.ai ? ` · AI ${v(st.ai.probs)}%` : '') + juryTag(st) + '\n';
}

// === OPTIMIZED: comboScore with joint probability filter ===
function comboScore(m, st, minConf = 0, allow = null) {
  const pick = marketPick(m, st, allow);
  if (!pick || !m.odds || !pick.odds || pick.p < minConf) return null;
  if (LEAGUE_GATE_MODE === 'exclude' && leagueGated(m.comp)) return null;
  // === NEW: joint probability filter for combos ===
  if (pick.k === '1X' || pick.k === 'X2' || pick.k === '12') {
    const joint = comboJointProb(st, { dc: pick.k });
    if (joint != null && joint < COMBO_MIN_JOINT_P) return null;
  }
  if (pick.k === 'GG' || pick.k === 'NG') {
    const joint = comboJointProb(st, { gg: pick.k });
    if (joint != null && joint < COMBO_MIN_JOINT_P) return null;
  }
  const goals = pick.k === 'GG' || pick.k === 'NG';
  const single = pick.k === 'H' || pick.k === 'A';
  const supports = (src) => (goals ? (pick.k === 'GG' ? src.btts : 1 - src.btts) >= 0.5 : single ? argmax(src) === pick.k : mktP(pick.k, src) >= 0.6);
  const srcs = goals ? [st.mk] : [m.odds.probs, st.form, st.ai && st.ai.probs, st.form && st.form.elo].filter(Boolean);
  const agreeN = srcs.filter(supports).length; const agree = agreeN / srcs.length;
  const ref = goals ? pick.p : mktP(pick.k, m.odds.probs);
  const edge = Math.max(-0.04, Math.min(0.04, pick.p - ref));
  const side = pick.k === 'H' || pick.k === '1X' ? st.hp : pick.k === 'A' || pick.k === 'X2' ? st.ap : null;
  const tired = side && side.restDays != null && side.restDays < 3 ? 0.02 : 0;
  if (JURY_STRICT && juryAgainst(st, pick.k)) return null;
  const split = (goals ? 0 : (st.form && !supports(st.form) ? 0.05 : 0) + (st.ai && !supports(st.ai.probs) ? 0.02 : 0)) + (juryAgainst(st, pick.k) ? Math.max(0, JURY_VETO - (goals ? 0 : 0.02)) : 0);
  const dis = st.disagree != null ? DISAGREE_PENALTY * Math.max(0, st.disagree - 0.05) : 0;
  return { pick, agreeN, total: srcs.length, score: pick.p + 0.06 * agree + edge - tired - split - dis - injPenalty(st, pick.k) - leaguePen(m) };
}
async function dayCached(key, raw, okFn) {
  const k = key + ':' + localDate(new Date()); const c = cache.get(k);
  if (c && c.exp > Date.now()) return c.val;
  if (c && c.pending) return c.pending;
  const pending = raw(); cache.set(k, { pending, exp: 0 });
  try { const val = await pending; cache.set(k, { val, exp: Date.now() + (okFn(val) ? CACHE_MS : 10 * 60e3) }); return val; }
  catch (e) { cache.delete(k); throw e; }
}
async function computeSmartRaw() {
  const now = Date.now();
  const matches = (await getMatchesToday()).filter((m) => m.odds && m.utc > now && !isPopularMatch(m));
  const withStats = []; for (const m of matches) withStats.push({ m, st: await deepAnalysis(m) });
  const rank = (arr) => arr.map((x) => ({ ...x, sc: comboScore(x.m, x.st) })).filter((x) => x.sc).sort((a, b) => b.sc.score - a.sc.score);
  const cands = rank(withStats).slice(0, MAX_AI_MATCHES);
  const refined = await pool(cands, AI_CONCURRENCY, async (x) => ({ m: x.m, st: await aiRefine(x.m, x.st).catch(() => x.st) }));
  withStats.forEach((x) => logPrediction(x.m, x.st)); refined.forEach((x) => logPrediction(x.m, x.st));
  const top = juryGate(rank(refined)).slice(0, 10);
  if (!tagFrozen('smart5')) top.forEach((x, i) => logComboPick(x.m, x.st, i < 5 ? 'smart5' : 'smart10'));
  return top;
}
const computeSmart = () => dayCached('smart', computeSmartRaw, (v) => !AI_ON || v.some((x) => x.st.ai));
async function computeSmart3Raw() {
  const now = Date.now();
  const matches = (await getMatchesToday()).filter((m) => m.odds && m.utc > now);
  const pool0 = []; let skipped = 0;
  for (const m of matches) {
    const d = await deepAnalysis(m);
    const big = whyPopular(m.home, m.homeFull, d.hp, d.table) || whyPopular(m.away, m.awayFull, d.ap, d.table);
    if (big) { skipped++; continue; }
    pool0.push({ m, st: d, thin: Math.max(d.hp.n, d.hs.games || 0) < MIN_BEST3_GAMES || Math.max(d.ap.n, d.as.games || 0) < MIN_BEST3_GAMES });
  }
  const rank = (arr) => arr.map((x) => { const sc = comboScore(x.m, x.st, 0); if (!sc) return null; return { ...x, sc, tier: sc.pick.p < BEST3_MIN_CONF ? 2 : x.thin ? 1 : 0 }; }).filter(Boolean).sort((a, b) => a.tier - b.tier || b.sc.score - a.sc.score);
  const cands = rank(pool0).slice(0, MAX_AI_MATCHES);
  const refined = await pool(cands, AI_CONCURRENCY, async (x) => ({ m: x.m, thin: x.thin, st: await aiRefine(x.m, x.st).catch(() => x.st) }));
  pool0.forEach((x) => logPrediction(x.m, x.st)); refined.forEach((x) => logPrediction(x.m, x.st));
  const list = juryGate(rank(refined)).slice(0, 3);
  if (!tagFrozen('smart3')) list.forEach((x) => logComboPick(x.m, x.st, 'smart3'));
  return { list, skipped, considered: matches.length };
}
const computeSmart3 = () => dayCached('smart3', computeSmart3Raw, (v) => !AI_ON || v.list.some((x) => x.st.ai));

// ---------- Week picks ----------
const WEEK_MARKETS = {
  a: { label: 'All markets', name: 'all markets', allow: null },
  d: { label: '🛡 Double chance', name: 'double chance', allow: new Set(['1X', 'X2', '12']) },
  w: { label: '1️⃣ Win only (1 / 2)', name: 'win only (1 / 2)', allow: new Set(['H', 'A']) },
  g: { label: '⚽ Goals (GG / NG)', name: 'goals (GG / NG)', allow: new Set(['GG', 'NG']) },
};
async function computeWeekRaw() {
  const now = Date.now(); const days = [];
  for (let d = 0; d < WEEK_DAYS; d++) {
    const date = localDate(new Date(now + d * 864e5));
    const ms = (await listForDay(d).catch(() => [])).filter((m) => m.odds && m.utc > now);
    const withStats = (await pool(ms, 3, async (m) => { try { return { m, st: await deepAnalysis(m) }; } catch (e) { return null; } })).filter(Boolean);
    const rank = (arr, minP, allow = null) => arr.map((x) => ({ ...x, sc: comboScore(x.m, x.st, minP, allow) })).filter((x) => x.sc && x.sc.pick.p > minP).sort((a, b) => b.sc.score - a.sc.score);
    const lo = WEEK_FLOOR - AI_MAX_DEV; const preMap = new Map();
    for (const [allow, n] of [[null, WEEK_AI_PER_DAY], [WEEK_MARKETS.w.allow, 3], [WEEK_MARKETS.d.allow, 2], [WEEK_MARKETS.g.allow, 2]]) for (const x of rank(withStats, lo, allow).slice(0, n)) preMap.set(x.m.id, x);
    const refined = await pool([...preMap.values()], AI_CONCURRENCY, async (x) => ({ m: x.m, st: await aiRefine(x.m, x.st).catch(() => x.st) }));
    withStats.forEach((x) => logPrediction(x.m, x.st)); refined.forEach((x) => logPrediction(x.m, x.st));
    const cands = juryGate(rank(refined, WEEK_FLOOR));
    if (!tagFrozen('week', date)) cands.filter((x) => x.sc.pick.p > WEEK_MIN_P).slice(0, WEEK_PER_DAY).forEach((x) => logComboPick(x.m, x.st, 'week'));
    days.push({ d, date, considered: ms.length, cands });
  }
  return days;
}
const computeWeek = () => dayCached('week', computeWeekRaw, (v) => v.some((x) => x.cands.length) && (!AI_ON || v.some((x) => x.cands.some((y) => y.st.ai))));

// ---------- Prediction log ----------
let predLog = []; const predById = new Map(); const predDirty = new Set(); let dbReady = false; let saveTimer = null;
function savePredLog() { clearTimeout(saveTimer); saveTimer = setTimeout(() => flushPredLog().catch((e) => console.log('Prediction save failed:', e.message)), 1500); }
async function flushPredLog() {
  if (!dbReady || !predDirty.size) return;
  const ids = [...predDirty]; predDirty.clear();
  for (const id of ids) { const r = predById.get(id); if (!r) continue; try { await q('INSERT INTO predictions (id, data) VALUES ($1, $2) ON CONFLICT (id) DO UPDATE SET data = EXCLUDED.data', [id, JSON.stringify(r)]); } catch (e) { predDirty.add(id); console.log('Could not save prediction', id, e.message); } }
  if (predLog.length > 3000) { predLog = predLog.slice(-3000); predById.clear(); predLog.forEach((r) => predById.set(r.id, r)); }
}
async function loadPredLog() {
  const { rows } = await q('SELECT data FROM predictions ORDER BY id DESC LIMIT 3000');
  predLog = rows.map((r) => r.data).sort((a, b) => a.utc - b.utc);
  if (!predLog.length) { try { const old = JSON.parse(fs.readFileSync(PRED_LOG, 'utf8')); if (Array.isArray(old)) { predLog = old.filter((r) => r && r.id); predLog.forEach((r) => predDirty.add(r.id)); } } catch {} }
  predLog.forEach((r) => predById.set(r.id, r)); fitCalibration(); if (predDirty.size) savePredLog();
}
const hda = (o) => (o ? { H: o.H, D: o.D, A: o.A } : null);
function logPrediction(m, st, tag) {
  if (!m.odds || !st || !st.final || m.utc <= Date.now()) return;
  let r = predById.get(m.id);
  if (!r) { r = { id: m.id, comp: m.comp, home: m.home, away: m.away, utc: m.utc, tags: [] }; predLog.push(r); predById.set(m.id, r); }
  if (r.res) return;
  r.mkt = hda(m.odds.probs); r.form = hda(st.form); r.ai = st.ai ? hda(st.ai.probs) : null; r.final = hda(st.final);
  r.raw = hda(st.finalRaw || st.final); r.elo = st.form && st.form.elo ? hda(st.form.elo) : null;
  r.odds = hda(m.odds.odds); r.best = hda(m.odds.best);
  if (tag && !r.tags.includes(tag)) { r.tags.push(tag); if (!r.pubPick) { r.pubPick = argmax(st.final); r.pubOdds = hda(m.odds.odds); } }
  predDirty.add(r.id); savePredLog();
}
function logComboPick(m, st, tag) {
  logPrediction(m, st, tag);
  const r = predById.get(m.id); if (!r || r.res || r.cpick) return;
  const cp = marketPick(m, st); if (!cp) return;
  r.cpick = cp.k; r.clabel = cp.label; r.cp = cp.p; r.cfair = !!cp.fair;
  r.codds = cp.fair ? Math.max(1.01, +(cp.odds * (1 - COMBO_MARGIN)).toFixed(2)) : cp.odds;
  predDirty.add(r.id); savePredLog();
}
async function pruneLog() {
  if (!(PRED_KEEP_HOURS > 0)) return 0;
  const now = Date.now(), keep = PRED_KEEP_HOURS * 3600e3;
  const gone = predLog.filter((r) => { const age = now - r.utc; if (age < keep) return false; if (!r.res) return age > 5 * 864e5; return r.notified || !(r.tags && r.tags.length) || age > 2 * keep; });
  if (!gone.length) return 0;
  const ids = gone.map((r) => r.id), drop = new Set(ids);
  predLog = predLog.filter((r) => !drop.has(r.id));
  ids.forEach((id) => { predById.delete(id); predDirty.delete(id); });
  try { await q('DELETE FROM predictions WHERE id = ANY($1::bigint[])', [ids.map(String)]); } catch (e) { console.log('Prediction cleanup failed:', e.message); }
  console.log(`Prediction log: removed ${ids.length} settled records older than ${PRED_KEEP_HOURS}h (${predLog.length} left)`);
  return ids.length;
}
const seasonFreshAt = new Map();
async function resolveLog() {
  const now = Date.now();
  const open = predLog.filter((r) => !r.res && r.utc < now - 3 * 3600e3 && r.utc > now - 5 * 864e5);
  const changed = [];
  for (const c of [...new Set(open.map((r) => r.comp))]) {
    if (now - (seasonFreshAt.get(c) || 0) > 25 * 60e3) { cache.delete('season:' + c); seasonFreshAt.set(c, now); }
    let season = []; try { season = await getSeason(c); } catch { continue; }
    const byId = new Map(season.map((x) => [x.id, x]));
    for (const r of open.filter((x) => x.comp === c)) { const x = byId.get(r.id); const s = x && x.score && (x.score.regularTime || x.score.fullTime); if (s && s.home != null) { r.res = s.home > s.away ? 'H' : s.home < s.away ? 'A' : 'D'; r.score = `${s.home}-${s.away}`; predDirty.add(r.id); changed.push(r); } }
  }
  const still = open.filter((r) => !r.res);
  if (still.length) { try { changed.push(...(await resolveFromFeed(still))); } catch (e) { console.log('Feed settle failed:', e.message); } }
  if (changed.length) { savePredLog(); fitCalibration(); }
  return changed;
}
const brier = (p, o) => ['H', 'D', 'A'].reduce((s, k) => s + (p[k] - (k === o ? 1 : 0)) ** 2, 0);
const logloss = (p, o) => -Math.log(Math.max(p[o], 1e-6));
function pool2(a, b, wa, wb) {
  const o = {}; let t = 0;
  for (const k of ['H', 'D', 'A']) { o[k] = Math.exp(wa * Math.log(Math.max(a[k], 1e-6)) + wb * Math.log(Math.max(b[k], 1e-6))); t += o[k]; }
  for (const k of ['H', 'D', 'A']) o[k] /= t;
  return o;
}
function tuneWeights(rows) {
  const r = rows.filter((x) => x.form && x.mkt); if (r.length < 80) return null;
  const ll = (wf) => r.reduce((s, x) => s + logloss(pool2(x.mkt, x.form, 1 - wf, wf), x.res), 0) / r.length;
  let best = null; for (let wf = 0; wf <= 0.7001; wf += 0.05) { const v = ll(wf); if (!best || v < best.v) best = { wf, v }; }
  const cur = W_FORM / (W_MKT + W_FORM);
  return { ...best, cur, curV: ll(cur), n: r.length };
}
const pickOf = (r) => r.pubPick || argmax(r.final);
const pubOddsOf = (r, k) => ((r.pubOdds || r.odds || {})[k]) || null;
function ciTxt(w, n) { if (!n) return ''; const z = 1.96, p = w / n, d = 1 + z * z / n; const c = (p + z * z / (2 * n)) / d, m = (z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d; return ` [95% CI ${pct(Math.max(0, c - m))}–${pct(Math.min(1, c + m))}%]`; }
function tagFrozen(tag, date = localDate(new Date())) { return predLog.some((r) => r.tags && r.tags.includes(tag) && localDate(new Date(r.utc)) === date); }
function roiOf(rows) { let n = 0, hit = 0, profit = 0; for (const r of rows) { if (!r.final || !r.res) continue; const k = pickOf(r); const o = pubOddsOf(r, k); if (!o) continue; n++; if (k === r.res) { hit++; profit += o - 1; } else profit -= 1; } return { n, hit, profit, roi: n ? profit / n : null }; }
const signed = (x, d = 1) => (x >= 0 ? '+' : '') + x.toFixed(d);
const LEAGUE_NAMES = { PL: 'Premier League', ELC: 'Championship', BL1: 'Bundesliga', SA: 'Serie A', PD: 'La Liga', FL1: 'Ligue 1', DED: 'Eredivisie', PPL: 'Primeira Liga', CL: 'Champions League', BSA: 'Brasileirão', EC: 'Euros', WC: 'World Cup' };

// ---------- Rendering ----------
const DISCLAIMER = '⚠️ <i>Estimates only, not guaranteed. Odds shown are an average across European bookmakers and may differ from your bookie. 18+ · bet responsibly.</i>';
function oddsLine(m) { if (!m.odds) return '   <i>odds n/a</i>'; const o = m.odds.odds; return `   1 <b>${o.H.toFixed(2)}</b> · X <b>${o.D.toFixed(2)}</b> · 2 <b>${o.A.toFixed(2)}</b>`; }

// ---------- PostgreSQL ----------
const { Pool, types: pgTypes } = pg;
pgTypes.setTypeParser(20, (v) => Number(v));
pgTypes.setTypeParser(1700, (v) => parseFloat(v));
pgTypes.setTypeParser(1082, (v) => v);
const ADMIN_IDS = (process.env.ADMIN_IDS || '').split(',').map((x) => Number(x.trim())).filter((x) => Number.isFinite(x) && x > 0);
const isAdminId = (id) => ADMIN_IDS.includes(Number(id));
const PAYSTACK_KEY = process.env.PAYSTACK_SECRET_KEY || '';
const PUBLIC_URL = (process.env.PUBLIC_URL || process.env.RENDER_EXTERNAL_URL || '').replace(/\/+$/, '');
const PAYSTACK_EMAIL_DOMAIN = process.env.PAYSTACK_EMAIL_DOMAIN || 'footballprediction.com';
const STARS_ON = process.env.STARS !== 'off';
const PLANS = {
  day: { label: 'Day pass', days: 1, ngn: Number(process.env.PRICE_DAY_NGN || 500), stars: Number(process.env.STARS_DAY || 30) },
  week: { label: 'Weekly', days: 7, ngn: Number(process.env.PRICE_WEEK_NGN || 2000), stars: Number(process.env.STARS_WEEK || 100) },
  month: { label: 'Monthly', days: 30, ngn: Number(process.env.PRICE_MONTH_NGN || 6000), stars: Number(process.env.STARS_MONTH || 350) },
};
const FREE_DAILY_LIMIT = Number(process.env.FREE_DAILY_LIMIT || 3);
const FREE_PICKS = Number(process.env.FREE_PICKS || 1);
const BEST10_INCLUDES_TOP5 = process.env.BEST10_INCLUDES_TOP5 === 'on';
const REF_BONUS_DAYS = Number(process.env.REF_BONUS_DAYS || 2);
const REF_NEW_DAYS = Number(process.env.REF_NEW_DAYS || 1);
const REF_MAX = Number(process.env.REF_MAX || 10);
const REF_PAID_DAYS = Number(process.env.REF_PAID_DAYS || 3);
const REF_PAID_MAX = Number(process.env.REF_PAID_MAX || 20);
const REF_MILESTONE_N = Number(process.env.REF_MILESTONE_N || 3);
const REF_MILESTONE_DAYS = Number(process.env.REF_MILESTONE_DAYS || 7);
const TEASER_HOUR = Number(process.env.TEASER_HOUR || 9);
const STALE_DRIFT = Number(process.env.STALE_DRIFT || 0.1);
const SAFE_MIN_P = Number(process.env.SAFE_MIN_P || 0.60);
const SAFE_TARGET_ODDS = Number(process.env.SAFE_TARGET_ODDS || 1.35);
const SAFE_MIN_ODDS = Number(process.env.SAFE_MIN_ODDS || 1.25);
const SAFE_MIN_EV = Number(process.env.SAFE_MIN_EV || 0);
const SAFE_MAX_SPREAD = Number(process.env.SAFE_MAX_SPREAD || 0.15);
const MAX_FOLLOW_DAY = Number(process.env.MAX_FOLLOW_DAY || 30);
const LB_MIN_PICKS = Number(process.env.LB_MIN_PICKS || 5);
const VALUE_MIN_EDGE = Number(process.env.VALUE_MIN_EDGE || 0.03);
const VALUE_MIN_EV = Number(process.env.VALUE_MIN_EV || 0.05);
const VALUE_MAX_ODDS = Number(process.env.VALUE_MAX_ODDS || 6);
const KELLY_CAP = Number(process.env.KELLY_CAP || 0.05);
const MAX_WATCH = Number(process.env.MAX_WATCH || 20);
const ODDS_LOW_CREDITS = Number(process.env.ODDS_LOW_CREDITS || 40);
const LEAGUES = Object.keys(COMP_TO_ODDS);

const dbUrl = process.env.DATABASE_URL;
const dbSsl = !/localhost|127\.0\.0\.1/.test(dbUrl) && process.env.PGSSL !== 'off';
const db = new Pool({ connectionString: dbUrl, ssl: dbSsl ? { rejectUnauthorized: false } : false, max: 8 });
db.on('error', (e) => console.log('Postgres pool error:', e.message));
const q = (text, params) => db.query(text, params);

// ... (initDb, all other sections unchanged from your original — see note below)

// =====================================================================
//  OPTIMIZED HANDICAP SECTION (replaces the hcpPool + renderHandicap)
// =====================================================================

async function hcpH2H(m, st) {
  if (!m.extra) {
    try {
      const d = await getH2H(m.id);
      const out = (d.matches || []).filter((x) => x.score && x.score.fullTime && x.score.fullTime.home != null).map((x) => { const same = x.homeTeam.id === m.homeId; return { date: x.utcDate, h: same ? x.score.fullTime.home : x.score.fullTime.away, a: same ? x.score.fullTime.away : x.score.fullTime.home }; }).sort((p, q2) => new Date(q2.date) - new Date(p.date));
      if (out.length) return out;
    } catch (e) { /* fallback */ }
  }
  try { const hg = m.extra ? await teamHistory(m.slug, m.espnHomeId, m.homeFull) : (st.histH || []); return hg.filter((g) => nameScore(g.opp, m.awayFull) >= 0.99).map((g) => ({ date: g.date, h: g.gf, a: g.ga })); }
  catch (e) { return []; }
}
function hcpRule(games) {
  const last = games.slice(0, HCP_N);
  const lim = HCP_HIST_STRICT ? HCP_LINE - 1 : HCP_LINE;
  const wins = last.filter((g) => g.gf - g.ga > lim).length;
  const mark = (g) => { const d = g.gf - g.ga; return d > HCP_LINE ? '❌' : d === HCP_LINE ? (HCP_HIST_STRICT ? '❌' : '🟰') : '✅'; };
  return { ok: last.length >= HCP_N && wins <= HCP_MAX_WINS, n: last.length, wins, last: last.map((g) => `${g.gf}-${g.ga} ${mark(g)}`) };
}
const hxDay = { day: '', n: 0 };
async function hcpPrice(m, dog) {
  if (!HCP_ODDS_ON || !ODDS_KEY || !m.odds || !m.odds.id || !m.odds.sport) return null;
  const key = `hx:${m.odds.id}:${HCP_LINE}:${dog}`;
  const hit = peek(key);
  if (hit !== undefined && hit !== null) return hit.none ? null : hit;
  const saved = await oddsDbGet(key, 3 * 3600e3);
  if (saved) { cache.set(key, { val: saved.data, exp: Date.now() + 30 * 60e3 }); return saved.data.none ? null : saved.data; }
  const day = localDate(new Date());
  if (hxDay.day !== day) { hxDay.day = day; hxDay.n = 0; }
  if (hxDay.n >= HCP_ODDS_MAX) return null;
  if (oddsCredits.remaining != null && oddsCredits.remaining <= ODDS_LOW_CREDITS * 2) return null;
  hxDay.n++;
  try {
    const url = `https://api.the-odds-api.com/v4/sports/${m.odds.sport}/events/${m.odds.id}/odds?regions=${encodeURIComponent(ODDS_REGIONS)}&markets=spreads,alternate_spreads&oddsFormat=decimal&apiKey={KEY}`;
    const res = await oddsGet(url, 20000, 2); noteCredits(res);
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const j = await res.json();
    const name = dog === 'H' ? m.odds.home : m.odds.away; const prices = [];
    for (const bk of j.bookmakers || []) for (const mk of bk.markets || []) { if (mk.key !== 'spreads' && mk.key !== 'alternate_spreads') continue; for (const o of mk.outcomes || []) if (o.name === name && Math.abs(Number(o.point) - HCP_LINE) < 1e-9 && o.price > 1) prices.push({ price: o.price, bk: bk.title || bk.key }); }
    const out = prices.length ? { best: Math.max(...prices.map((x) => x.price)), avg: prices.reduce((a, x) => a + x.price, 0) / prices.length, n: prices.length, bk: prices.reduce((a, x) => (x.price > a.price ? x : a)).bk, at: Date.now() } : { none: true, at: Date.now() };
    cache.set(key, { val: out, exp: Date.now() + 30 * 60e3 }); oddsDbSet(key, out);
    return out.none ? null : out;
  } catch (e) { console.log('Handicap price look-up failed:', e.message); return null; }
}

// === OPTIMIZED: hcpPool with value/price/confidence filters ===
async function hcpPool() {
  return cached('hcp:' + localDate(new Date()), 20 * 60e3, async () => {
    await refineAll().catch(() => {});
    const now = Date.now();
    const base = await pool((await getMatchesToday()).filter((m) => m.utc > now), 3, async (m) => {
      try {
        const st = bestKnown(m, await statAnalysis(m));
        const f = st && st.final;
        if (!f || Math.abs(f.H - f.A) < HCP_MIN_GAP) return null;
        const fav = f.H > f.A ? 'H' : 'A';
        return { m, st, fav, gap: Math.abs(f.H - f.A) };
      } catch (e) { return null; }
    });
    const cands = base.filter(Boolean).sort((a, b) => b.gap - a.gap).slice(0, HCP_H2H_MAX);
    const out = [];
    for (const c of cands) {
      const h2h = await hcpH2H(c.m, c.st);
      const r2 = hcpRule(h2h.map((x) => (c.fav === 'H' ? { gf: x.h, ga: x.a } : { gf: x.a, ga: x.h })));
      if (!r2.ok) continue;
      const bm = buildMarkets(c.m, c.st);
      if (!bm) continue;
      const g = c.fav === 'H' ? bm.grid : transpose(bm.grid);
      const L = HCP_LINE;
      const pWin = gridSum(g, (i, j) => i - j < L), pTie = gridSum(g, (i, j) => i - j === L);
      const dog = c.fav === 'H' ? 'A' : 'H';
      const p = HCP_TIE_WINS ? pWin + pTie : pWin;
      if (p < HCP_MIN_P) continue;
      out.push({ ...c, r2, h2h: h2h.slice(0, HCP_N), pWin, pTie, p, dog, k: `HC${L}${dog}`, label: `${dog === 'H' ? c.m.home : c.m.away} (+${L})` });
    }
    out.sort((a, b) => b.p - a.p);
    for (const z of out) z.price = await hcpPrice(z.m, z.dog);
    // === OPTIMIZED: apply value/price/confidence filters and rank ===
    const filtered = [];
    for (const z of out) {
      if (z.price) {
        if (z.price.best > HCP_MAX_ODDS) continue;                             // no longshots
        if (!hasValue(z.p, z.price.best, HCP_MIN_EDGE)) continue;              // 4% edge minimum
      } else if (!HCP_UNPRICED) {
        continue;                                                              // skip unpriced when off
      }
      z.conf = hcpConfidence(z.m, z.st, z.p, z.price ? z.price.best : null);   // confidence rank
      filtered.push(z);
    }
    filtered.sort((a, b) => (b.conf || 0) - (a.conf || 0));
    return filtered;
  });
}
function logHcp(z) {
  const { m, st } = z;
  logPrediction(m, st, null);
  const r = predById.get(m.id); if (!r || r.res) return;
  const odds = z.price ? +z.price.best.toFixed(2) : null;
  if (!r.hcp) r.hcp = { k: z.k, p: z.p, odds, label: z.label };
  r.alt = r.alt || {}; r.alt[z.k] = { label: z.label, p: z.p, odds: r.hcp.odds };
  predDirty.add(r.id); savePredLog();
}

// === OPTIMIZED: renderHandicap uses confidence ranking ===
async function renderHandicap(u) {
  await resolveLog().catch(() => {});
  const L = HCP_LINE;
  const nav = Markup.inlineKeyboard([[Markup.button.callback('🛡 Double chance', 'dc'), Markup.button.callback('📐 Handicaps', 'mk:hcp')]]);
  const all = byLeague(await hcpPool(), u);
  const head = `🧱 <b>Special +${L} handicap</b> <i>(3-way, not Asian)</i>\n<i>Bet on the underdog starting +${L} goals. Listed only when, in the last ${HCP_N} head-to-heads, the favourite won at most ${HCP_MAX_WINS} of them once ${L} goals are added to the underdog's score${HCP_HIST_STRICT ? ' (an exact ' + L + '-goal win also counts as a win)' : ''}. Value filter: 4%+ edge · max ${HCP_MAX_ODDS.toFixed(2)} odds.</i>\n\n`;
  const priced = all.filter((z) => z.price).slice(0, HCP_COUNT);
  const noPrice = HCP_UNPRICED ? all.filter((z) => !z.price).slice(0, 5) : [];
  if (!priced.length && !noPrice.length) {
    return { text: head + `😴 No match today passes all rules. Check again later.\n\n` + sectionLine('handicap') + t(u, 'disc'), kb: nav };
  }
  const line = (z, i, tag) => {
    const { m } = z, favName = z.fav === 'H' ? m.home : m.away;
    let tx = `${i + 1}. ${dotOf(z.p)} <b>${esc(m.home)} vs ${esc(m.away)}</b>\n   🕒 ${fmtTime(m.utc)} · ${esc(m.compName)}\n`;
    tx += `   👉 <b>${esc(z.label)}</b> — favourite: ${esc(favName)}\n`;
    tx += tag === 'priced'
      ? `   💰 +${L} price <b>${z.price.best.toFixed(2)}</b> @ ${esc(z.price.bk)}${z.price.n > 1 ? ` (avg ${z.price.avg.toFixed(2)}, ${z.price.n} books)` : ''}\n`
      : `   💰 No +${L} price found on the odds feed — check your bookie for the +${L} line\n`;
    tx += `   📊 Model: handicap wins ${pct(z.pWin)}%` + (z.pTie >= 0.01 ? ` · exact ${L}-goal win by favourite ${pct(z.pTie)}%` : '') + `\n`;
    tx += `   🔁 Last ${HCP_N} head-to-heads vs the +${L} handicap (${esc(favName)} score first): ${z.r2.last.join(' · ')}\n`;
    tx += `   <i>✅ underdog covers +${L} · ${HCP_HIST_STRICT ? '' : '🟰 exact ' + L + '-goal win · '}❌ favourite wins with +${L} added — ${z.r2.wins} of ${HCP_N}</i>\n\n`;
    return tx;
  };
  let tx = head;
  if (priced.length) {
    priced.forEach(logHcp);
    tx += '📌 <i>Tap a number below to follow a pick — I\'ll message you the result.</i>\n\n';
    priced.forEach((z, i) => { tx += line(z, i, 'priced'); });
  } else tx += `😴 No rule-passing match has a confirmed +${L} price yet.\n\n`;
  if (noPrice.length) {
    tx += `❔ <b>Passed the rules, price unverified</b>\n<i>No bookmaker feed lists a +${L} line for these (not tracked, no follow button).</i>\n\n`;
    noPrice.forEach((z, i) => { tx += line(z, i, 'none'); });
  }
  tx += sectionLine('handicap') + t(u, 'disc');
  const btns = priced.map((z, i) => Markup.button.callback(`📌 ${i + 1}`, `fc:${z.m.id}:${z.k}`));
  const rows = []; for (let i = 0; i < btns.length; i += 5) rows.push(btns.slice(i, i + 5));
  return { text: tx, kb: Markup.inlineKeyboard([...rows, ...nav.reply_markup.inline_keyboard]) };
}
const handicapH = toolHandler((ctx) => renderHandicap(ctx.u));
bot.command(['handicap', 'handicap3', 'hcp3'], needPremium(detach(handicapH)));
bot.action('handicap', async (ctx) => {
  await ctx.answerCbQuery().catch(() => {});
  if (!ctx.premium) return paywall(ctx, `🔒 <b>+${HCP_LINE} Handicap</b> is a Premium feature.`);
  handicapH(ctx).catch(console.error);
});

// === NEW: /hcpdiag admin diagnostic ===
bot.command('hcpdiag', adminOnly(detach(async (ctx) => {
  const matches = await getMatchesToday();
  const lines = ['<b>🔍 Handicap Diagnostics</b>'];
  let pass = 0, fail = 0;
  for (const m of matches.filter((x) => x.utc > Date.now()).slice(0, 20)) {
    const st = await deepAnalysis(m).catch(() => null);
    if (!st || !st.final || !m.odds) continue;
    const fav = st.final.H > st.final.A ? 'H' : 'A';
    const gap = Math.abs(st.final.H - st.final.A);
    const reason = [];
    if (gap < HCP_MIN_GAP) reason.push(`gap ${gap.toFixed(2)} < ${HCP_MIN_GAP}`);
    const h2h = await hcpH2H(m, st).catch(() => []);
    const r2 = hcpRule(h2h.map((x) => (fav === 'H' ? { gf: x.h, ga: x.a } : { gf: x.a, ga: x.h })));
    if (!r2.ok) reason.push(`H2H: ${r2.wins} wins / ${r2.n} (max ${HCP_MAX_WINS})`);
    if (r2.ok && reason.length === 0) { pass++; lines.push(`✅ ${esc(m.home)} v ${esc(m.away)} — gap ${gap.toFixed(2)}, H2H ${r2.wins}/${r2.n}`); }
    else { fail++; lines.push(`❌ ${esc(m.home)} v ${esc(m.away)} — ${reason.join('; ')}`); }
  }
  lines.push(`\n<b>Passed: ${pass} | Failed: ${fail}</b>`);
  await reply(ctx, lines.join('\n'));
})));

// ... (all other commands and handlers from your original file remain unchanged)

// ---------- OPTIMIZED: /odds2 edge filter ----------
const ODDS2_MIN = Number(process.env.ODDS2_MIN || 2.0);
const ODDS2_MAX = Number(process.env.ODDS2_MAX || 2.4);
function buildOdds2(list) {
  const legs = list.map((x) => {
    const p = x.sc.pick;
    const o = p.fair ? Math.max(1.01, p.odds * (1 - COMBO_MARGIN)) : bestPx(x.m, p);
    return { x, p: p.p, o };
  }).filter((l) => l.o > 1.01 && l.o >= 1.50 && l.o <= 4.00)           // NEW: price band
    .filter((l) => hasValue(l.p, l.o, 0.05));                            // NEW: 5% edge
  let best = null;
  const consider = (combo) => { const odds = combo.reduce((a, l) => a * l.o, 1); if (odds < ODDS2_MIN || odds > ODDS2_MAX) return; const prob = combo.reduce((a, l) => a * l.p, 1); if (!best || prob > best.prob) best = { combo, odds, prob }; };
  for (let i = 0; i < legs.length; i++) for (let j = i + 1; j < legs.length; j++) consider([legs[i], legs[j]]);
  if (!best) for (let i = 0; i < legs.length; i++) for (let j = i + 1; j < legs.length; j++) for (let k = j + 1; k < legs.length; k++) consider([legs[i], legs[j], legs[k]]);
  return best;
}