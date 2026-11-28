'use strict';
// Blockchain audit experiments for federated learning (local single-node EVM via Ganache).
// usage: node bench.js <trace_dir> <out.json>
const ganache = require('ganache'), { ethers } = require('ethers');
const fs = require('fs'), path = require('path'), crypto = require('crypto');
const [, , TRACE, OUT] = process.argv;
const art = JSON.parse(fs.readFileSync(path.join(__dirname, 'build/FLAudit.json')));

// ---------------------------------------------------------------- helpers
const sha = (b) => crypto.createHash('sha256').update(b).digest();
const hex = (b) => '0x' + Buffer.from(b).toString('hex');
const unhex = (h) => Buffer.from(h.slice(2), 'hex');
const pad = (r) => String(r).padStart(3, '0');
const now = () => performance.now();
const toF64 = (buf) => new Float64Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
function stats(a) {
  const s = [...a].sort((x, y) => x - y);
  const q = (p) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))];
  return { n: s.length, median: q(0.5), q1: q(0.25), q3: q(0.75), min: s[0], max: s[s.length - 1],
           mean: s.reduce((x, y) => x + y, 0) / s.length };
}
let seed = 20261120;                       // deterministic RNG so every number is reproducible
const rnd = () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; };
const rint = (n) => Math.floor(rnd() * n);

function updatesDigest(hashes, ns) {
  const parts = [];
  hashes.forEach((h, k) => { const n = Buffer.alloc(4); n.writeUInt32BE(ns[k]); parts.push(Buffer.from(h), n); });
  return sha(Buffer.concat(parts));
}

async function newChain(nSites) {
  const total = nSites + 2;
  const gp = ganache.provider({ logging: { quiet: true }, wallet: { totalAccounts: total, deterministic: true },
                                chain: { chainId: 1337 } });
  const provider = new ethers.BrowserProvider(gp);
  const signers = [];
  for (let i = 0; i < total; i++) signers.push(await provider.getSigner(i));
  const f = new ethers.ContractFactory(art.abi, art.bytecode, signers[0]);
  const c = await f.deploy();
  const dr = await c.deploymentTransaction().wait();
  const siteAddrs = [];
  const regGas = [];
  for (let k = 0; k < nSites; k++) {
    const a = await signers[1 + k].getAddress(); siteAddrs.push(a);
    regGas.push(Number((await (await c.registerSite(a)).wait()).gasUsed));
  }
  const siteC = signers.slice(1, 1 + nSites).map((s) => c.connect(s));
  return { gp, provider, signers, c, siteC, siteAddrs, deployGas: Number(dr.gasUsed), regGas, K: nSites };
}
const closeChain = (ch) => ch.gp.disconnect();

async function logRound(ch, r, hashes, ns, globalHash, mode, rec) {
  const digest = updatesDigest(hashes, ns);
  const tR = now();
  if (mode === 'sequential') {
    for (let k = 0; k < ch.K; k++) {
      const t0 = now();
      const rc = await (await ch.siteC[k].logUpdate(r, hex(hashes[k]), ns[k])).wait();
      rec.updLat.push(now() - t0); rec.updGas.push(Number(rc.gasUsed));
    }
  } else {
    const t0 = now();
    const rcs = await Promise.all(ch.siteC.map(async (sc, k) => (await sc.logUpdate(r, hex(hashes[k]), ns[k])).wait()));
    rec.concRound.push(now() - t0); rcs.forEach((rc) => rec.updGas.push(Number(rc.gasUsed)));
  }
  const t1 = now();
  const rc = await (await ch.c.logAggregate(r, hex(globalHash), hex(digest))).wait();
  rec.aggLat.push(now() - t1); rec.aggGas.push(Number(rc.gasUsed));
  rec.roundLat.push(now() - tR);
}
const newRec = () => ({ updLat: [], updGas: [], concRound: [], aggLat: [], aggGas: [], roundLat: [] });

// ---------------------------------------------------------------- trace + audit
function loadTrace(model) {
  const dir = path.join(TRACE, model);
  const man = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json')));
  const files = new Map();
  for (const name of Object.keys(man.sha256)) files.set(name, fs.readFileSync(path.join(dir, name)));
  return { man, files };
}

async function fetchLog(c) {
  const ups = (await c.queryFilter(c.filters.UpdateLogged(), 0, 'latest'))
    .map((e) => ({ round: Number(e.args.round), site: e.args.site, hash: e.args.updateHash, n: Number(e.args.nSamples) }));
  const aggs = (await c.queryFilter(c.filters.AggregateLogged(), 0, 'latest'))
    .map((e) => ({ round: Number(e.args.round), globalHash: e.args.globalHash, digest: e.args.updatesDigest, head: e.args.chainHead }));
  return { ups, aggs, head: await c.chainHead() };
}

// Re-verifies everything from the on-chain record and the stored files. Returns a list of flags.
function audit(log, siteAddrs, loader, R, K, tol = 1e-9) {
  const flags = [];
  const idx = new Map(siteAddrs.map((a, i) => [a.toLowerCase(), i]));
  let head = ethers.ZeroHash;
  for (let r = 1; r <= R; r++) {
    const us = new Array(K);
    for (const u of log.ups) if (u.round === r) us[idx.get(u.site.toLowerCase())] = u;
    const agg = log.aggs.find((a) => a.round === r);
    const arrs = [];
    for (let k = 0; k < K; k++) {
      const buf = loader(`r${pad(r)}_site${k}.f64`);
      if (hex(sha(buf)) !== us[k].hash) flags.push({ round: r, site: k, type: 'update_hash' });
      arrs.push(toF64(buf));
    }
    const dg = updatesDigest(us.map((u) => unhex(u.hash)), us.map((u) => u.n));
    if (hex(dg) !== agg.digest) flags.push({ round: r, type: 'digest' });
    const gbuf = loader(`r${pad(r)}_global.f64`);
    if (hex(sha(gbuf)) !== agg.globalHash) flags.push({ round: r, type: 'global_hash' });
    const g = toF64(gbuf), tot = us.reduce((s, u) => s + u.n, 0);
    let md = 0;
    for (let i = 0; i < g.length; i++) {
      let s = 0; for (let k = 0; k < K; k++) s += us[k].n * arrs[k][i];
      md = Math.max(md, Math.abs(s / tot - g[i]));
    }
    if (md > tol) flags.push({ round: r, type: 'aggregate_inconsistent', maxdiff: md });
    head = ethers.solidityPackedKeccak256(['bytes32', 'uint32', 'bytes32', 'bytes32'], [head, r, agg.globalHash, agg.digest]);
    if (head !== agg.head) flags.push({ round: r, type: 'chain_event' });
  }
  if (head !== log.head) flags.push({ type: 'chain_head' });
  return flags;
}

async function logWholeTrace(tr, mode) {
  const { man, files } = tr, R = man.rounds, K = man.sites;
  const ch = await newChain(K), rec = newRec();
  const hashT = [];
  const t0 = now();
  for (let r = 1; r <= R; r++) {
    const th = now();
    const hashes = [...Array(K).keys()].map((k) => sha(files.get(`r${pad(r)}_site${k}.f64`)));
    const gh = sha(files.get(`r${pad(r)}_global.f64`));
    hashT.push((now() - th) / (K + 1));
    await logRound(ch, r, hashes, man.n_samples, gh, mode, rec);
  }
  const total = now() - t0;
  return { ch, rec, total, hashT, nTx: R * (K + 1) };
}

// ---------------------------------------------------------------- experiments
async function main() {
  const out = { meta: { node: process.version, ethers: ethers.version, contract_bytes: (art.bytecode.length - 2) / 2 } };

  // ---- hash cross-check Python vs Node + performance on real traces
  out.performance = {};
  for (const model of ['lr', 'mlp']) {
    const tr = loadTrace(model);
    let ok = 0; for (const [n, b] of tr.files) if (hex(sha(b)).slice(2) === tr.man.sha256[n]) ok++;
    const res = { n_params: tr.man.n_params, bytes_per_update: tr.man.bytes_per_update,
                  hash_crosscheck: `${ok}/${tr.files.size}`, train_ms_per_round_median: stats(tr.man.train_seconds_per_round.map((x) => x * 1000)).median };
    for (const mode of ['sequential', 'concurrent']) {
      const { ch, rec, total, hashT, nTx } = await logWholeTrace(tr, mode);
      const R = tr.man.rounds;
      const r = { total_s: total / 1000, n_tx: nTx, throughput_tx_per_s: nTx / (total / 1000),
                  round_latency_ms: stats(rec.roundLat), agg_latency_ms: stats(rec.aggLat),
                  update_gas: stats(rec.updGas), agg_gas: stats(rec.aggGas),
                  total_gas: rec.updGas.reduce((a, b) => a + b, 0) + rec.aggGas.reduce((a, b) => a + b, 0),
                  hash_ms_per_file: stats(hashT) };
      if (mode === 'sequential') r.update_latency_ms = stats(rec.updLat); else r.concurrent_updates_per_round_ms = stats(rec.concRound);
      res[mode] = r;
      if (mode === 'sequential') {              // honest audit on the real chain
        const log = await fetchLog(ch.c);
        const t0 = now();
        const flags = audit(log, ch.siteAddrs, (n) => tr.files.get(n), R, tr.man.sites);
        res.audit_honest = { flags: flags.length, audit_ms: now() - t0, events: log.ups.length + log.aggs.length,
                             last_round: Number(await ch.c.lastRound()) };
        res.deploy_gas = ch.deployGas; res.register_gas = stats(ch.regGas).median;
        out[`_chain_${model}`] = { addrs: ch.siteAddrs };
        res._log = log; res._addrs = ch.siteAddrs;
      }
      await closeChain(ch);
    }
    out.performance[model] = res;
    console.log(`[perf] ${model} done`);
  }

  // ---- tamper trials on the MLP trace (audit against the honest on-chain record)
  const tr = loadTrace('mlp'), R = tr.man.rounds, K = tr.man.sites;
  const log = out.performance.mlp._log, addrs = out.performance.mlp._addrs;
  const loaderWith = (over) => (n) => (over.has(n) ? over.get(n) : tr.files.get(n));
  const flip = (buf) => { const b = Buffer.from(buf); b[rint(b.length)] ^= 1 << rint(8); return b; };
  const nudge = (buf) => { const b = Buffer.from(buf); const i = rint(b.length / 8) * 8; b.writeDoubleLE(b.readDoubleLE(i) + 1e-9, i); return b; };
  const N = 200;
  const t = { n_trials_each: N };
  for (const [label, fn, kind] of [['update_bitflip', flip, 'update'], ['update_tiny_1e-9_nudge', nudge, 'update'], ['global_bitflip', flip, 'global']]) {
    let det = 0, loc = 0, ctrl = 0;
    for (let i = 0; i < N; i++) {
      const r = 1 + rint(R), k = rint(K);
      const name = kind === 'update' ? `r${pad(r)}_site${k}.f64` : `r${pad(r)}_global.f64`;
      const bad = fn(tr.files.get(name));
      const flags = audit(log, addrs, loaderWith(new Map([[name, bad]])), R, K);
      if (flags.length) det++;
      const hf = flags.filter((f) => f.type === (kind === 'update' ? 'update_hash' : 'global_hash'));
      if (hf.length === 1 && hf[0].round === r && (kind === 'global' || hf[0].site === k)) loc++;
      // control: no blockchain; attacker with write access also rewrites the locally stored checksum
      const man2 = { ...tr.man.sha256, [name]: hex(sha(bad)).slice(2) };
      if (hex(sha(bad)).slice(2) !== man2[name]) ctrl++;
    }
    t[label] = { detected: det, localised_exactly: loc, control_without_blockchain_detected: ctrl };
    console.log(`[tamper] ${label}: detected ${det}/${N}, localised ${loc}/${N}, control ${ctrl}/${N}`);
  }
  // honest audit sanity check
  t.honest_audit_false_alarms = audit(log, addrs, (n) => tr.files.get(n), R, K).length;

  // ---- T3: coordinator substitutes a site update when aggregating but the sites logged honest updates
  const R3 = 5; let det3 = 0; const maxd = [];
  const attacks = ['sign_flip', 'scale_x10', 'gaussian_noise'];
  const sub = { n_trials: 100, by_attack: {} };
  for (const a of attacks) sub.by_attack[a] = { trials: 0, detected: 0 };
  for (let i = 0; i < sub.n_trials; i++) {
    const ra = 1 + rint(R3), ka = rint(K), atk = attacks[i % 3];
    const ch = await newChain(K), rec = newRec(), over = new Map();
    const up = toF64(tr.files.get(`r${pad(ra)}_site${ka}.f64`));
    const bad = new Float64Array(up.length);
    for (let j = 0; j < up.length; j++) bad[j] = atk === 'sign_flip' ? -up[j] : atk === 'scale_x10' ? 10 * up[j] : up[j] + (rnd() - 0.5) * 2 * 0.5;
    const ns = tr.man.n_samples, tot = ns.reduce((a, b) => a + b, 0);
    const g = new Float64Array(up.length);
    for (let j = 0; j < up.length; j++) {
      let s = 0;
      for (let k = 0; k < K; k++) s += ns[k] * (k === ka ? bad[j] : toF64(tr.files.get(`r${pad(ra)}_site${k}.f64`))[j]);
      g[j] = s / tot;
    }
    const gbuf = Buffer.from(g.buffer);
    over.set(`r${pad(ra)}_global.f64`, gbuf);
    for (let r = 1; r <= R3; r++) {
      const hashes = [...Array(K).keys()].map((k) => sha(tr.files.get(`r${pad(r)}_site${k}.f64`)));
      const gh = sha(r === ra ? gbuf : tr.files.get(`r${pad(r)}_global.f64`));   // coordinator logs what it really used
      await logRound(ch, r, hashes, ns, gh, 'sequential', rec);
    }
    const lg = await fetchLog(ch.c);
    const flags = audit(lg, ch.siteAddrs, loaderWith(over), R3, K);
    const hit = flags.some((f) => f.type === 'aggregate_inconsistent' && f.round === ra);
    sub.by_attack[atk].trials++; if (hit) { sub.by_attack[atk].detected++; det3++; }
    await closeChain(ch);
  }
  sub.detected_total = det3;
  t.coordinator_substitution = sub;
  console.log('[tamper] coordinator substitution detected', det3, '/', sub.n_trials);

  // ---- T4-T6: on-chain access control
  const ch = await newChain(K);
  const outsider = ch.signers[K + 1];
  const expectRevert = async (fn, text) => { try { await fn(); return false; } catch (e) { return String(e.message || e).includes(text); } };
  const ac = { n_trials_each: 100 };
  let c1 = 0, c2 = 0, c3 = 0, c4 = 0;
  for (let i = 0; i < 100; i++) if (await expectRevert(() => ch.c.connect(outsider).logUpdate(1, hex(crypto.randomBytes(32)), 10), 'not a registered site')) c1++;
  await (await ch.siteC[0].logUpdate(1, hex(crypto.randomBytes(32)), 10)).wait();
  for (let i = 0; i < 100; i++) if (await expectRevert(() => ch.siteC[0].logUpdate(1, hex(crypto.randomBytes(32)), 10), 'duplicate update')) c2++;
  for (let i = 0; i < 100; i++) if (await expectRevert(() => ch.siteC[1].logUpdate(5, hex(crypto.randomBytes(32)), 10), 'wrong round')) c3++;
  for (let i = 0; i < 100; i++) if (await expectRevert(() => ch.siteC[1].logAggregate(1, hex(crypto.randomBytes(32)), hex(crypto.randomBytes(32))), 'not coordinator')) c4++;
  ac.unregistered_site_rejected = c1; ac.duplicate_update_rejected = c2; ac.wrong_round_rejected = c3; ac.non_coordinator_aggregate_rejected = c4;
  t.access_control = ac;
  console.log('[access control]', JSON.stringify(ac));
  await closeChain(ch);
  out.tamper = t;

  // ---- scalability in number of hospitals (concurrent submission, 20 rounds, synthetic 32-byte hashes)
  out.scalability = [];
  for (const Ks of [4, 8, 16, 32, 64]) {
    const ch2 = await newChain(Ks), rec = newRec(), R2 = 20;
    const t0 = now();
    for (let r = 1; r <= R2; r++) {
      const hashes = [...Array(Ks).keys()].map(() => crypto.randomBytes(32));
      await logRound(ch2, r, hashes, new Array(Ks).fill(80), crypto.randomBytes(32), 'concurrent', rec);
    }
    const total = (now() - t0) / 1000, nTx = R2 * (Ks + 1);
    out.scalability.push({ sites: Ks, rounds: R2, n_tx: nTx, total_s: total, tx_per_s: nTx / total,
                           round_ms_median: stats(rec.roundLat).median, gas_per_round_median: stats(rec.roundLat.map((_, i) => rec.updGas.slice(i * Ks, (i + 1) * Ks).reduce((a, b) => a + b, 0) + rec.aggGas[i])).median });
    console.log(`[scale] ${Ks} sites: ${(stats(rec.roundLat).median).toFixed(0)} ms/round, ${(nTx / total).toFixed(0)} tx/s`);
    await closeChain(ch2);
  }

  // ---- hashing cost vs model size
  out.hash_vs_size = [];
  for (const params of [353, 11329, 100000, 1000000, 10000000]) {
    const buf = crypto.randomBytes(params * 8), ts = [];
    for (let i = 0; i < 20; i++) { const t0 = now(); sha(buf); ts.push(now() - t0); }
    out.hash_vs_size.push({ params, megabytes: buf.length / 1e6, sha256_ms_median: stats(ts).median });
  }

  for (const m of ['lr', 'mlp']) { delete out.performance[m]._log; delete out.performance[m]._addrs; }
  for (const k of Object.keys(out)) if (k.startsWith('_chain_')) delete out[k];
  fs.writeFileSync(OUT, JSON.stringify(out, null, 2));
  console.log('written', OUT);
}
main().then(() => process.exit(0)).catch((e) => { console.error('FAIL', e); process.exit(1); });
