'use strict';
// Access-control experiment. Each rejection is checked three ways: (1) static call returns the expected
// revert reason, (2) a real transaction with an explicit gas limit is rejected, (3) on-chain state is unchanged.
const ganache = require('ganache'), { ethers } = require('ethers'), fs = require('fs'), crypto = require('crypto');
const OUT = process.argv[2];
const hex = () => '0x' + crypto.randomBytes(32).toString('hex');
(async () => {
  const art = JSON.parse(fs.readFileSync(__dirname + '/build/FLAudit.json'));
  const K = 4;
  const gp = ganache.provider({ logging: { quiet: true }, wallet: { totalAccounts: K + 2, deterministic: true } });
  const provider = new ethers.BrowserProvider(gp);
  const s = []; for (let i = 0; i < K + 2; i++) s.push(await provider.getSigner(i));
  const c = await new ethers.ContractFactory(art.abi, art.bytecode, s[0]).deploy(); await c.waitForDeployment();
  for (let k = 1; k <= K; k++) await (await c.registerSite(await s[k].getAddress())).wait();
  const outsider = s[K + 1], outsiderAddr = await outsider.getAddress();
  const site = (k) => c.connect(s[1 + k]);
  const N = 100;

  async function attempt(call, text) {      // call(contract-method-namespace, {opts}) -> returns promise
    let reasonOk = false, rejected = false;
    try { await call(true); } catch (e) { reasonOk = e.reason === text; }
    try { const tx = await call(false); const rc = await tx.wait(); rejected = rc.status === 0; }
    catch (e) { rejected = true; }
    return reasonOk && rejected;
  }
  const res = { n_trials_each: N };
  const stateBefore = { last: Number(await c.lastRound()), head: await c.chainHead() };

  let n = 0;
  for (let i = 0; i < N; i++) n += await attempt((st) => st ? c.connect(outsider).logUpdate.staticCall(1, hex(), 10)
    : c.connect(outsider).logUpdate(1, hex(), 10, { gasLimit: 200000 }), 'not a registered site') ? 1 : 0;
  res.unregistered_site_rejected = n;

  const h0 = hex();
  const okRc = await (await site(0).logUpdate(1, h0, 10)).wait();            // legitimate log must succeed
  res.positive_control_site_log_status = Number(okRc.status);
  n = 0;
  for (let i = 0; i < N; i++) n += await attempt((st) => st ? site(0).logUpdate.staticCall(1, hex(), 10)
    : site(0).logUpdate(1, hex(), 10, { gasLimit: 200000 }), 'duplicate update') ? 1 : 0;
  res.duplicate_update_rejected = n;

  n = 0;
  for (let i = 0; i < N; i++) n += await attempt((st) => st ? site(1).logUpdate.staticCall(5, hex(), 10)
    : site(1).logUpdate(5, hex(), 10, { gasLimit: 200000 }), 'wrong round') ? 1 : 0;
  res.wrong_round_update_rejected = n;

  n = 0;
  for (let i = 0; i < N; i++) n += await attempt((st) => st ? site(1).logAggregate.staticCall(1, hex(), hex())
    : site(1).logAggregate(1, hex(), hex(), { gasLimit: 200000 }), 'not coordinator') ? 1 : 0;
  res.non_coordinator_aggregate_rejected = n;

  n = 0;
  for (let i = 0; i < N; i++) n += await attempt((st) => st ? c.logAggregate.staticCall(3, hex(), hex())
    : c.logAggregate(3, hex(), hex(), { gasLimit: 200000 }), 'wrong round') ? 1 : 0;
  res.wrong_round_aggregate_rejected = n;

  // state must be exactly what the single legitimate call produced
  res.state_unchanged = (Number(await c.lastRound()) === stateBefore.last) && ((await c.chainHead()) === stateBefore.head)
    && ((await c.updateCommit(1, outsiderAddr)) === ethers.ZeroHash) && ((await c.updateCommit(1, await s[1].getAddress())) === h0)
    && ((await c.updateCommit(5, await s[2].getAddress())) === ethers.ZeroHash);
  const okAgg = await (await c.logAggregate(1, hex(), hex())).wait();         // legitimate aggregate must succeed
  res.positive_control_aggregate_status = Number(okAgg.status);
  console.log(JSON.stringify(res));
  if (OUT) { const j = JSON.parse(fs.readFileSync(OUT)); j.tamper.access_control = res; j.tamper.access_control_note = 'rerun with revert reasons read via static call; first attempt matched error text that gas estimation does not return'; fs.writeFileSync(OUT, JSON.stringify(j, null, 2)); }
  await gp.disconnect(); process.exit(0);
})().catch((e) => { console.error('FAIL', e); process.exit(1); });
