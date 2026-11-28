const solc = require('solc'), fs = require('fs'), path = require('path');
const src = fs.readFileSync(path.join(__dirname, 'contracts/FLAudit.sol'), 'utf8');
const input = { language: 'Solidity', sources: { 'FLAudit.sol': { content: src } },
  settings: { optimizer: { enabled: true, runs: 200 }, outputSelection: { '*': { '*': ['abi', 'evm.bytecode.object'] } } } };
const out = JSON.parse(solc.compile(JSON.stringify(input)));
const errs = (out.errors || []).filter(e => e.severity === 'error');
if (errs.length) { console.error(errs.map(e => e.formattedMessage).join('\n')); process.exit(1); }
(out.errors || []).forEach(e => console.log('warning:', e.message));
const c = out.contracts['FLAudit.sol'].FLAudit;
fs.writeFileSync(path.join(__dirname, 'build/FLAudit.json'), JSON.stringify({ abi: c.abi, bytecode: '0x' + c.evm.bytecode.object }));
console.log('compiled with solc', solc.version(), '| bytecode bytes:', c.evm.bytecode.object.length / 2);
