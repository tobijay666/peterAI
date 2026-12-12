// Bundles web/tests/*.test.ts with esbuild (already a vite dependency) and runs
// them with Node's built-in test runner. No extra test framework needed.
import { build } from 'esbuild';
import { readdirSync, mkdtempSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { spawnSync } from 'node:child_process';

const dir = 'tests';
const tests = readdirSync(dir).filter(f => f.endsWith('.test.ts')).map(f => join(dir, f));
const out = mkdtempSync(join(tmpdir(), 'peter-web-tests-'));
await build({ entryPoints: tests, bundle: true, platform: 'node', format: 'esm', outdir: out, outExtension: { '.js': '.mjs' },
  logLevel: 'warning' });
const files = readdirSync(out).map(f => join(out, f));
const r = spawnSync(process.execPath, ['--test', ...files], { stdio: 'inherit' });
rmSync(out, { recursive: true, force: true });
process.exit(r.status ?? 1);
