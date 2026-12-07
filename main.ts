// Six-Axis Two-Phase Cube Solver — entry point.
//
// Reads every instance under the input dir (MAKEFUN_INPUT_DIR, default
// /input), hands each cube's 54-letter facelet string to the WebAssembly
// two-phase solver in solver.wasm, and writes the move string it returns
// to <output>/<id>/solution.txt. Deterministic: the solver budgets its
// search by node count, never by the clock, so two runs write identical
// bytes. No network, no environment reads beyond the two directory vars.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Load the solver once; its tables are built lazily on the first solve.
const wasmPath = join(dirname(fileURLToPath(import.meta.url)), 'solver.wasm');
const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), {
  env: { abort() { throw new Error('solver.wasm abort'); } },
});
const exports = instance.exports;
const solve = exports.solve;
const inputPtr = exports.inputPtr;
const outputPtr = exports.outputPtr;

const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  try {
    const facelets = readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8').trim();
    // Hand the 54 ASCII facelet bytes to the solver (fresh memory view per
    // access: the first solve grows WASM memory, which detaches old views).
    let mem = new Uint8Array(exports.memory.buffer);
    mem.set(Buffer.from(facelets, 'ascii'), inputPtr());
    const len = solve();
    // Re-fetch the view after the call: table building may have grown memory.
    mem = new Uint8Array(exports.memory.buffer);
    const solution = Buffer.from(mem.slice(outputPtr(), outputPtr() + len)).toString('ascii');
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), solution + '\n');
  } catch (err) {
    // Per-instance fault isolation: one bad instance must not forfeit
    // the remaining cubes.
    console.error(`[solver] failed instance ${id}: ${err instanceof Error ? err.message : String(err)}`);
    continue;
  }
}
