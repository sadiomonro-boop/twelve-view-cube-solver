# Six-Axis Two-Phase Cube Solver

A from-scratch two-phase (Kociemba-class) Rubik's Cube solver, written for
make.fun's "Build the best Rubik's Cube solver, 6 December 2026" bounty
($150 USDC, top 50 paid).

## Method

- Phase 1 drives the cube into the G1 subgroup (corners and edges
  oriented, E-slice edges in place); phase 2 finishes inside G1 with
  quarter turns on U/D and half turns elsewhere.
- Iterative-deepening DFS with runtime-built pruning tables: combined
  twist x slice, flip x slice, corner-perm x E-slice, and UD-edge-perm.
- The search runs over 6 whole-cube rotations x {cube, inverse cube} (12
  views), first finding any solution (length limit 21), then improving
  one move at a time while the node budget lasts.
- The budget is a node count, never the wall clock, so two runs write
  byte-identical answers.

## Files

- `main.ts` — entry point: reads `/input/<id>/cube.txt`, writes
  `/output/<id>/solution.txt` per instance.
- `solver.ts` — the solver, in AssemblyScript; compiled to `solver.wasm`.
- `solver.wasm` — compiled solver
  (`asc solver.ts -o solver.wasm --optimize -O3 --noAssert --runtime stub`).
- `package.json` — `{"type":"module"}` so Node runs `main.ts` as ESM.

## Scores

See `../BUILD-REPORT.json` (grade-local on the practice set plus a fresh
30-cube validation).
