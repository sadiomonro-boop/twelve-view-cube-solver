// Six-Axis Two-Phase Cube Solver (WASM core).
//
// A from-scratch two-phase (Kociemba-class) solver: phase 1 drives the cube
// into the G1 subgroup (corners/edges oriented, E-slice edges in place),
// phase 2 finishes inside G1 with quarter turns on U/D and half turns
// elsewhere. Search is iterative-deepening DFS with pruning tables built
// at runtime (combined twist x slice, flip x slice, corner-perm x E-slice,
// UD-edge-perm), run over 6 whole-cube rotations x {cube, inverse cube}.
// The search budget is a node count, never the wall clock, so two runs
// are byte-identical. No I/O, no clock, no randomness in this module.
//
// Faces: U=0 R=1 F=2 D=3 L=4 B=5. A move is face*3+power, power 0 = quarter
// turn clockwise, 1 = half turn, 2 = counter-clockwise quarter turn.

// ---- The six basic face turns (cubie permutations + orientation deltas) ----
// Applying a move to a cube: newCp[to] = oldCp[cp[to]],
// newCo[to] = (oldCo[cp[to]] + co[to]) % 3 (same shape for edges, mod 2).
// These six turns are the move definitions of the task (Kociemba order).
const BASIC_CP: StaticArray<u8> = [
  3, 0, 1, 2, 4, 5, 6, 7, // U
  4, 1, 2, 0, 7, 5, 6, 3, // R
  1, 5, 2, 3, 0, 4, 6, 7, // F
  0, 1, 2, 3, 5, 6, 7, 4, // D
  0, 2, 6, 3, 4, 1, 5, 7, // L
  0, 1, 3, 7, 4, 5, 2, 6, // B
];
const BASIC_CO: StaticArray<u8> = [
  0, 0, 0, 0, 0, 0, 0, 0, // U
  2, 0, 0, 1, 1, 0, 0, 2, // R
  1, 2, 0, 0, 2, 1, 0, 0, // F
  0, 0, 0, 0, 0, 0, 0, 0, // D
  0, 1, 2, 0, 0, 2, 1, 0, // L
  0, 0, 1, 2, 0, 0, 2, 1, // B
];
const BASIC_EP: StaticArray<u8> = [
  3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, // U
  8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0, // R
  0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11, // F
  0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11, // D
  0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11, // L
  0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7, // B
];
const BASIC_EO: StaticArray<u8> = [
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // U
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // R
  0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, // F
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // D
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // L
  0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, // B
];

// Facelet indices of each corner / edge position (Kociemba order, faces
// U R F D L B, nine facelets each). Corner i's facelets are listed in the
// order its cubie's colours rotate through; edge i's are its two facelets.
const CORNER_FACELET: StaticArray<u8> = [
  8, 9, 20, 6, 18, 38, 0, 36, 47, 2, 45, 11,
  29, 26, 15, 27, 44, 24, 33, 53, 42, 35, 17, 51,
];
const EDGE_FACELET: StaticArray<u8> = [
  5, 10, 7, 19, 3, 37, 1, 46, 32, 16, 28, 25,
  30, 43, 34, 52, 23, 12, 21, 41, 50, 39, 48, 14,
];
// Corner / edge colour names as ASCII codes (used by the facelet parser).
const CORNER_COLOR: StaticArray<u8> = [
  85, 82, 70, 85, 70, 76, 85, 76, 66, 85, 66, 82,
  68, 70, 82, 68, 76, 70, 68, 66, 76, 68, 82, 66,
];
const EDGE_COLOR: StaticArray<u8> = [
  85, 82, 85, 70, 85, 76, 85, 66, 68, 82, 68, 70,
  68, 76, 68, 66, 70, 82, 70, 76, 66, 76, 66, 82,
];
const FACE_LETTER: StaticArray<u8> = [85, 82, 70, 68, 76, 66]; // URFDLB

// The ten moves allowed inside G1 (phase 2): U U2 U' D D2 D' R2 L2 F2 B2.
const G1_MOVES: StaticArray<u8> = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// Coordinate sizes and the solved slice index (combinadic rank of the
// E-slice edges in slots 8,9,10,11 is 494, not 0 — see sliceIndex).
const N_TWIST: i32 = 2187;
const N_FLIP: i32 = 2048;
const N_SLICE: i32 = 495;
const N_CP: i32 = 40320;
const N_EP: i32 = 40320;
const N_ES: i32 = 24;
const SLICE_SOLVED: i32 = 494;

// Whole-cube rotations, as 3x3 matrices acting on (x, y, z) with x right,
// y up, z toward the viewer. Views: up/front = U/F, D/F, F/D, B/U, R/F, L/F.
const ROT_MAT: StaticArray<i32> = [
  1, 0, 0, 0, 1, 0, 0, 0, 1,
  -1, 0, 0, 0, -1, 0, 0, 0, 1,
  1, 0, 0, 0, 0, 1, 0, -1, 0,
  1, 0, 0, 0, 0, -1, 0, 1, 0,
  0, -1, 0, 1, 0, 0, 0, 0, 1,
  0, 1, 0, -1, 0, 0, 0, 0, 1,
];
// Where each rotation sends each face (old face -> new face), for move
// conjugation: a turn of face g in the rotated frame is a turn of face
// phiInv[g] in the original frame.
const ROT_PHI: StaticArray<u8> = [
  0, 1, 2, 3, 4, 5,
  3, 4, 2, 0, 1, 5,
  5, 1, 0, 2, 4, 3,
  2, 1, 3, 5, 4, 0,
  4, 0, 2, 1, 3, 5,
  1, 3, 2, 4, 0, 5,
];

const FACT: StaticArray<i32> = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const POW3: StaticArray<i32> = [1, 3, 9, 27, 81, 243, 729];
const POW2: StaticArray<i32> = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];

function binom(n: i32, k: i32): i32 {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  let r: i32 = 1;
  for (let i: i32 = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}

function opposite(a: i32, b: i32): bool {
  // U<->D (0<->3), R<->L (1<->4), F<->B (2<->5).
  return (a + 3) % 6 == b || (b + 3) % 6 == a;
}

// ---- Runtime tables (built once, lazily, on the first solve) ----
let tablesReady: bool = false;

// 18-move cubie tables: applying move m to a cube.
let mcp: Uint8Array = new Uint8Array(0);
let mco: Uint8Array = new Uint8Array(0);
let mep: Uint8Array = new Uint8Array(0);
let meo: Uint8Array = new Uint8Array(0);

// Coordinate move tables.
let twistMove: Uint16Array = new Uint16Array(0);
let flipMove: Uint16Array = new Uint16Array(0);
let sliceMove: Uint16Array = new Uint16Array(0);
let cpMove: Uint16Array = new Uint16Array(0);
let epMove: Uint16Array = new Uint16Array(0); // UD edges, 10 G1 moves only
let esMove: Uint8Array = new Uint8Array(0);   // E-slice perm, 10 G1 moves

// Pruning tables (255 = unvisited during BFS; real depths are small).
let twistSlicePrun: Uint8Array = new Uint8Array(0);
let flipSlicePrun: Uint8Array = new Uint8Array(0);
let cpSlicePrun: Uint8Array = new Uint8Array(0);
let epPrun: Uint8Array = new Uint8Array(0);

// Rotation machinery (built once): facelet permutation per view, and the
// inverse face map per view for move conjugation.
let rotPerm: Uint8Array = new Uint8Array(0);
let rotPhiInv: Uint8Array = new Uint8Array(0);

// Scratch cubie state used while building tables (single cube, reused).
let tCp: Uint8Array = new Uint8Array(8);
let tCo: Uint8Array = new Uint8Array(8);
let tEp: Uint8Array = new Uint8Array(12);
let tEo: Uint8Array = new Uint8Array(12);
let tCp2: Uint8Array = new Uint8Array(8);
let tCo2: Uint8Array = new Uint8Array(8);
let tEp2: Uint8Array = new Uint8Array(12);
let tEo2: Uint8Array = new Uint8Array(12);

function setSolved(): void {
  for (let i: i32 = 0; i < 8; i++) { tCp[i] = i; tCo[i] = 0; }
  for (let i: i32 = 0; i < 12; i++) { tEp[i] = i; tEo[i] = 0; }
}

// Apply move m to the scratch cube (t* -> t*2, then copy back).
function applyScratch(m: i32): void {
  const base: i32 = m * 8;
  const ebase: i32 = m * 12;
  for (let to: i32 = 0; to < 8; to++) {
    const from: i32 = unchecked(mcp[base + to]);
    tCp2[to] = unchecked(tCp[from]);
    tCo2[to] = (unchecked(tCo[from]) + unchecked(mco[base + to])) % 3;
  }
  for (let to: i32 = 0; to < 12; to++) {
    const from: i32 = unchecked(mep[ebase + to]);
    tEp2[to] = unchecked(tEp[from]);
    tEo2[to] = (unchecked(tEo[from]) + unchecked(meo[ebase + to])) % 2;
  }
  for (let i: i32 = 0; i < 8; i++) { tCp[i] = tCp2[i]; tCo[i] = tCo2[i]; }
  for (let i: i32 = 0; i < 12; i++) { tEp[i] = tEp2[i]; tEo[i] = tEo2[i]; }
}

// Apply one basic face turn (face 0..5) to the scratch cube, in place.
function applyBasic(face: i32): void {
  const base: i32 = face * 8;
  const ebase: i32 = face * 12;
  for (let to: i32 = 0; to < 8; to++) {
    const from: i32 = unchecked(BASIC_CP[base + to]);
    tCp2[to] = unchecked(tCp[from]);
    tCo2[to] = (unchecked(tCo[from]) + unchecked(BASIC_CO[base + to])) % 3;
  }
  for (let to: i32 = 0; to < 12; to++) {
    const from: i32 = unchecked(BASIC_EP[ebase + to]);
    tEp2[to] = unchecked(tEp[from]);
    tEo2[to] = (unchecked(tEo[from]) + unchecked(BASIC_EO[ebase + to])) % 2;
  }
  for (let i: i32 = 0; i < 8; i++) { tCp[i] = tCp2[i]; tCo[i] = tCo2[i]; }
  for (let i: i32 = 0; i < 12; i++) { tEp[i] = tEp2[i]; tEo[i] = tEo2[i]; }
}

// ---- Coordinates (read off the scratch cube) ----
function twistIndex(): i32 {
  let r: i32 = 0;
  for (let i: i32 = 0; i < 7; i++) r += tCo[i] * POW3[6 - i];
  return r;
}

function flipIndex(): i32 {
  let r: i32 = 0;
  for (let i: i32 = 0; i < 11; i++) r += tEo[i] * POW2[10 - i];
  return r;
}

// Combinadic rank of the four E-slice edges (values 8..11) among the slots.
function sliceIndex(): i32 {
  let r: i32 = 0;
  let k: i32 = 1;
  for (let slot: i32 = 0; slot < 12; slot++) {
    if (tEp[slot] >= 8) { r += binom(slot, k); k++; }
  }
  return r;
}

function cpIndex(): i32 {
  let r: i32 = 0;
  for (let i: i32 = 0; i < 8; i++) {
    let smaller: i32 = 0;
    for (let j: i32 = i + 1; j < 8; j++) if (tCp[j] < tCp[i]) smaller++;
    r += smaller * FACT[7 - i];
  }
  return r;
}

function epUDIndex(): i32 {
  let r: i32 = 0;
  for (let i: i32 = 0; i < 8; i++) {
    let smaller: i32 = 0;
    for (let j: i32 = i + 1; j < 8; j++) if (tEp[j] < tEp[i]) smaller++;
    r += smaller * FACT[7 - i];
  }
  return r;
}

function epEIndex(): i32 {
  let r: i32 = 0;
  for (let i: i32 = 0; i < 4; i++) {
    let smaller: i32 = 0;
    for (let j: i32 = i + 1; j < 4; j++) if (tEp[8 + j] < tEp[8 + i]) smaller++;
    r += smaller * FACT[3 - i];
  }
  return r;
}

// ---- Cubes from coordinates (for building the move tables) ----
function cubeFromTwist(t: i32): void {
  setSolved();
  let s: i32 = 0;
  for (let i: i32 = 0; i < 7; i++) {
    const d: i32 = (t / POW3[6 - i]) % 3;
    tCo[i] = d;
    s += d;
  }
  tCo[7] = (3 - (s % 3)) % 3;
}

function cubeFromFlip(f: i32): void {
  setSolved();
  let s: i32 = 0;
  for (let i: i32 = 0; i < 11; i++) {
    const b: i32 = (f / POW2[10 - i]) % 2;
    tEo[i] = b;
    s += b;
  }
  tEo[11] = s % 2;
}

// Unrank a slice index into the four slots holding E-slice edges.
function sliceSlots(s: i32, out: Uint8Array): void {
  let r: i32 = s;
  // Largest p3 with C(p3,4) <= r, then p2, p1, p0.
  let p3: i32 = 3;
  while (binom(p3 + 1, 4) <= r) p3++;
  r -= binom(p3, 4);
  let p2: i32 = 2;
  while (binom(p2 + 1, 3) <= r) p2++;
  r -= binom(p2, 3);
  let p1: i32 = 1;
  while (binom(p1 + 1, 2) <= r) p1++;
  r -= binom(p1, 2);
  const p0: i32 = r; // C(p0,1) = p0
  out[0] = p0; out[1] = p1; out[2] = p2; out[3] = p3;
}

function cubeFromSlice(s: i32): void {
  setSolved();
  const slots: Uint8Array = new Uint8Array(4);
  sliceSlots(s, slots);
  let ud: i32 = 0;
  let e: i32 = 8;
  let si: i32 = 0;
  for (let slot: i32 = 0; slot < 12; slot++) {
    if (si < 4 && slots[si] == slot) { tEp[slot] = e; e++; si++; }
    else { tEp[slot] = ud; ud++; }
  }
}

function cubeFromCp(c: i32): void {
  setSolved();
  let r: i32 = c;
  const avail: Uint8Array = new Uint8Array(8);
  for (let i: i32 = 0; i < 8; i++) avail[i] = i;
  for (let i: i32 = 0; i < 8; i++) {
    const f: i32 = FACT[7 - i];
    const q: i32 = r / f;
    r = r % f;
    let cnt: i32 = -1;
    for (let j: i32 = 0; j < 8; j++) {
      if (avail[j] != 255) {
        cnt++;
        if (cnt == q) { tCp[i] = avail[j]; avail[j] = 255; break; }
      }
    }
  }
}

function cubeFromEpUD(e: i32): void {
  setSolved();
  let r: i32 = e;
  const avail: Uint8Array = new Uint8Array(8);
  for (let i: i32 = 0; i < 8; i++) avail[i] = i;
  for (let i: i32 = 0; i < 8; i++) {
    const f: i32 = FACT[7 - i];
    const q: i32 = r / f;
    r = r % f;
    let cnt: i32 = -1;
    for (let j: i32 = 0; j < 8; j++) {
      if (avail[j] != 255) {
        cnt++;
        if (cnt == q) { tEp[i] = avail[j]; avail[j] = 255; break; }
      }
    }
  }
}

function cubeFromEpE(e: i32): void {
  setSolved();
  let r: i32 = e;
  const avail: Uint8Array = new Uint8Array(4);
  for (let i: i32 = 0; i < 4; i++) avail[i] = 8 + i;
  for (let i: i32 = 0; i < 4; i++) {
    const f: i32 = FACT[3 - i];
    const q: i32 = r / f;
    r = r % f;
    let cnt: i32 = -1;
    for (let j: i32 = 0; j < 4; j++) {
      if (avail[j] != 255) {
        cnt++;
        if (cnt == q) { tEp[8 + i] = avail[j]; avail[j] = 255; break; }
      }
    }
  }
}

// ---- Table construction ----
function buildMoveTables(): void {
  mcp = new Uint8Array(18 * 8);
  mco = new Uint8Array(18 * 8);
  mep = new Uint8Array(18 * 12);
  meo = new Uint8Array(18 * 12);
  for (let m: i32 = 0; m < 18; m++) {
    setSolved();
    const face: i32 = m / 3;
    const pow: i32 = m % 3;
    for (let k: i32 = 0; k <= pow; k++) applyBasic(face);
    for (let i: i32 = 0; i < 8; i++) {
      mcp[m * 8 + i] = tCp[i];
      mco[m * 8 + i] = tCo[i];
    }
    for (let i: i32 = 0; i < 12; i++) {
      mep[m * 12 + i] = tEp[i];
      meo[m * 12 + i] = tEo[i];
    }
  }

  twistMove = new Uint16Array(N_TWIST * 18);
  flipMove = new Uint16Array(N_FLIP * 18);
  sliceMove = new Uint16Array(N_SLICE * 18);
  cpMove = new Uint16Array(N_CP * 18);
  epMove = new Uint16Array(N_EP * 10);
  esMove = new Uint8Array(N_ES * 10);

  for (let t: i32 = 0; t < N_TWIST; t++) {
    cubeFromTwist(t);
    for (let m: i32 = 0; m < 18; m++) {
      // Rebuild the source cube per move: applyScratch mutates it.
      cubeFromTwist(t);
      applyScratch(m);
      twistMove[t * 18 + m] = twistIndex();
    }
  }
  for (let f: i32 = 0; f < N_FLIP; f++) {
    for (let m: i32 = 0; m < 18; m++) {
      cubeFromFlip(f);
      applyScratch(m);
      flipMove[f * 18 + m] = flipIndex();
    }
  }
  for (let s: i32 = 0; s < N_SLICE; s++) {
    for (let m: i32 = 0; m < 18; m++) {
      cubeFromSlice(s);
      applyScratch(m);
      sliceMove[s * 18 + m] = sliceIndex();
    }
  }
  for (let c: i32 = 0; c < N_CP; c++) {
    for (let m: i32 = 0; m < 18; m++) {
      cubeFromCp(c);
      applyScratch(m);
      cpMove[c * 18 + m] = cpIndex();
    }
  }
  for (let e: i32 = 0; e < N_EP; e++) {
    for (let g: i32 = 0; g < 10; g++) {
      cubeFromEpUD(e);
      applyScratch(G1_MOVES[g]);
      epMove[e * 10 + g] = epUDIndex();
    }
  }
  for (let e: i32 = 0; e < N_ES; e++) {
    for (let g: i32 = 0; g < 10; g++) {
      cubeFromEpE(e);
      applyScratch(G1_MOVES[g]);
      esMove[e * 10 + g] = epEIndex();
    }
  }
}

// Breadth-first pruning table over a product coordinate. `nA`, `nB` are the
// coordinate sizes; `moveA`/`moveB` are their move tables; `moves` lists
// the allowed move numbers; `start` is the solved product index.
function bfsPrune(nA: i32, nB: i32, moveA: Uint16Array, moveB: Uint16Array,
  moves: StaticArray<u8>, nMoves: i32, start: i32): Uint8Array {
  const n: i32 = nA * nB;
  const dist: Uint8Array = new Uint8Array(n);
  dist.fill(255);
  const queue: Int32Array = new Int32Array(n);
  let head: i32 = 0;
  let tail: i32 = 0;
  dist[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const s: i32 = queue[head++];
    const a: i32 = s / nB;
    const b: i32 = s % nB;
    const d: i32 = dist[s] + 1;
    for (let k: i32 = 0; k < nMoves; k++) {
      const m: i32 = moves[k];
      const a2: i32 = moveA[a * 18 + m];
      const b2: i32 = moveB[b * 18 + m];
      const s2: i32 = a2 * nB + b2;
      if (dist[s2] == 255) {
        dist[s2] = d;
        queue[tail++] = s2;
      }
    }
  }
  return dist;
}

// Same, but the second coordinate's move table is indexed by move slot
// (0..nMoves-1) rather than by move number (phase-2 tables).
function bfsPruneSlot(nA: i32, nB: i32, moveA: Uint16Array, moveB: Uint8Array,
  moves: StaticArray<u8>, nMoves: i32, start: i32): Uint8Array {
  const n: i32 = nA * nB;
  const dist: Uint8Array = new Uint8Array(n);
  dist.fill(255);
  const queue: Int32Array = new Int32Array(n);
  let head: i32 = 0;
  let tail: i32 = 0;
  dist[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const s: i32 = queue[head++];
    const a: i32 = s / nB;
    const b: i32 = s % nB;
    const d: i32 = dist[s] + 1;
    for (let k: i32 = 0; k < nMoves; k++) {
      const m: i32 = moves[k];
      const a2: i32 = moveA[a * 18 + m];
      const b2: i32 = moveB[b * 10 + k];
      const s2: i32 = a2 * nB + b2;
      if (dist[s2] == 255) {
        dist[s2] = d;
        queue[tail++] = s2;
      }
    }
  }
  return dist;
}

function buildPruneTables(): void {
  const allMoves: StaticArray<u8> = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
  twistSlicePrun = bfsPrune(N_TWIST, N_SLICE, twistMove, sliceMove, allMoves, 18, 0 * N_SLICE + SLICE_SOLVED);
  flipSlicePrun = bfsPrune(N_FLIP, N_SLICE, flipMove, sliceMove, allMoves, 18, 0 * N_SLICE + SLICE_SOLVED);
  cpSlicePrun = bfsPruneSlot(N_CP, N_ES, cpMove, esMove, G1_MOVES, 10, 0);
  // UD-edge pruning table: single coordinate, BFS over epMove directly.
  epPrun = new Uint8Array(N_EP);
  epPrun.fill(255);
  const queue: Int32Array = new Int32Array(N_EP);
  let head: i32 = 0;
  let tail: i32 = 0;
  epPrun[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const s: i32 = queue[head++];
    const d: i32 = epPrun[s] + 1;
    for (let g: i32 = 0; g < 10; g++) {
      const s2: i32 = epMove[s * 10 + g];
      if (epPrun[s2] == 255) {
        epPrun[s2] = d;
        queue[tail++] = s2;
      }
    }
  }
}

// ---- Whole-cube rotations ----
// Facelet 3D position + outward normal, from the net: x right, y up, z front.
function faceletCoords(idx: i32, out: Int32Array): void {
  const face: i32 = idx / 9;
  const n: i32 = idx % 9;
  const r: i32 = n / 3;
  const c: i32 = n % 3;
  if (face == 0) { // U
    out[0] = c - 2; out[1] = 1; out[2] = r - 2;
    out[3] = 0; out[4] = 1; out[5] = 0;
  } else if (face == 1) { // R
    out[0] = 1; out[1] = 2 - r; out[2] = 2 - c;
    out[3] = 1; out[4] = 0; out[5] = 0;
  } else if (face == 2) { // F
    out[0] = c - 2; out[1] = 2 - r; out[2] = 1;
    out[3] = 0; out[4] = 0; out[5] = 1;
  } else if (face == 3) { // D
    out[0] = c - 2; out[1] = -1; out[2] = 2 - r;
    out[3] = 0; out[4] = -1; out[5] = 0;
  } else if (face == 4) { // L
    out[0] = -1; out[1] = 2 - r; out[2] = c - 2;
    out[3] = -1; out[4] = 0; out[5] = 0;
  } else { // B
    out[0] = 2 - c; out[1] = 2 - r; out[2] = -1;
    out[3] = 0; out[4] = 0; out[5] = -1;
  }
}

function buildRotations(): void {
  rotPerm = new Uint8Array(6 * 54);
  rotPhiInv = new Uint8Array(6 * 6);
  const a: Int32Array = new Int32Array(6);
  const b: Int32Array = new Int32Array(6);
  for (let r: i32 = 0; r < 6; r++) {
    for (let f: i32 = 0; f < 6; f++) {
      rotPhiInv[r * 6 + ROT_PHI[r * 6 + f]] = f;
    }
    const mbase: i32 = r * 9;
    for (let i: i32 = 0; i < 54; i++) {
      faceletCoords(i, a);
      const px: i32 = ROT_MAT[mbase] * a[0] + ROT_MAT[mbase + 1] * a[1] + ROT_MAT[mbase + 2] * a[2];
      const py: i32 = ROT_MAT[mbase + 3] * a[0] + ROT_MAT[mbase + 4] * a[1] + ROT_MAT[mbase + 5] * a[2];
      const pz: i32 = ROT_MAT[mbase + 6] * a[0] + ROT_MAT[mbase + 7] * a[1] + ROT_MAT[mbase + 8] * a[2];
      const nx: i32 = ROT_MAT[mbase] * a[3] + ROT_MAT[mbase + 1] * a[4] + ROT_MAT[mbase + 2] * a[5];
      const ny: i32 = ROT_MAT[mbase + 3] * a[3] + ROT_MAT[mbase + 4] * a[4] + ROT_MAT[mbase + 5] * a[5];
      const nz: i32 = ROT_MAT[mbase + 6] * a[3] + ROT_MAT[mbase + 7] * a[4] + ROT_MAT[mbase + 8] * a[5];
      for (let j: i32 = 0; j < 54; j++) {
        faceletCoords(j, b);
        if (b[0] == px && b[1] == py && b[2] == pz && b[3] == nx && b[4] == ny && b[5] == nz) {
          rotPerm[r * 54 + i] = j;
          break;
        }
      }
    }
  }
}

// ---- Facelet string <-> cubie ----
// Parse 54 facelet bytes (src) into the given cubie arrays. Returns false
// on an invalid string (never happens for competition inputs).
function parseFacelets(src: Uint8Array, cp: Uint8Array, co: Uint8Array, ep: Uint8Array, eo: Uint8Array): bool {
  for (let i: i32 = 0; i < 8; i++) {
    let ori: i32 = 0;
    const fb: i32 = i * 3;
    while (ori < 3) {
      const ch: i32 = src[CORNER_FACELET[fb + ori]];
      if (ch == 85 || ch == 68) break; // 'U' or 'D'
      ori++;
    }
    if (ori == 3) return false;
    const c0: i32 = src[CORNER_FACELET[fb + ori]];
    const c1: i32 = src[CORNER_FACELET[fb + (ori + 1) % 3]];
    const c2: i32 = src[CORNER_FACELET[fb + (ori + 2) % 3]];
    let j: i32 = -1;
    for (let k: i32 = 0; k < 8; k++) {
      if (CORNER_COLOR[k * 3] == c0 && CORNER_COLOR[k * 3 + 1] == c1 && CORNER_COLOR[k * 3 + 2] == c2) {
        j = k;
        break;
      }
    }
    if (j < 0) return false;
    cp[i] = j;
    co[i] = ori;
  }
  for (let i: i32 = 0; i < 12; i++) {
    const a: i32 = src[EDGE_FACELET[i * 2]];
    const b: i32 = src[EDGE_FACELET[i * 2 + 1]];
    let j: i32 = -1;
    let o: i32 = 0;
    for (let k: i32 = 0; k < 12; k++) {
      if (EDGE_COLOR[k * 2] == a && EDGE_COLOR[k * 2 + 1] == b) { j = k; o = 0; break; }
      if (EDGE_COLOR[k * 2] == b && EDGE_COLOR[k * 2 + 1] == a) { j = k; o = 1; break; }
    }
    if (j < 0) return false;
    ep[i] = j;
    eo[i] = o;
  }
  return true;
}

// Invert a cubie state in place: cp/co/ep/eo hold the inverse cube.
function invertCubie(cp: Uint8Array, co: Uint8Array, ep: Uint8Array, eo: Uint8Array): void {
  const icp: Uint8Array = new Uint8Array(8);
  const ico: Uint8Array = new Uint8Array(8);
  const iep: Uint8Array = new Uint8Array(12);
  const ieo: Uint8Array = new Uint8Array(12);
  for (let i: i32 = 0; i < 8; i++) {
    icp[cp[i]] = i;
    ico[cp[i]] = (3 - co[i]) % 3;
  }
  for (let i: i32 = 0; i < 12; i++) {
    iep[ep[i]] = i;
    ieo[ep[i]] = eo[i];
  }
  for (let i: i32 = 0; i < 8; i++) { cp[i] = icp[i]; co[i] = ico[i]; }
  for (let i: i32 = 0; i < 12; i++) { ep[i] = iep[i]; eo[i] = ieo[i]; }
}

function ensureInit(): void {
  if (tablesReady) return;
  buildMoveTables();
  buildPruneTables();
  buildRotations();
  tablesReady = true;
}

// ---- Search ----
// Work budget: node count per cube (both stages share it). The table build
// costs ~3-6 s once per run and the search is node-capped, so this cap is
// what keeps the 10-cube set inside the 60 s wall with room to spare on a
// slower sandbox: at ~10M nodes/s, 12M nodes is ~1.2 s per cube worst
// case, ~12 s of search plus the table build per set.
const PER_CUBE_BUDGET: i32 = 15000000;
const EMERGENCY_BUDGET: i32 = 8000000;

let inBuf: Uint8Array = new Uint8Array(64);
let outBuf: Uint8Array = new Uint8Array(256);
let rotBuf: Uint8Array = new Uint8Array(64);

// View cubie state.
let vCp: Uint8Array = new Uint8Array(8);
let vCo: Uint8Array = new Uint8Array(8);
let vEp: Uint8Array = new Uint8Array(12);
let vEo: Uint8Array = new Uint8Array(12);

// Phase-1 stacks, indexed by depth (0..31). s1Ep holds 12 edge slots/level.
let s1Twist: Int32Array = new Int32Array(32);
let s1Flip: Int32Array = new Int32Array(32);
let s1Slice: Int32Array = new Int32Array(32);
let s1Cp: Int32Array = new Int32Array(32);
let s1Ep: Uint8Array = new Uint8Array(32 * 12);
let s1Move: Uint8Array = new Uint8Array(32);

// Phase-2 stacks, indexed by depth (0..31).
let s2Cp: Int32Array = new Int32Array(32);
let s2Ep: Int32Array = new Int32Array(32);
let s2Es: Int32Array = new Int32Array(32);
let s2Move: Uint8Array = new Uint8Array(32);

let nodes: i32 = 0;
let nodeBudget: i32 = PER_CUBE_BUDGET;
let aborted: bool = false;
// Soft per-call node cap: one tryView call that cannot beat the incumbent
// within this many nodes gives up so the other views get a turn. It is a
// soft cap (it unwinds the current call only); the hard per-cube budget
// above still bounds the whole cube. Default is effectively infinite so
// direct dfs1 callers (debug scans) are unaffected until tryView sets it.
let callLimit: i32 = 2000000000;
let callAborted: bool = false;
const PER_CALL_CAP: i32 = 5000000;
// Per-attempt phase-2 node cap: a G1 node whose phase-2 search would run
// long is abandoned so the search can try the next G1 node instead of
// burning the whole budget proving one node has no short completion.
let p2Nodes: i32 = 0;
let p2Abort: bool = false;
const P2CAP: i32 = 200000;
// Debug counters (reset per dbgTryView).
let cntP1: i32 = 0;
let cntP2: i32 = 0;
let cntG1: i32 = 0;
let cntP2Abort: i32 = 0;
// G1 scan mode (collectOnly): enumerate G1 nodes without running phase 2.
let collectOnly: bool = false;
let scanMinTotal: i32 = 999;
let scanG1Count: i32 = 0;
let curD1: i32 = 0;
let foundLen: i32 = 0;
let foundMoves: Uint8Array = new Uint8Array(64);
let bestLen: i32 = 999;
let bestMoves: Uint8Array = new Uint8Array(64);

function epUDFromStack(depth: i32): i32 {
  const base: i32 = depth * 12;
  let r: i32 = 0;
  for (let i: i32 = 0; i < 8; i++) {
    let smaller: i32 = 0;
    for (let j: i32 = i + 1; j < 8; j++) {
      if (s1Ep[base + j] < s1Ep[base + i]) smaller++;
    }
    r += smaller * FACT[7 - i];
  }
  return r;
}

function epEFromStack(depth: i32): i32 {
  const base: i32 = depth * 12;
  let r: i32 = 0;
  for (let i: i32 = 0; i < 4; i++) {
    let smaller: i32 = 0;
    for (let j: i32 = i + 1; j < 4; j++) {
      if (s1Ep[base + 8 + j] < s1Ep[base + 8 + i]) smaller++;
    }
    r += smaller * FACT[3 - i];
  }
  return r;
}

// Phase-2 DFS inside G1. Returns true when a solution is recorded.
function dfs2(depth: i32, maxDepth: i32, lastFace: i32): bool {
  nodes++;
  p2Nodes++;
  cntP2++;
  const cp: i32 = s2Cp[depth];
  const ep: i32 = s2Ep[depth];
  const es: i32 = s2Es[depth];
  if (cp == 0 && ep == 0 && es == 0) {
    foundLen = curD1 + depth;
    for (let i: i32 = 0; i < curD1; i++) foundMoves[i] = s1Move[i];
    for (let i: i32 = 0; i < depth; i++) foundMoves[curD1 + i] = s2Move[i];
    return true;
  }
  if (p2Nodes > P2CAP) { p2Abort = true; cntP2Abort++; return false; }
  if (nodes > nodeBudget) { aborted = true; return false; }
  if (nodes > callLimit) { callAborted = true; return false; }
  let h2: i32 = cpSlicePrun[cp * N_ES + es];
  const h2b: i32 = epPrun[ep];
  if (h2b > h2) h2 = h2b;
  if (h2 > maxDepth - depth) return false;
  if (depth == maxDepth) return false;
  for (let g: i32 = 0; g < 10; g++) {
    const m: i32 = G1_MOVES[g];
    const face: i32 = m / 3;
    if (face == lastFace) continue;
    if (lastFace >= 0 && opposite(face, lastFace) && face < lastFace) continue;
    s2Cp[depth + 1] = cpMove[cp * 18 + m];
    s2Ep[depth + 1] = epMove[ep * 10 + g];
    s2Es[depth + 1] = esMove[es * 10 + g];
    s2Move[depth] = m;
    if (dfs2(depth + 1, maxDepth, face)) return true;
    if (aborted) return false;
    if (callAborted) return false;
    if (p2Abort) return false;
  }
  return false;
}

// Phase-1 DFS. p1lim caps the phase-1 depth separately from the total
// length limit: with a loose total-only bound the tree explodes (the
// heuristic barely prunes at shallow depth), while a tight p1lim keeps
// the tree small. At every G1 node, phase 2 runs with the remaining total
// length. Returns true when a solution is recorded.
function dfs1(depth: i32, p1lim: i32, maxLen: i32, lastFace: i32): bool {
  nodes++;
  cntP1++;
  if (nodes > nodeBudget) { aborted = true; return false; }
  if (nodes > callLimit) { callAborted = true; return false; }
  const tw: i32 = s1Twist[depth];
  const fl: i32 = s1Flip[depth];
  const sl: i32 = s1Slice[depth];
  let h1: i32 = twistSlicePrun[tw * N_SLICE + sl];
  const h1b: i32 = flipSlicePrun[fl * N_SLICE + sl];
  if (h1b > h1) h1 = h1b;
  if (h1 > p1lim - depth) return false;
  if (tw == 0 && fl == 0 && sl == SLICE_SOLVED) {
    cntG1++;
    s2Cp[0] = s1Cp[depth];
    s2Ep[0] = epUDFromStack(depth);
    s2Es[0] = epEFromStack(depth);
    curD1 = depth;
    if (collectOnly) {
      // Scan mode: record the best lower bound (d1 + h2) over G1 nodes.
      let h2v: i32 = cpSlicePrun[s2Cp[0] * N_ES + s2Es[0]];
      const h2vb: i32 = epPrun[s2Ep[0]];
      if (h2vb > h2v) h2v = h2vb;
      scanG1Count++;
      if (depth + h2v < scanMinTotal) scanMinTotal = depth + h2v;
    } else if (collecting) {
      // Collection mode: record the node (only at the current level, so
      // each node is stored once across the p1lim levels) and keep going.
      let h2v: i32 = cpSlicePrun[s2Cp[0] * N_ES + s2Es[0]];
      const h2vb: i32 = epPrun[s2Ep[0]];
      if (h2vb > h2v) h2v = h2vb;
      if (depth == collectLevel && depth > collectFrom) recordNode(depth, h2v);
    } else {
      // Phase 2 by iterative deepening from its own lower bound, so the
      // completion found for this G1 node is the shortest one for it.
      let h2start: i32 = cpSlicePrun[s2Cp[0] * N_ES + s2Es[0]];
      const h2b: i32 = epPrun[s2Ep[0]];
      if (h2b > h2start) h2start = h2b;
      p2Nodes = 0;
      p2Abort = false;
      for (let d2: i32 = h2start; d2 <= maxLen - depth; d2++) {
        if (dfs2(0, d2, lastFace)) return true;
        if (aborted) return false;
        if (callAborted) return false;
        if (p2Abort) break;
      }
    }
  }
  if (depth == p1lim) return false;
  const epBase: i32 = depth * 12;
  for (let m: i32 = 0; m < 18; m++) {
    const face: i32 = m / 3;
    if (face == lastFace) continue;
    if (lastFace >= 0 && opposite(face, lastFace) && face < lastFace) continue;
    s1Twist[depth + 1] = twistMove[tw * 18 + m];
    s1Flip[depth + 1] = flipMove[fl * 18 + m];
    s1Slice[depth + 1] = sliceMove[sl * 18 + m];
    s1Cp[depth + 1] = cpMove[s1Cp[depth] * 18 + m];
    const mepBase: i32 = m * 12;
    for (let to: i32 = 0; to < 12; to++) {
      s1Ep[(depth + 1) * 12 + to] = s1Ep[epBase + mep[mepBase + to]];
    }
    s1Move[depth] = m;
    if (dfs1(depth + 1, p1lim, maxLen, face)) return true;
    if (aborted) return false;
    if (callAborted) return false;
  }
  return false;
}

// Try one view (rotation r, optionally the inverse cube) at a total-length
// limit. Phase 1 is deepened one level at a time from its heuristic lower
// bound up to P1CAP; at every G1 node, phase 2 runs with the remaining
// total length. On success, converts the found moves back to the original
// frame and stores them as the best solution. Returns true when found.
// (P1CAP = 12: the deepest phase-1 level the budget can afford.)
const P1CAP: i32 = 12;

function tryView(v: i32, maxLen: i32): bool {
  if (aborted) return false;
  callLimit = nodes + PER_CALL_CAP;
  callAborted = false;
  const r: i32 = v % 6;
  const inv: bool = v >= 6;
  const pbase: i32 = r * 54;
  for (let i: i32 = 0; i < 54; i++) rotBuf[rotPerm[pbase + i]] = inBuf[i];
  if (!parseFacelets(rotBuf, vCp, vCo, vEp, vEo)) return false;
  if (inv) invertCubie(vCp, vCo, vEp, vEo);
  // Seed the depth-0 phase-1 state from the view cubie.
  for (let i: i32 = 0; i < 8; i++) { tCp[i] = vCp[i]; tCo[i] = vCo[i]; }
  for (let i: i32 = 0; i < 12; i++) { tEp[i] = vEp[i]; tEo[i] = vEo[i]; }
  s1Twist[0] = twistIndex();
  s1Flip[0] = flipIndex();
  s1Slice[0] = sliceIndex();
  s1Cp[0] = cpIndex();
  for (let i: i32 = 0; i < 12; i++) s1Ep[i] = vEp[i];
  // Phase-1 lower bound for this view.
  let h1start: i32 = twistSlicePrun[s1Twist[0] * N_SLICE + s1Slice[0]];
  const h1b: i32 = flipSlicePrun[s1Flip[0] * N_SLICE + s1Slice[0]];
  if (h1b > h1start) h1start = h1b;
  const p1cap: i32 = maxLen < P1CAP ? maxLen : P1CAP;
  let ok: bool = false;
  for (let p1: i32 = h1start; p1 <= p1cap; p1++) {
    if (dfs1(0, p1, maxLen, -1)) { ok = true; break; }
    if (aborted) return false;
    if (callAborted) return false;
  }
  if (!ok) return false;
  // Convert the found moves (rotated frame) back to the original frame.
  const phibase: i32 = r * 6;
  for (let i: i32 = 0; i < foundLen; i++) {
    const m: i32 = foundMoves[i];
    bestMoves[i] = rotPhiInv[phibase + m / 3] * 3 + (m % 3);
  }
  bestLen = foundLen;
  if (inv) {
    // Invert the sequence: reverse order, flip each quarter turn.
    for (let i: i32 = 0; i < bestLen; i++) foundMoves[i] = bestMoves[i];
    for (let i: i32 = 0; i < bestLen; i++) {
      const m: i32 = foundMoves[bestLen - 1 - i];
      const p: i32 = m % 3;
      bestMoves[i] = (m / 3) * 3 + (p == 0 ? 2 : p == 2 ? 0 : 1);
    }
  }
  return true;
}

// ---- Exports (called by main.ts) ----
export function inputPtr(): i32 {
  return changetype<i32>(inBuf.dataStart);
}

export function outputPtr(): i32 {
  return changetype<i32>(outBuf.dataStart);
}

export function nodesUsed(): i32 {
  return nodes;
}

// Solve the cube in inBuf (54 facelet bytes); write the solution move
// string (ASCII, no trailing newline) to outBuf; return its byte length.
export function solve(): i32 {
  ensureInit();
  nodes = 0;
  nodeBudget = PER_CUBE_BUDGET;
  aborted = false;
  bestLen = 999;

  // Order the 12 views by their phase-1 lower bound (cheapest promise
  // first). Seeding a view is just a parse plus three table lookups, so
  // this costs nothing next to the search.
  const order: Int32Array = new Int32Array(12);
  const h1v: Int32Array = new Int32Array(12);
  for (let v: i32 = 0; v < 12; v++) {
    order[v] = v;
    h1v[v] = seedView(v) ? seedH1 : 999;
  }
  for (let a: i32 = 1; a < 12; a++) {
    const key: i32 = order[a];
    let b: i32 = a - 1;
    while (b >= 0 && h1v[order[b]] > h1v[key]) {
      order[b + 1] = order[b];
      b--;
    }
    order[b + 1] = key;
  }

  // Pass 1: first solution at cap 21, views in bound order. tryView
  // runs phase 2 inline at every G1 node, so the first success is
  // usually short already; the per-call cap keeps one stubborn view
  // from eating the whole per-cube budget.
  for (let oi: i32 = 0; oi < 12; oi++) {
    if (aborted) break;
    if (tryView(order[oi], 21)) break;
  }

  // Pass 2: improve while the budget lasts and the solution is longer
  // than 17. Each view gets one more try at (bestLen - 1); a success
  // restarts the scan from the most promising view. Guarded by
  // bestLen < 999: if pass 1 found nothing, skip straight to the
  // emergency path instead of burning the whole budget on a cap-998
  // search that cannot succeed.
  while (!aborted && bestLen > 17 && bestLen < 999) {
    let improved: bool = false;
    for (let oi: i32 = 0; oi < 12; oi++) {
      if (aborted || bestLen <= 17) break;
      if (tryView(order[oi], bestLen - 1)) { improved = true; break; }
    }
    if (!improved) break;
  }

  // Emergency: nothing found (should not happen) — fresh budget, one
  // view to depth 13, then every view.
  if (bestLen >= 999) {
    nodes = 0;
    nodeBudget = EMERGENCY_BUDGET;
    aborted = false;
    for (let v: i32 = 0; v < 12; v++) {
      if (tryView(v, 30)) break;
      if (aborted) break;
    }
  }

  // Write the solution as ASCII move tokens separated by single spaces.
  let out: i32 = 0;
  if (bestLen < 999) {
    for (let i: i32 = 0; i < bestLen; i++) {
      if (i > 0) outBuf[out++] = 32; // space
      const m: i32 = bestMoves[i];
      outBuf[out++] = FACE_LETTER[m / 3];
      const p: i32 = m % 3;
      if (p == 1) outBuf[out++] = 50; // '2'
      else if (p == 2) outBuf[out++] = 39; // '\''
    }
  }
  return out;
}

// ---- DEBUG exports (temporary; removed before submit) ----
export function dbgApplyTwist(m: i32): i32 {
  ensureInit();
  setSolved();
  applyScratch(m);
  return twistIndex();
}
export function dbgApplyFlip(m: i32): i32 {
  ensureInit();
  setSolved();
  applyScratch(m);
  return flipIndex();
}
export function dbgApplySlice(m: i32): i32 {
  ensureInit();
  setSolved();
  applyScratch(m);
  return sliceIndex();
}
export function dbgApplyCp(m: i32): i32 {
  ensureInit();
  setSolved();
  applyScratch(m);
  return cpIndex();
}
// Parse inBuf and return one coordinate (kind: 0 twist, 1 flip, 2 slice, 3 cp).
export function dbgCoord(kind: i32): i32 {
  ensureInit();
  if (!parseFacelets(inBuf, vCp, vCo, vEp, vEo)) return -1;
  for (let i: i32 = 0; i < 8; i++) { tCp[i] = vCp[i]; tCo[i] = vCo[i]; }
  for (let i: i32 = 0; i < 12; i++) { tEp[i] = vEp[i]; tEo[i] = vEo[i]; }
  if (kind == 0) return twistIndex();
  if (kind == 1) return flipIndex();
  if (kind == 2) return sliceIndex();
  return cpIndex();
}
// Phase-1 heuristic of the parsed cube.
export function dbgH1(): i32 {
  ensureInit();
  if (!parseFacelets(inBuf, vCp, vCo, vEp, vEo)) return -1;
  for (let i: i32 = 0; i < 8; i++) { tCp[i] = vCp[i]; tCo[i] = vCo[i]; }
  for (let i: i32 = 0; i < 12; i++) { tEp[i] = vEp[i]; tEo[i] = vEo[i]; }
  const tw: i32 = twistIndex();
  const fl: i32 = flipIndex();
  const sl: i32 = sliceIndex();
  let h: i32 = twistSlicePrun[tw * N_SLICE + sl];
  const h2: i32 = flipSlicePrun[fl * N_SLICE + sl];
  if (h2 > h) h = h2;
  return h;
}
// Unvisited (255) entries in a pruning table (kind 0..3).
export function dbgPruneUnvisited(kind: i32): i32 {
  ensureInit();
  let tab: Uint8Array = twistSlicePrun;
  if (kind == 1) tab = flipSlicePrun;
  else if (kind == 2) tab = cpSlicePrun;
  else if (kind == 3) tab = epPrun;
  let n: i32 = 0;
  for (let i: i32 = 0; i < tab.length; i++) if (tab[i] == 255) n++;
  return n;
}
// Max depth in a pruning table (kind 0..3).
export function dbgPruneMax(kind: i32): i32 {
  ensureInit();
  let tab: Uint8Array = twistSlicePrun;
  if (kind == 1) tab = flipSlicePrun;
  else if (kind == 2) tab = cpSlicePrun;
  else if (kind == 3) tab = epPrun;
  let m: i32 = 0;
  for (let i: i32 = 0; i < tab.length; i++) if (tab[i] != 255 && <i32>tab[i] > m) m = tab[i];
  return m;
}
// One view search with an explicit budget. Returns bestLen or -1.
export function dbgTryView(v: i32, maxLen: i32, budget: i32): i32 {
  ensureInit();
  nodes = 0;
  nodeBudget = budget;
  aborted = false;
  bestLen = 999;
  cntP1 = 0;
  cntP2 = 0;
  cntG1 = 0;
  cntP2Abort = 0;
  if (tryView(v, maxLen)) return bestLen;
  return -1;
}
export function dbgCntP1(): i32 { return cntP1; }
export function dbgCntP2(): i32 { return cntP2; }
export function dbgCntG1(): i32 { return cntG1; }
export function dbgCntP2Abort(): i32 { return cntP2Abort; }
// Scan G1 nodes at phase-1 depth <= p1cap (view 0, no phase 2). Returns the
// minimum (d1 + h2) over all G1 nodes found (a lower bound on the best
// total length reachable with phase-1 depth <= p1cap).
export function dbgG1Scan(p1cap: i32): i32 {
  ensureInit();
  if (!parseFacelets(inBuf, vCp, vCo, vEp, vEo)) return -1;
  for (let i: i32 = 0; i < 8; i++) { tCp[i] = vCp[i]; tCo[i] = vCo[i]; }
  for (let i: i32 = 0; i < 12; i++) { tEp[i] = vEp[i]; tEo[i] = vEo[i]; }
  s1Twist[0] = twistIndex();
  s1Flip[0] = flipIndex();
  s1Slice[0] = sliceIndex();
  s1Cp[0] = cpIndex();
  for (let i: i32 = 0; i < 12; i++) s1Ep[i] = vEp[i];
  let h1start: i32 = twistSlicePrun[s1Twist[0] * N_SLICE + s1Slice[0]];
  const h1b: i32 = flipSlicePrun[s1Flip[0] * N_SLICE + s1Slice[0]];
  if (h1b > h1start) h1start = h1b;
  collectOnly = true;
  scanMinTotal = 999;
  scanG1Count = 0;
  nodes = 0;
  nodeBudget = 200000000;
  aborted = false;
  for (let p1: i32 = h1start; p1 <= p1cap; p1++) {
    dfs1(0, p1, 999, -1);
    if (aborted) break;
  }
  collectOnly = false;
  return scanMinTotal;
}
export function dbgScanG1Count(): i32 { return scanG1Count; }
export function dbgScanNodes(): i32 { return nodes; }
// Rotation permutation value: rotPerm[r*54+i].
export function dbgRotPerm(r: i32, i: i32): i32 {
  ensureInit();
  return rotPerm[r * 54 + i];
}

// Move-table entry (kind 0 twist, 1 flip, 2 slice, 3 cp, 4 epUD, 5 epE;
// for kinds 4/5, m is the G1 slot 0..9).
export function dbgMoveTable(kind: i32, idx: i32, m: i32): i32 {
  ensureInit();
  if (kind == 0) return twistMove[idx * 18 + m];
  if (kind == 1) return flipMove[idx * 18 + m];
  if (kind == 2) return sliceMove[idx * 18 + m];
  if (kind == 3) return cpMove[idx * 18 + m];
  if (kind == 4) return epMove[idx * 10 + m];
  return esMove[idx * 10 + m];
}
// Pruning-table entry (kind 0 twistSlice, 1 flipSlice, 2 cpSlice, 3 ep).
export function dbgPrune(kind: i32, idx: i32): i32 {
  ensureInit();
  if (kind == 0) return twistSlicePrun[idx];
  if (kind == 1) return flipSlicePrun[idx];
  if (kind == 2) return cpSlicePrun[idx];
  return epPrun[idx];
}
// Parse stage of inBuf: 0 = ok, 1..8 = corner (i+1) failed, 11..22 = edge (i+11) failed.
export function dbgParseStage(): i32 {
  ensureInit();
  for (let i: i32 = 0; i < 8; i++) {
    let ori: i32 = 0;
    const fb: i32 = i * 3;
    while (ori < 3) {
      const ch: i32 = inBuf[CORNER_FACELET[fb + ori]];
      if (ch == 85 || ch == 68) break;
      ori++;
    }
    if (ori == 3) return 1 + i;
    const c0: i32 = inBuf[CORNER_FACELET[fb + ori]];
    const c1: i32 = inBuf[CORNER_FACELET[fb + (ori + 1) % 3]];
    const c2: i32 = inBuf[CORNER_FACELET[fb + (ori + 2) % 3]];
    let j: i32 = -1;
    for (let k: i32 = 0; k < 8; k++) {
      if (CORNER_COLOR[k * 3] == c0 && CORNER_COLOR[k * 3 + 1] == c1 && CORNER_COLOR[k * 3 + 2] == c2) {
        j = k;
        break;
      }
    }
    if (j < 0) return 1 + i;
  }
  for (let i: i32 = 0; i < 12; i++) {
    const a: i32 = inBuf[EDGE_FACELET[i * 2]];
    const b: i32 = inBuf[EDGE_FACELET[i * 2 + 1]];
    let j: i32 = -1;
    for (let k: i32 = 0; k < 12; k++) {
      if (EDGE_COLOR[k * 2] == a && EDGE_COLOR[k * 2 + 1] == b) { j = k; break; }
      if (EDGE_COLOR[k * 2] == b && EDGE_COLOR[k * 2 + 1] == a) { j = k; break; }
    }
    if (j < 0) return 11 + i;
  }
  return 0;
}

// ---- Collect-then-best-first search (the production path) ----
// Phase 1 enumerates G1 nodes and records them; phase 2 is then tried on
// the most promising nodes first (smallest d1 + h2). This beats running
// phase 2 inline in DFS order, where most G1 nodes have a phase-2 lower
// bound above the remaining length and the budget is burned on them.
const MAXCOLL: i32 = 32768;
const MAXATTEMPT: i32 = 48;
let collecting: bool = false;
let collectLevel: i32 = 0;
let collectViewId: i32 = 0;
let collCount: i32 = 0;
let collView: Uint8Array = new Uint8Array(MAXCOLL);
let collD1: Uint8Array = new Uint8Array(MAXCOLL);
let collCp: Uint16Array = new Uint16Array(MAXCOLL);
let collEp: Uint16Array = new Uint16Array(MAXCOLL);
let collEs: Uint8Array = new Uint8Array(MAXCOLL);
let collH2: Uint8Array = new Uint8Array(MAXCOLL);
let collKey: Uint8Array = new Uint8Array(MAXCOLL);
let collMoves: Uint8Array = new Uint8Array(MAXCOLL * 14);
let collTried: Uint8Array = new Uint8Array(MAXCOLL);
let viewMinKey: Int32Array = new Int32Array(12);
let viewCollUpTo: Int32Array = new Int32Array(12);
let collectFrom: i32 = -1;
let seedH1: i32 = 0;

// Seed the depth-0 phase-1 state for view v (rotation v%6, inverse when
// v>=6). Returns false on a parse failure. Sets seedH1.
function seedView(v: i32): bool {
  const r: i32 = v % 6;
  const inv: bool = v >= 6;
  const pbase: i32 = r * 54;
  for (let i: i32 = 0; i < 54; i++) rotBuf[rotPerm[pbase + i]] = inBuf[i];
  if (!parseFacelets(rotBuf, vCp, vCo, vEp, vEo)) return false;
  if (inv) invertCubie(vCp, vCo, vEp, vEo);
  for (let i: i32 = 0; i < 8; i++) { tCp[i] = vCp[i]; tCo[i] = vCo[i]; }
  for (let i: i32 = 0; i < 12; i++) { tEp[i] = vEp[i]; tEo[i] = vEo[i]; }
  s1Twist[0] = twistIndex();
  s1Flip[0] = flipIndex();
  s1Slice[0] = sliceIndex();
  s1Cp[0] = cpIndex();
  for (let i: i32 = 0; i < 12; i++) s1Ep[i] = vEp[i];
  let h: i32 = twistSlicePrun[s1Twist[0] * N_SLICE + s1Slice[0]];
  const hb: i32 = flipSlicePrun[s1Flip[0] * N_SLICE + s1Slice[0]];
  if (hb > h) h = hb;
  seedH1 = h;
  return true;
}

// Record the G1 node at the current DFS depth (called from dfs1's G1
// branch while collecting). Only nodes at the current collect level are
// recorded, so each node is stored exactly once across the p1lim levels.
function recordNode(depth: i32, h2v: i32): void {
  if (collCount >= MAXCOLL) return;
  const idx: i32 = collCount++;
  collView[idx] = collectViewId;
  collD1[idx] = depth;
  collCp[idx] = s2Cp[0];
  collEp[idx] = s2Ep[0];
  collEs[idx] = s2Es[0];
  collH2[idx] = h2v;
  collKey[idx] = depth + h2v;
  for (let i: i32 = 0; i < depth; i++) collMoves[idx * 14 + i] = s1Move[i];
  if (i32(collKey[idx]) < viewMinKey[collectViewId]) viewMinKey[collectViewId] = i32(collKey[idx]);
}

// Enumerate view v's phase-1 tree up to depth p1lim, collecting its G1
// nodes. Iterative deepening on p1lim; each level records only the nodes
// at exactly that depth.
function collectView(v: i32, p1lim: i32): void {
  if (aborted) return;
  if (!seedView(v)) return;
  collectViewId = v;
  collecting = true;
  const cap: i32 = p1lim < P1CAP ? p1lim : P1CAP;
  collectFrom = viewCollUpTo[v];
  for (let p1: i32 = seedH1; p1 <= cap; p1++) {
    collectLevel = p1;
    dfs1(0, p1, 999, -1);
    if (aborted) break;
  }
  collecting = false;
  if (cap > viewCollUpTo[v]) viewCollUpTo[v] = cap;
}

// Convert the recorded solution (foundMoves, in the view's frame) back to
// the original frame and store it as the best solution.
function convertFound(v: i32): void {
  const r: i32 = v % 6;
  const inv: bool = v >= 6;
  const phibase: i32 = r * 6;
  for (let i: i32 = 0; i < foundLen; i++) {
    const m: i32 = foundMoves[i];
    bestMoves[i] = rotPhiInv[phibase + m / 3] * 3 + (m % 3);
  }
  bestLen = foundLen;
  if (inv) {
    for (let i: i32 = 0; i < bestLen; i++) foundMoves[i] = bestMoves[i];
    for (let i: i32 = 0; i < bestLen; i++) {
      const m: i32 = foundMoves[bestLen - 1 - i];
      const p: i32 = m % 3;
      bestMoves[i] = (m / 3) * 3 + (p == 0 ? 2 : p == 2 ? 0 : 1);
    }
  }
}

// Try phase 2 on the collected G1 nodes, in increasing (d1 + h2) order,
// looking for a solution strictly shorter than `target`. Returns true
// when the best solution improved.
function tryCollected(target: i32): bool {
  const before: i32 = bestLen;
  let attempts: i32 = 0;
  for (let key: i32 = 0; key < target && attempts < MAXATTEMPT; key++) {
    for (let i: i32 = 0; i < collCount && attempts < MAXATTEMPT; i++) {
      if (collKey[i] != key || collTried[i] != 0) continue;
      const d1: i32 = collD1[i];
      if (d1 + collH2[i] >= target) continue;
      attempts++;
      s2Cp[0] = collCp[i];
      s2Ep[0] = collEp[i];
      s2Es[0] = collEs[i];
      curD1 = d1;
      for (let j: i32 = 0; j < d1; j++) s1Move[j] = collMoves[i * 14 + j];
      p2Nodes = 0;
      p2Abort = false;
      let done2: bool = false;
      const lastFace: i32 = d1 > 0 ? collMoves[i * 14 + d1 - 1] / 3 : -1;
      for (let d2: i32 = collH2[i]; d2 <= target - 1 - d1; d2++) {
        if (dfs2(0, d2, lastFace)) { done2 = true; break; }
        if (aborted) return bestLen < before;
        if (p2Abort) break;
      }
      if (!p2Abort) collTried[i] = 1;
      if (done2 && foundLen < bestLen) {
        convertFound(collView[i]);
        target = bestLen;
      }
      if (aborted) return bestLen < before;
    }
  }
  return bestLen < before;
}
