export const MAPPER_VOCAB_SIZE = 4096;

export const STD_TAG_NAMES = [
  "style/messy", "expression/simple", "expression/chaotic", "style/geometric", "style/freeform",
  "style/grid snap", "style/hexgrid", "style/symmetrical", "gimmick/playfield constraint",
  "expression/old-style revival", "expression/repetition", "expression/progression",
  "expression/high contrast", "expression/improvisation", "skillset/tech", "tech/slider tech",
  "tech/finger control", "sliders/complex sv", "skillset/jumps", "jumps/sharp", "jumps/wide",
  "jumps/linear", "tech/aim control", "streams/flow aim", "streams/bursts", "skillset/streams",
  "streams/spaced streams", "streams/stamina", "streams/cutstreams", "skillset/reading",
  "reading/visually dense", "reading/overlaps", "skillset/precision", "skillset/alt",
  "meta/collab", "meta/multi-song", "meta/variable timing", "meta/time signatures",
  "style/clean", "sliders/complex slidershapes", "gimmick/aspire", "style/distance snap",
  "context/mapping contest", "context/tournament custom", "expression/iNiS-style", "gimmick/2B",
  "expression/playfield usage", "gimmick/tag", "expression/difficulty spike", "style/avant-garde",
  "additions/keysounds", "gimmick/storyboard", "sliders/low sv", "sliders/high sv",
  "meta/mega collab", "gimmick/slider only", "gimmick/circle only", "additions/custom skin",
  "gimmick/video", "reading/perfect stacks", "gimmick/ninja spinners", "meta/accelerating bpm",
  "context/custom song", "streams/speed", "gimmick/memory", "meta/swing", "jumps/squares",
  "jumps/triangles", "jumps/cross-screen", "jumps/stamina", "skillset/gimmick", "jumps/stars",
  "jumps/back and forth", "jumps/freeform", "streams/doubles", "streams/quads",
  "expression/inspo", "expression/conceptual", "additions/combo colours",
] as const;

export const TAG_DIM = STD_TAG_NAMES.length;

export const TAG_TO_IDX: ReadonlyMap<string, number> = new Map(
  STD_TAG_NAMES.map((name, i) => [name, i]),
);

export const DEFAULT_POS_TAGS: readonly string[] = ["style/clean", "streams/flow aim"];
export const DEFAULT_NEG_TAGS: readonly string[] = [
  "style/messy",
  "expression/chaotic",
  "reading/overlaps",
];

export const FEATURED_POS_TAGS: readonly string[] = [
  "style/clean",
  "streams/flow aim",
  "skillset/jumps",
  "skillset/streams",
  "skillset/tech",
  "skillset/alt",
  "streams/bursts",
  "streams/spaced streams",
  "jumps/sharp",
  "jumps/wide",
  "tech/slider tech",
  "tech/aim control",
  "style/geometric",
  "style/symmetrical",
  "expression/high contrast",
  "expression/simple",
];

export const FEATURED_NEG_TAGS: readonly string[] = [
  "style/messy",
  "expression/chaotic",
  "reading/overlaps",
  "reading/visually dense",
  "gimmick/2B",
  "expression/difficulty spike",
];

export function encodeTagNames(names: readonly string[]): Float32Array {
  const vec = new Float32Array(TAG_DIM);
  for (const raw of names) {
    const idx = TAG_TO_IDX.get(raw.trim());
    if (idx !== undefined) vec[idx] = 1.0;
  }
  return vec;
}

// Pure RFC 7693 BLAKE2b (digest_size = 4) so hashMapperId matches Python's hashlib.blake2b(digest_size=4) bit-for-bit.
const BLAKE2B_IV = new BigUint64Array([
  0x6a09e667f3bcc908n, 0xbb67ae8584caa73bn, 0x3c6ef372fe94f82bn, 0xa54ff53a5f1d36f1n,
  0x510e527fade682d1n, 0x9b05688c2b3e6c1fn, 0x1f83d9abfb41bd6bn, 0x5be0cd19137e2179n,
]);

const SIGMA = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
  [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
  [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
  [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
  [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
  [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
  [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
  [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
  [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
  [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

const MASK64 = 0xffffffffffffffffn;

function rotr64(x: bigint, n: bigint): bigint {
  return ((x >> n) | ((x << (64n - n)) & MASK64)) & MASK64;
}

function blake2b4Uint32(input: Uint8Array): number {
  const h = new BigUint64Array(BLAKE2B_IV);
  // Parameter block word 0: digest_len=4, key_len=0, fanout=1, depth=1 -> 0x01010004
  h[0] ^= 0x01010004n;

  const block = new Uint8Array(128);
  block.set(input.subarray(0, Math.min(128, input.length)));
  const dv = new DataView(block.buffer);
  const m = new BigUint64Array(16);
  for (let i = 0; i < 16; i++) m[i] = dv.getBigUint64(i * 8, true);

  const v = new BigUint64Array(16);
  for (let i = 0; i < 8; i++) {
    v[i] = h[i];
    v[i + 8] = BLAKE2B_IV[i];
  }
  v[12] ^= BigInt(input.length);
  v[14] ^= MASK64; // final block flag

  const mix = (a: number, b: number, c: number, d: number, x: bigint, y: bigint) => {
    v[a] = (v[a] + v[b] + x) & MASK64;
    v[d] = rotr64(v[d] ^ v[a], 32n);
    v[c] = (v[c] + v[d]) & MASK64;
    v[b] = rotr64(v[b] ^ v[c], 24n);
    v[a] = (v[a] + v[b] + y) & MASK64;
    v[d] = rotr64(v[d] ^ v[a], 16n);
    v[c] = (v[c] + v[d]) & MASK64;
    v[b] = rotr64(v[b] ^ v[c], 63n);
  };

  for (let r = 0; r < 12; r++) {
    const s = SIGMA[r % 10];
    mix(0, 4, 8, 12, m[s[0]], m[s[1]]);
    mix(1, 5, 9, 13, m[s[2]], m[s[3]]);
    mix(2, 6, 10, 14, m[s[4]], m[s[5]]);
    mix(3, 7, 11, 15, m[s[6]], m[s[7]]);
    mix(0, 5, 10, 15, m[s[8]], m[s[9]]);
    mix(1, 6, 11, 12, m[s[10]], m[s[11]]);
    mix(2, 7, 8, 13, m[s[12]], m[s[13]]);
    mix(3, 4, 9, 14, m[s[14]], m[s[15]]);
  }

  const h0 = h[0] ^ v[0] ^ v[8];
  return Number(h0 & 0xffffffffn);
}

export function hashMapperId(userId: number | string | null | undefined): number {
  if (userId == null) return 0;
  const uid = Number.parseInt(String(userId).trim(), 10);
  if (!Number.isFinite(uid) || uid <= 0) return 0;
  const bytes = new TextEncoder().encode(String(uid));
  const val = blake2b4Uint32(bytes);
  return 1 + (val % (MAPPER_VOCAB_SIZE - 1));
}
