/** Same-origin zero-import Blood `rosu-pp` + unified Mappu physics/slider/scoring WASM bindings (`rosu_blood.wasm`). */

export interface BloodRating {
  readonly stars: number;
  readonly aim: number;
  readonly speed: number;
  readonly reading: number;
  readonly nCircles: number;
  readonly nSliders: number;
  readonly nSpinners: number;
  readonly maxCombo: number;
  readonly pp: number;
  readonly ppAim: number;
  readonly ppSpeed: number;
  readonly ppAccuracy: number;
  readonly ppReading: number;
  readonly maxAimStrain: number;
  readonly meanAimStrain: number;
  readonly maxSpeedStrain: number;
  readonly meanSpeedStrain: number;
  readonly speedNoteCount: number;
  readonly readingDifficultNoteCount: number;
  readonly aimDifficultSliderCount: number;
}

export interface BloodCandidateScore {
  readonly rating: BloodRating;
  readonly consecOverlap: number;
  readonly score: number;
}

export interface BloodWasmExports {
  readonly memory: WebAssembly.Memory;
  readonly __wasm_call_ctors?: () => void;
  readonly blood_alloc: (size: number, align: number) => number;
  readonly blood_free: (ptr: number, size: number) => void;
  readonly rosu_blood_fields: () => bigint;
  readonly rosu_blood_calculate: (
    textPtr: number,
    textLen: number,
    lazer: number,
    hidden: number,
    ratesPtr: number,
    ratesLen: number,
    outPtr: number,
    outLen: number,
  ) => number;
  readonly mappu_encode_cursor_state: (
    ex: number,
    ey: number,
    theta: number,
    prevKind: number,
    prevOddRep: number,
    prevDistPx: number,
    outPtr: number,
    outLen: number,
  ) => number;
  readonly mappu_valid_polar_masks: (
    ex: number,
    ey: number,
    theta: number,
    dtTailMs: number,
    prevWasSlider: number,
    margin: number,
    applyPhysics: number,
    outDistPtr: number,
    outDistLen: number,
    outPairPtr: number,
    outPairLen: number,
  ) => number;
  readonly mappu_valid_slider_exit_mask: (
    hx: number,
    hy: number,
    thetaIn: number,
    pixelLength: number,
    margin: number,
    outMaskPtr: number,
    outMaskLen: number,
  ) => number;
  readonly mappu_decode_slider_curve: (
    thetaIn: number,
    exitAngBin: number,
    chordRatioBin: number,
    c1AlongBin: number,
    c1PerpBin: number,
    c2AlongBin: number,
    c2PerpBin: number,
    outUvecPtr: number,
    outUvecLen: number,
  ) => number;
  readonly mappu_advance_slider_cursor: (
    hx: number,
    hy: number,
    uvecPtr: number,
    uvecLen: number,
    pixelLength: number,
    repeats: number,
    thetaIn: number,
    outCursorPtr: number,
    outCursorLen: number,
  ) => number;
  readonly mappu_reconstruct_slider_anchors: (
    hx: number,
    hy: number,
    uvecPtr: number,
    uvecLen: number,
    pixelLength: number,
    outAnchorsPtr: number,
    outAnchorsLen: number,
  ) => number;
  readonly mappu_score_candidate: (
    textPtr: number,
    textLen: number,
    targetSr: number,
    circleSize: number,
    lazer: number,
    outFieldsPtr: number,
    outFieldsLen: number,
  ) => number;
}

const N_FIELDS = 20;
const N_SCORE_FIELDS = 22;
const CURSOR_STATE_DIM = 46;
const DIST_VOCAB = 96;
const ANGLE_VOCAB = 72;

function unpackRating(vals: Float64Array, offset = 0): BloodRating {
  return {
    stars: vals[offset + 0],
    aim: vals[offset + 1],
    speed: vals[offset + 2],
    reading: vals[offset + 3],
    nCircles: vals[offset + 4],
    nSliders: vals[offset + 5],
    nSpinners: vals[offset + 6],
    maxCombo: vals[offset + 7],
    pp: vals[offset + 8],
    ppAim: vals[offset + 9],
    ppSpeed: vals[offset + 10],
    ppAccuracy: vals[offset + 11],
    ppReading: vals[offset + 12],
    maxAimStrain: vals[offset + 13],
    meanAimStrain: vals[offset + 14],
    maxSpeedStrain: vals[offset + 15],
    meanSpeedStrain: vals[offset + 16],
    speedNoteCount: vals[offset + 17],
    readingDifficultNoteCount: vals[offset + 18],
    aimDifficultSliderCount: vals[offset + 19],
  };
}

/** Persistent handle to the unified Blood WASM core with reusable zero-churn scratch buffers. */
export class BloodCore {
  readonly exports: BloodWasmExports;
  private readonly encoder = new TextEncoder();

  // Reusable scratch buffers in WASM linear memory (zero per-step alloc/free overhead)
  private readonly cursorStatePtr: number;
  private readonly distMaskPtr: number;
  private readonly pairMaskPtr: number;
  private readonly exitMaskPtr: number;
  private readonly uvecInPtr: number;
  private readonly uvecOutPtr: number;
  private readonly cursorOutPtr: number;
  private readonly anchorsOutPtr: number;
  private readonly scoreOutPtr: number;

  constructor(ex: BloodWasmExports) {
    this.exports = ex;
    this.cursorStatePtr = ex.blood_alloc(CURSOR_STATE_DIM * 4, 4);
    this.distMaskPtr = ex.blood_alloc(DIST_VOCAB, 1);
    this.pairMaskPtr = ex.blood_alloc(DIST_VOCAB * ANGLE_VOCAB, 1);
    this.exitMaskPtr = ex.blood_alloc(ANGLE_VOCAB, 1);
    this.uvecInPtr = ex.blood_alloc(6 * 8, 8);
    this.uvecOutPtr = ex.blood_alloc(7 * 8, 8);
    this.cursorOutPtr = ex.blood_alloc(3 * 8, 8);
    this.anchorsOutPtr = ex.blood_alloc(6 * 4, 4);
    this.scoreOutPtr = ex.blood_alloc(N_SCORE_FIELDS * 8, 8);
  }

  encodeCursorState(
    ex: number,
    ey: number,
    theta: number,
    prevKind: number,
    prevOddRep = false,
    prevDistPx = 0.0,
  ): Float32Array {
    const st = this.exports.mappu_encode_cursor_state(
      ex,
      ey,
      theta,
      prevKind,
      prevOddRep ? 1 : 0,
      prevDistPx,
      this.cursorStatePtr,
      CURSOR_STATE_DIM,
    );
    if (st !== 1) throw new Error(`mappu_encode_cursor_state failed (status ${st})`);
    return new Float32Array(this.exports.memory.buffer, this.cursorStatePtr, CURSOR_STATE_DIM).slice();
  }

  validPolarMasks(
    ex: number,
    ey: number,
    theta: number,
    dtTailMs: number,
    prevWasSlider: boolean,
    margin = 24.0,
    applyPhysics = true,
  ): { validDist: Uint8Array; validPair: Uint8Array } {
    const st = this.exports.mappu_valid_polar_masks(
      ex,
      ey,
      theta,
      dtTailMs,
      prevWasSlider ? 1 : 0,
      margin,
      applyPhysics ? 1 : 0,
      this.distMaskPtr,
      DIST_VOCAB,
      this.pairMaskPtr,
      DIST_VOCAB * ANGLE_VOCAB,
    );
    if (st !== 1) throw new Error(`mappu_valid_polar_masks failed (status ${st})`);
    const validDist = new Uint8Array(this.exports.memory.buffer, this.distMaskPtr, DIST_VOCAB).slice();
    const validPair = new Uint8Array(
      this.exports.memory.buffer,
      this.pairMaskPtr,
      DIST_VOCAB * ANGLE_VOCAB,
    ).slice();
    return { validDist, validPair };
  }

  validSliderExitMask(
    hx: number,
    hy: number,
    thetaIn: number,
    pixelLength: number,
    margin = 12.0,
  ): Uint8Array {
    const st = this.exports.mappu_valid_slider_exit_mask(
      hx,
      hy,
      thetaIn,
      pixelLength,
      margin,
      this.exitMaskPtr,
      ANGLE_VOCAB,
    );
    if (st !== 1) throw new Error(`mappu_valid_slider_exit_mask failed (status ${st})`);
    return new Uint8Array(this.exports.memory.buffer, this.exitMaskPtr, ANGLE_VOCAB).slice();
  }

  decodeSliderCurve(
    thetaIn: number,
    exitAngBin: number,
    chordRatioBin: number,
    c1AlongBin: number,
    c1PerpBin: number,
    c2AlongBin: number,
    c2PerpBin: number,
  ): readonly [readonly [number, number], readonly [number, number], readonly [number, number]] {
    const st = this.exports.mappu_decode_slider_curve(
      thetaIn,
      exitAngBin,
      chordRatioBin,
      c1AlongBin,
      c1PerpBin,
      c2AlongBin,
      c2PerpBin,
      this.uvecOutPtr,
      7,
    );
    if (st !== 1) throw new Error(`mappu_decode_slider_curve failed (status ${st})`);
    const v = new Float64Array(this.exports.memory.buffer, this.uvecOutPtr, 7);
    return [
      [v[0], v[1]],
      [v[2], v[3]],
      [v[4], v[5]],
    ];
  }

  advanceSliderCursor(
    hx: number,
    hy: number,
    uVec: readonly [readonly [number, number], readonly [number, number], readonly [number, number]],
    pixelLength: number,
    repeats: number,
    thetaIn: number,
  ): [number, number, number] {
    const uIn = new Float64Array(this.exports.memory.buffer, this.uvecInPtr, 6);
    uIn[0] = uVec[0][0];
    uIn[1] = uVec[0][1];
    uIn[2] = uVec[1][0];
    uIn[3] = uVec[1][1];
    uIn[4] = uVec[2][0];
    uIn[5] = uVec[2][1];
    const st = this.exports.mappu_advance_slider_cursor(
      hx,
      hy,
      this.uvecInPtr,
      6,
      pixelLength,
      repeats,
      thetaIn,
      this.cursorOutPtr,
      3,
    );
    if (st !== 1) throw new Error(`mappu_advance_slider_cursor failed (status ${st})`);
    const out = new Float64Array(this.exports.memory.buffer, this.cursorOutPtr, 3);
    return [out[0], out[1], out[2]];
  }

  reconstructSliderCurve(
    hx: number,
    hy: number,
    uVec: readonly [readonly [number, number], readonly [number, number], readonly [number, number]],
    pixelLength: number,
  ): { curveType: "L" | "B"; anchors: Array<readonly [number, number]> } {
    const uIn = new Float64Array(this.exports.memory.buffer, this.uvecInPtr, 6);
    uIn[0] = uVec[0][0];
    uIn[1] = uVec[0][1];
    uIn[2] = uVec[1][0];
    uIn[3] = uVec[1][1];
    uIn[4] = uVec[2][0];
    uIn[5] = uVec[2][1];
    const count = this.exports.mappu_reconstruct_slider_anchors(
      hx,
      hy,
      this.uvecInPtr,
      6,
      pixelLength,
      this.anchorsOutPtr,
      6,
    );
    if (count <= 0) throw new Error(`mappu_reconstruct_slider_anchors failed (count ${count})`);
    const out = new Int32Array(this.exports.memory.buffer, this.anchorsOutPtr, count * 2);
    const anchors: Array<readonly [number, number]> = [];
    for (let i = 0; i < count; i++) {
      anchors.push([out[i * 2], out[i * 2 + 1]]);
    }
    return { curveType: count === 1 ? "L" : "B", anchors };
  }

  scoreCandidate(
    osuText: string | Uint8Array,
    targetSr: number,
    circleSize: number,
    lazer = true,
  ): BloodCandidateScore {
    const bytes = typeof osuText === "string" ? this.encoder.encode(osuText) : osuText;
    const textPtr = this.exports.blood_alloc(Math.max(1, bytes.length), 1);
    try {
      new Uint8Array(this.exports.memory.buffer, textPtr, bytes.length).set(bytes);
      const st = this.exports.mappu_score_candidate(
        textPtr,
        bytes.length,
        targetSr,
        circleSize,
        lazer ? 1 : 0,
        this.scoreOutPtr,
        N_SCORE_FIELDS,
      );
      if (st !== 1) throw new Error(`mappu_score_candidate failed (status ${st})`);
      const vals = new Float64Array(this.exports.memory.buffer, this.scoreOutPtr, N_SCORE_FIELDS);
      return {
        rating: unpackRating(vals, 0),
        consecOverlap: vals[20],
        score: vals[21],
      };
    } finally {
      this.exports.blood_free(textPtr, Math.max(1, bytes.length));
    }
  }

  rateBeatmap(
    osuText: string | Uint8Array,
    options?: { readonly clockRates?: readonly number[]; readonly lazer?: boolean; readonly hidden?: boolean },
  ): BloodRating[] {
    return rateBeatmapWithExports(this.exports, osuText, options);
  }
}

export async function createBloodCoreFromBytes(bytes: BufferSource): Promise<BloodCore> {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const ex = instance.exports as unknown as BloodWasmExports;
  if (ex.__wasm_call_ctors) ex.__wasm_call_ctors();
  const fields = Number(ex.rosu_blood_fields());
  if (fields !== N_FIELDS) {
    throw new Error(`Unexpected rosu_blood_fields=${fields} (expected ${N_FIELDS})`);
  }
  return new BloodCore(ex);
}

let cachedCore: Promise<BloodCore> | null = null;

export function loadBloodCore(url = "/rosu_blood.wasm"): Promise<BloodCore> {
  if (!cachedCore) {
    cachedCore = (async () => {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
      const bytes = await resp.arrayBuffer();
      return createBloodCoreFromBytes(bytes);
    })();
  }
  return cachedCore;
}

export function rateBeatmapWithExports(
  ex: BloodWasmExports,
  osuText: string | Uint8Array,
  options?: { readonly clockRates?: readonly number[]; readonly lazer?: boolean; readonly hidden?: boolean },
): BloodRating[] {
  const bytes = typeof osuText === "string" ? new TextEncoder().encode(osuText) : osuText;
  const rates = options?.clockRates ?? [1.0];
  const lazer = (options?.lazer ?? true) ? 1 : 0;
  const hidden = (options?.hidden ?? false) ? 1 : 0;

  const textPtr = ex.blood_alloc(Math.max(1, bytes.length), 1);
  const ratesPtr = ex.blood_alloc(rates.length * 8, 8);
  const outPtr = ex.blood_alloc(rates.length * N_FIELDS * 8, 8);
  try {
    new Uint8Array(ex.memory.buffer, textPtr, bytes.length).set(bytes);
    new Float64Array(ex.memory.buffer, ratesPtr, rates.length).set(rates);
    const status = ex.rosu_blood_calculate(
      textPtr,
      bytes.length,
      lazer,
      hidden,
      ratesPtr,
      rates.length,
      outPtr,
      rates.length * N_FIELDS,
    );
    if (status !== 1) {
      throw new Error(`rosu_blood_calculate returned status ${status}`);
    }
    const vals = new Float64Array(ex.memory.buffer, outPtr, rates.length * N_FIELDS);
    const out: BloodRating[] = [];
    for (let i = 0; i < rates.length; i++) {
      out.push(unpackRating(vals, i * N_FIELDS));
    }
    return out;
  } finally {
    ex.blood_free(textPtr, Math.max(1, bytes.length));
    ex.blood_free(ratesPtr, rates.length * 8);
    ex.blood_free(outPtr, rates.length * N_FIELDS * 8);
  }
}
