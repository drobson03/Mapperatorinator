/** Same-origin zero-import Blood `rosu-pp` WASM bindings (`rosu_blood.wasm`). */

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

interface BloodWasmExports {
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
}

let cachedExports: Promise<BloodWasmExports> | null = null;

export function loadRosuBloodWasm(url = "/rosu_blood.wasm"): Promise<BloodWasmExports> {
  if (!cachedExports) {
    cachedExports = (async () => {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
      const bytes = await resp.arrayBuffer();
      const { instance } = await WebAssembly.instantiate(bytes, {});
      const ex = instance.exports as unknown as BloodWasmExports;
      if (ex.__wasm_call_ctors) ex.__wasm_call_ctors();
      const fields = Number(ex.rosu_blood_fields());
      if (fields !== 20) {
        throw new Error(`Unexpected rosu_blood_fields=${fields} (expected 20)`);
      }
      return ex;
    })();
  }
  return cachedExports;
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
  const nFields = 20;

  const textPtr = ex.blood_alloc(Math.max(1, bytes.length), 1);
  const ratesPtr = ex.blood_alloc(rates.length * 8, 8);
  const outPtr = ex.blood_alloc(rates.length * nFields * 8, 8);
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
      rates.length * nFields,
    );
    if (status !== 1) {
      throw new Error(`rosu_blood_calculate returned status ${status}`);
    }
    const vals = new Float64Array(ex.memory.buffer, outPtr, rates.length * nFields);
    const out: BloodRating[] = [];
    for (let i = 0; i < rates.length; i++) {
      const b = i * nFields;
      out.push({
        stars: vals[b + 0],
        aim: vals[b + 1],
        speed: vals[b + 2],
        reading: vals[b + 3],
        nCircles: vals[b + 4],
        nSliders: vals[b + 5],
        nSpinners: vals[b + 6],
        maxCombo: vals[b + 7],
        pp: vals[b + 8],
        ppAim: vals[b + 9],
        ppSpeed: vals[b + 10],
        ppAccuracy: vals[b + 11],
        ppReading: vals[b + 12],
        maxAimStrain: vals[b + 13],
        meanAimStrain: vals[b + 14],
        maxSpeedStrain: vals[b + 15],
        meanSpeedStrain: vals[b + 16],
        speedNoteCount: vals[b + 17],
        readingDifficultNoteCount: vals[b + 18],
        aimDifficultSliderCount: vals[b + 19],
      });
    }
    return out;
  } finally {
    ex.blood_free(textPtr, Math.max(1, bytes.length));
    ex.blood_free(ratesPtr, rates.length * 8);
    ex.blood_free(outPtr, rates.length * nFields * 8);
  }
}

export async function rateBeatmap(
  osuText: string | Uint8Array,
  options?: { readonly clockRates?: readonly number[]; readonly lazer?: boolean; readonly hidden?: boolean },
): Promise<BloodRating[]> {
  const ex = await loadRosuBloodWasm();
  return rateBeatmapWithExports(ex, osuText, options);
}
