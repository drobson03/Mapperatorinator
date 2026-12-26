/** Mappu Effect UI browser application (WebGPU / WASM ONNX + same-origin Blood rosu-pp WASM). */

import { Effect, Queue, Schema, Stream } from "effect";
import { Command, Component, UiSchema } from "effect/ui";
import { Canvas, Html, HtmlFiles, HtmlSubscription } from "effect/ui/html";
import {
  detectWebGpuSupport,
  generateBeatmapInWorker,
  type BrowserGenerateRequest,
} from "./engine/workerClient.ts";
import { autoDifficultyParams, OBJ_SLIDER } from "./engine/schema.ts";
import {
  DEFAULT_NEG_TAGS,
  DEFAULT_POS_TAGS,
  FEATURED_NEG_TAGS,
  FEATURED_POS_TAGS,
} from "./engine/tags.ts";
import { buildPlayfieldShapes, SCENE_H, SCENE_W } from "./playfield.ts";
import { runtimeStore } from "./store.ts";

const PrecisionSchema = Schema.Literals(["int8", "fp16"]);

const ResultSummarySchema = Schema.Struct({
  title: Schema.String,
  artist: Schema.String,
  version: Schema.String,
  oszFilename: Schema.String,
  osuFilename: Schema.String,
  durationMs: Schema.Number,
  stars: Schema.Number,
  aim: Schema.Number,
  speed: Schema.Number,
  reading: Schema.Number,
  pp: Schema.Number,
  maxCombo: Schema.Number,
  nObjects: Schema.Number,
  sliderPct: Schema.Number,
  bpm: Schema.Number,
  bestCandidate: Schema.Number,
  totalCandidates: Schema.Number,
  elapsedSec: Schema.Number,
  backend: Schema.String,
  circleSize: Schema.Number,
  approachRate: Schema.Number,
});

const ModelSchema = Schema.Struct({
  webGpuStatus: Schema.Literals(["checking", "available", "fallback"]),
  webGpuDetail: Schema.String,
  audioName: Schema.NullOr(Schema.String),
  audioSize: Schema.Number,
  refName: Schema.NullOr(Schema.String),
  dragActive: Schema.Boolean,

  precision: PrecisionSchema,
  targetSr: Schema.Number,
  circleSize: Schema.Number,
  candidates: Schema.Number,
  cfgScale: Schema.Number,
  posTags: Schema.Array(Schema.String),
  negTags: Schema.Array(Schema.String),

  mapperUserId: Schema.String,
  manualBpm: Schema.String,
  manualOffsetMs: Schema.String,
  titleOverride: Schema.String,
  artistOverride: Schema.String,
  seed: Schema.Number,

  generating: Schema.Boolean,
  progressLabel: Schema.String,
  progressFraction: Schema.Number,
  activeBackend: Schema.String,
  error: Schema.NullOr(Schema.String),

  result: Schema.NullOr(ResultSummarySchema),
  previewTimeMs: Schema.Number,
  previewPlaying: Schema.Boolean,
});

type Model = typeof ModelSchema.Type;
type ResultSummary = typeof ResultSummarySchema.Type;

const Message = UiSchema.TaggedEnum({
  DetectedWebGpu: { available: Schema.Boolean, detail: Schema.String },

  PickedAudio: { file: Schema.instanceOf(File) },
  PickedRef: { file: Schema.instanceOf(File) },
  ClearedRef: {},
  SetDragActive: { active: Schema.Boolean },

  SetPrecision: { precision: PrecisionSchema },
  SetTargetSr: { value: Schema.Number },
  SetCircleSize: { value: Schema.Number },
  SetCandidates: { value: Schema.Number },
  SetCfgScale: { value: Schema.Number },
  TogglePosTag: { tag: Schema.String },
  ToggleNegTag: { tag: Schema.String },
  ApplyPreset: { preset: Schema.Literals(["clean-flow", "jumps", "tech", "neutral"]) },

  SetMapperUserId: { value: Schema.String },
  SetManualBpm: { value: Schema.String },
  SetManualOffsetMs: { value: Schema.String },
  SetTitleOverride: { value: Schema.String },
  SetArtistOverride: { value: Schema.String },
  SetSeed: { value: Schema.Number },

  ClickedGenerate: {},
  ClickedCancel: {},
  GenProgress: { label: Schema.String, fraction: Schema.Number, backend: Schema.String },
  GenSucceeded: { summary: ResultSummarySchema },
  GenFailed: { error: Schema.String },

  TogglePlayPreview: {},
  SeekPreview: { timeMs: Schema.Number },
  StepPreview: { deltaMs: Schema.Number },
  TickPreview: {},

  DownloadOsz: {},
  DownloadOsu: {},
});

type Msg = typeof Message.Type;

const CheckWebGpu = Command.make("CheckWebGpu", {}, () =>
  Effect.promise(() => detectWebGpuSupport()).pipe(
    Effect.map(({ available, detail }) => Message.DetectedWebGpu({ available, detail })),
  ),
);

const StoreAudioFile = Command.make(
  "StoreAudioFile",
  { args: { file: Schema.instanceOf(File) } },
  ({ file }) =>
    Effect.sync(() => {
      runtimeStore.setAudioFile(file);
      return Component.noop;
    }),
);

const StoreRefFile = Command.make(
  "StoreRefFile",
  { args: { file: Schema.NullOr(Schema.instanceOf(File)) } },
  ({ file }) =>
    Effect.sync(() => {
      runtimeStore.setRefFile(file);
      return Component.noop;
    }),
);

const RunGenerate = Command.make(
  "RunGenerate",
  {
    args: {
      precision: PrecisionSchema,
      targetSr: Schema.Number,
      circleSize: Schema.Number,
      candidates: Schema.Number,
      cfgScale: Schema.Number,
      posTags: Schema.Array(Schema.String),
      negTags: Schema.Array(Schema.String),
      mapperUserId: Schema.String,
      manualBpm: Schema.String,
      manualOffsetMs: Schema.String,
      titleOverride: Schema.String,
      artistOverride: Schema.String,
      seed: Schema.Number,
    },
    stream: true,
    mode: "switch",
  },
  (args) =>
    Stream.callback<Msg>((queue) =>
      Effect.gen(function* () {
        const audioFile = runtimeStore.audioFile;
        if (!audioFile) {
          Queue.offerUnsafe(queue, Message.GenFailed({ error: "Select an audio file first." }));
          yield* Queue.end(queue);
          return;
        }

        const controller = new AbortController();
        yield* Effect.addFinalizer(() => Effect.sync(() => controller.abort()));

        const parsedBpm = Number.parseFloat(args.manualBpm);
        const parsedOffset = Number.parseFloat(args.manualOffsetMs);
        const opts: BrowserGenerateRequest = {
          audioFile,
          refFile: runtimeStore.refFile,
          precision: args.precision,
          targetSr: args.targetSr,
          circleSize: args.circleSize,
          candidates: args.candidates,
          cfgScale: args.cfgScale,
          temperature: 0.92,
          topP: 0.95,
          posTags: args.posTags,
          negTags: args.negTags,
          mapperUserId: args.mapperUserId,
          manualBpm: Number.isFinite(parsedBpm) && parsedBpm > 20 ? parsedBpm : null,
          manualOffsetMs: Number.isFinite(parsedOffset) ? parsedOffset : null,
          titleOverride: args.titleOverride,
          artistOverride: args.artistOverride,
          seed: args.seed,
        };

        void generateBeatmapInWorker(
          opts,
          (p) => {
            Queue.offerUnsafe(
              queue,
              Message.GenProgress({
                label: p.label,
                fraction: p.fraction,
                backend: p.backend ?? "",
              }),
            );
          },
          controller.signal,
        ).then(
          (res) => {
            runtimeStore.setResult(res);
            runtimeStore.stopAudio();
            const nSliders = res.events.filter((e) => e.objType === OBJ_SLIDER).length;
            const summary: ResultSummary = {
              title: res.title,
              artist: res.artist,
              version: res.version,
              oszFilename: res.oszFilename,
              osuFilename: res.osuFilename,
              durationMs: res.durationMs,
              stars: res.rating.stars,
              aim: res.rating.aim,
              speed: res.rating.speed,
              reading: res.rating.reading,
              pp: res.rating.pp,
              maxCombo: res.rating.maxCombo,
              nObjects: res.events.length,
              sliderPct: res.events.length > 0 ? (100 * nSliders) / res.events.length : 0,
              bpm: res.redlines.length > 0 ? 60000 / res.redlines[0][1] : 120,
              bestCandidate: res.bestCandidate,
              totalCandidates: res.totalCandidates,
              elapsedSec: res.elapsedSec,
              backend: res.backend,
              circleSize: res.circleSize,
              approachRate: res.approachRate,
            };
            Queue.offerUnsafe(queue, Message.GenSucceeded({ summary }));
            Effect.runFork(Queue.end(queue));
          },
          (err: unknown) => {
            if (err instanceof DOMException && err.name === "AbortError") {
              Effect.runFork(Queue.end(queue));
              return;
            }
            const msg = err instanceof Error ? err.message : String(err);
            Queue.offerUnsafe(queue, Message.GenFailed({ error: msg }));
            Effect.runFork(Queue.end(queue));
          },
        );
      }),
    ),
);

const ControlAudio = Command.make(
  "ControlAudio",
  {
    args: {
      action: Schema.Literals(["play", "pause", "seek"]),
      timeMs: Schema.Number,
    },
  },
  ({ action, timeMs }) =>
    Effect.sync(() => {
      if (action === "play") runtimeStore.playAudio(timeMs);
      else if (action === "pause") runtimeStore.pauseAudio();
      else runtimeStore.seekAudio(timeMs);
      return Component.noop;
    }),
);

const ExportFile = Command.make(
  "ExportFile",
  { args: { kind: Schema.Literals(["osz", "osu"]) } },
  ({ kind }) =>
    Effect.gen(function* () {
      const res = runtimeStore.result;
      if (!res) return Component.noop;
      if (kind === "osz") {
        const bytes = new Uint8Array(res.oszBytes);
        const file = new File([bytes], res.oszFilename, { type: "application/octet-stream" });
        yield* HtmlFiles.download(file);
      } else {
        const file = new File([res.osuText], res.osuFilename, { type: "text/plain;charset=utf-8" });
        yield* HtmlFiles.download(file);
      }
      return Component.noop;
    }),
);

function formatClock(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

function formatBytes(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} MB`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)} KB`;
  return `${n} B`;
}

function toggleList(list: readonly string[], item: string): string[] {
  return list.includes(item) ? list.filter((x) => x !== item) : [...list, item];
}

const initialModel: Model = {
  webGpuStatus: "checking",
  webGpuDetail: "",
  audioName: null,
  audioSize: 0,
  refName: null,
  dragActive: false,

  precision: "int8",
  targetSr: 5.5,
  circleSize: 4.0,
  candidates: 2,
  cfgScale: 1.4,
  posTags: [...DEFAULT_POS_TAGS],
  negTags: [...DEFAULT_NEG_TAGS],

  mapperUserId: "",
  manualBpm: "",
  manualOffsetMs: "",
  titleOverride: "",
  artistOverride: "",
  seed: 42,

  generating: false,
  progressLabel: "",
  progressFraction: 0,
  activeBackend: "",
  error: null,

  result: null,
  previewTimeMs: 0,
  previewPlaying: false,
};

export const App = Html.component({
  name: "MappuApp",
  model: ModelSchema,
  message: Message,
}).make({
  init: ($) => $.set(initialModel).run(CheckWebGpu.make()),

  update: {
    DetectedWebGpu: ($, { available, detail }) =>
      $.evolve({ webGpuStatus: available ? "available" : "fallback", webGpuDetail: detail }),

    PickedAudio: ($, { file }) =>
      $.evolve({
        audioName: file.name,
        audioSize: file.size,
        dragActive: false,
        error: null,
        previewPlaying: false,
        previewTimeMs: 0,
      }).run(StoreAudioFile.make({ file })),

    PickedRef: ($, { file }) =>
      $.evolve({ refName: file.name }).run(StoreRefFile.make({ file })),

    ClearedRef: ($) =>
      $.evolve({ refName: null }).run(StoreRefFile.make({ file: null })),

    SetDragActive: ($, { active }) => $.evolve({ dragActive: active }),

    SetPrecision: ($, { precision }) => $.evolve({ precision }),
    SetTargetSr: ($, { value }) => $.evolve({ targetSr: Math.round(value * 10) / 10 }),
    SetCircleSize: ($, { value }) => $.evolve({ circleSize: Math.round(value * 10) / 10 }),
    SetCandidates: ($, { value }) => $.evolve({ candidates: Math.max(1, Math.min(6, Math.round(value))) }),
    SetCfgScale: ($, { value }) => $.evolve({ cfgScale: Math.round(value * 20) / 20 }),

    TogglePosTag: ($, { tag }) =>
      $.evolve({
        posTags: toggleList($.model.posTags, tag),
        negTags: $.model.negTags.filter((x) => x !== tag),
      }),

    ToggleNegTag: ($, { tag }) =>
      $.evolve({
        negTags: toggleList($.model.negTags, tag),
        posTags: $.model.posTags.filter((x) => x !== tag),
      }),

    ApplyPreset: ($, { preset }) => {
      if (preset === "clean-flow") {
        return $.evolve({ posTags: [...DEFAULT_POS_TAGS], negTags: [...DEFAULT_NEG_TAGS], cfgScale: 1.4 });
      }
      if (preset === "jumps") {
        return $.evolve({
          posTags: ["style/clean", "skillset/jumps", "aim/sharp aim"],
          negTags: ["style/messy", "reading/overlaps"],
          cfgScale: 1.5,
        });
      }
      if (preset === "tech") {
        return $.evolve({
          posTags: ["skillset/tech", "sliders/complex sv", "aim/slider aim"],
          negTags: ["style/messy", "reading/overlaps"],
          cfgScale: 1.5,
        });
      }
      return $.evolve({ posTags: [], negTags: [], cfgScale: 1.0 });
    },

    SetMapperUserId: ($, { value }) => $.evolve({ mapperUserId: value }),
    SetManualBpm: ($, { value }) => $.evolve({ manualBpm: value }),
    SetManualOffsetMs: ($, { value }) => $.evolve({ manualOffsetMs: value }),
    SetTitleOverride: ($, { value }) => $.evolve({ titleOverride: value }),
    SetArtistOverride: ($, { value }) => $.evolve({ artistOverride: value }),
    SetSeed: ($, { value }) => $.evolve({ seed: Number.isFinite(value) ? Math.round(value) : 42 }),

    ClickedGenerate: ($) => {
      if (!$.model.audioName) {
        return $.evolve({ error: "Choose an audio file (.mp3, .ogg, .flac, .wav) first." });
      }
      return $.evolve({
        generating: true,
        progressLabel: "Preparing browser inference...",
        progressFraction: 0.01,
        error: null,
        previewPlaying: false,
      }).run(
        ControlAudio.make({ action: "pause", timeMs: 0 }),
        RunGenerate.make({
          precision: $.model.precision,
          targetSr: $.model.targetSr,
          circleSize: $.model.circleSize,
          candidates: $.model.candidates,
          cfgScale: $.model.cfgScale,
          posTags: [...$.model.posTags],
          negTags: [...$.model.negTags],
          mapperUserId: $.model.mapperUserId,
          manualBpm: $.model.manualBpm,
          manualOffsetMs: $.model.manualOffsetMs,
          titleOverride: $.model.titleOverride,
          artistOverride: $.model.artistOverride,
          seed: $.model.seed,
        }),
      );
    },

    ClickedCancel: ($) =>
      $.evolve({
        generating: false,
        progressLabel: "Cancelled",
        progressFraction: 0,
      }).run(Command.interrupt(RunGenerate)),

    GenProgress: ($, { label, fraction, backend }) =>
      $.evolve({
        progressLabel: label,
        progressFraction: fraction,
        activeBackend: backend || $.model.activeBackend,
      }),

    GenSucceeded: ($, { summary }) =>
      $.evolve({
        generating: false,
        progressLabel: `Done in ${summary.elapsedSec.toFixed(1)}s`,
        progressFraction: 1,
        activeBackend: summary.backend,
        result: summary,
        previewTimeMs: 0,
        previewPlaying: false,
        error: null,
      }),

    GenFailed: ($, { error }) =>
      $.evolve({
        generating: false,
        progressLabel: "",
        progressFraction: 0,
        error,
      }),

    TogglePlayPreview: ($) => {
      if (!$.model.result) return $.model;
      const nextPlaying = !$.model.previewPlaying;
      const startMs =
        nextPlaying && $.model.previewTimeMs >= $.model.result.durationMs - 200
          ? 0
          : $.model.previewTimeMs;
      return $.evolve({
        previewPlaying: nextPlaying,
        previewTimeMs: startMs,
      }).run(ControlAudio.make({ action: nextPlaying ? "play" : "pause", timeMs: startMs }));
    },

    SeekPreview: ($, { timeMs }) =>
      $.evolve({ previewTimeMs: Math.max(0, timeMs) }).run(
        ControlAudio.make({ action: "seek", timeMs: Math.max(0, timeMs) }),
      ),

    StepPreview: ($, { deltaMs }) => {
      const dur = $.model.result?.durationMs ?? 0;
      const next = Math.max(0, Math.min(dur, $.model.previewTimeMs + deltaMs));
      return $.evolve({ previewTimeMs: next }).run(
        ControlAudio.make({ action: "seek", timeMs: next }),
      );
    },

    TickPreview: ($) => {
      if (!$.model.previewPlaying || !$.model.result) return $.model;
      const nowMs = runtimeStore.getAudioTimeMs();
      if (runtimeStore.isAudioEnded() || nowMs >= $.model.result.durationMs) {
        return $.evolve({ previewPlaying: false, previewTimeMs: $.model.result.durationMs });
      }
      return $.evolve({ previewTimeMs: nowMs });
    },

    DownloadOsz: ($) => $.run(ExportFile.make({ kind: "osz" })),
    DownloadOsu: ($) => $.run(ExportFile.make({ kind: "osu" })),
  },

  subscriptions: ({ model }) => [
    model.previewPlaying && HtmlSubscription.onAnimationFrame(() => Message.TickPreview()),
  ],

  view: (h, model) => {
    const autoDiff = autoDifficultyParams(model.targetSr);
    const liveResult = runtimeStore.result;
    const shapes = buildPlayfieldShapes(
      liveResult ? liveResult.events : [],
      model.previewTimeMs,
      model.result ? model.result.circleSize : model.circleSize,
      model.result ? model.result.approachRate : autoDiff.approachRate,
    );

    const gpuBadgeClass =
      model.webGpuStatus === "available"
        ? "badge ok"
        : model.webGpuStatus === "fallback"
          ? "badge warn"
          : "badge";
    const gpuBadgeText =
      model.webGpuStatus === "available"
        ? "WebGPU Ready"
        : model.webGpuStatus === "fallback"
          ? "WASM CPU Fallback"
          : "Checking GPU...";

    return h.div.class("page").children(
      // Header
      h.header.class("topbar").children(
        h.div.class("brand").children(
          h.div.class("logo-mark").children("M"),
          h.div.children(
            h.h1.children("Mappu"),
            h.p.children("Browser-native osu!standard beatmap generator · 100% client-side"),
          ),
        ),
        h.div.class("topbar-meta").children(
          h.span.class(gpuBadgeClass).attr("title", model.webGpuDetail).children(gpuBadgeText),
          h.span.class("badge").children("Mappu Core WASM"),
          h.a
            .class("badge")
            .attrs({ href: "https://github.com/drobson03/mappu", target: "_blank", rel: "noreferrer" })
            .children("GitHub"),
          h.a
            .class("badge")
            .attrs({ href: "https://huggingface.co/drobson03/mappu", target: "_blank", rel: "noreferrer" })
            .children("Model Weights"),
        ),
      ),

      // AI disclosure + privacy banner
      h.div.class("notice").children(
        h.span.children(
          "Your audio never leaves your device — ONNX weights download once from Hugging Face and cache locally in your browser.",
        ),
        h.span.children("AI-generated beatmaps are unranked."),
      ),

      // Main 2-column grid
      h.div.class("grid").children(
        // LEFT COLUMN: Controls
        h.div.class("stack").children(
          // Audio & Reference Card
          h.section.class("card").children(
            h.h2.class("card-title").children("1. Audio Track"),
            h.label
              .class(
                `dropzone${model.dragActive ? " active" : ""}${model.audioName ? " loaded" : ""}`,
              )
              .dropTarget({ accepts: ["Files"], dropEffect: "copy" })
              .on("dragenter", Message.SetDragActive({ active: true }))
              .on("dragleave", Message.SetDragActive({ active: false }))
              .on("drop", ({ files }) => {
                const audio = files.find((f) => /\.(mp3|ogg|flac|wav|m4a|opus|aac)$/i.test(f.name) || f.type.startsWith("audio/"));
                const ref = files.find((f) => /\.(osu|osz)$/i.test(f.name));
                if (audio) return Message.PickedAudio({ file: audio });
                if (ref) return Message.PickedRef({ file: ref });
                return Message.SetDragActive({ active: false });
              })
              .children(
                h.input
                  .class("sr-only")
                  .attrs({ type: "file", accept: "audio/*,.mp3,.ogg,.flac,.wav,.m4a,.opus" })
                  .value("")
                  .on("change", ({ files }) =>
                    files[0] ? Message.PickedAudio({ file: files[0] }) : undefined,
                  ),
                h.div
                  .class("dropzone-main")
                  .children(model.audioName ? model.audioName : "Drop an audio file or click to browse"),
                h.div.class("dropzone-sub").children(
                  model.audioName
                    ? `${formatBytes(model.audioSize)} · Click or drop to replace`
                    : "MP3, OGG, FLAC, WAV, M4A · Decoded locally via Web Audio API",
                ),
              ),

            h.div.class("ref-row").children(
              h.span.children(
                model.refName
                  ? `Timing ref: ${model.refName}`
                  : "Optional: attach a .osu / .osz for exact multi-BPM timing",
              ),
              model.refName
                ? h.button
                    .class("btn btn-sm")
                    .attr("type", "button")
                    .on("click", Message.ClearedRef())
                    .children("Clear")
                : h.label.class("btn btn-sm").children(
                    "Ref .osu/.osz",
                    h.input
                      .class("sr-only")
                      .attrs({ type: "file", accept: ".osu,.osz" })
                      .value("")
                      .on("change", ({ files }) =>
                        files[0] ? Message.PickedRef({ file: files[0] }) : undefined,
                      ),
                  ),
            ),
          ),

          // Difficulty & Model Settings Card
          h.section.class("card").children(
            h.h2.class("card-title").children("2. Difficulty & Engine"),

            h.div.class("field").children(
              h.div.class("field-head").children(
                h.span.children("Target Star Rating"),
                h.span.class("field-val").children(`${model.targetSr.toFixed(1)}★`),
              ),
              h.input
                .attrs({ type: "range", min: "2.5", max: "8.5", step: "0.1" })
                .value(String(model.targetSr))
                .on("input", ({ value }) => Message.SetTargetSr({ value: Number.parseFloat(value) })),
              h.div.class("field-hint").children(
                `Auto-scaled: AR ${autoDiff.approachRate.toFixed(1)} · OD ${autoDiff.overallDifficulty.toFixed(1)} · HP ${autoDiff.hpDrainRate.toFixed(1)} · SM ${autoDiff.sliderMultiplier.toFixed(2)}`,
              ),
            ),

            h.div.class("two-col").children(
              h.div.class("field").children(
                h.div.class("field-head").children(
                  h.span.children("Circle Size"),
                  h.span.class("field-val").children(`CS ${model.circleSize.toFixed(1)}`),
                ),
                h.input
                  .attrs({ type: "range", min: "2.0", max: "6.0", step: "0.1" })
                  .value(String(model.circleSize))
                  .on("input", ({ value }) => Message.SetCircleSize({ value: Number.parseFloat(value) })),
              ),
              h.div.class("field").children(
                h.div.class("field-head").children(
                  h.span.children("Candidates"),
                  h.span.class("field-val").children(`Bo${model.candidates}`),
                ),
                h.input
                  .attrs({ type: "range", min: "1", max: "6", step: "1" })
                  .value(String(model.candidates))
                  .on("input", ({ value }) => Message.SetCandidates({ value: Number.parseInt(value, 10) })),
              ),
            ),

            h.div.class("field").children(
              h.div.class("field-head").children(
                h.span.children("Model Precision"),
                h.span.class("field-hint").children("Cached in browser after first download"),
              ),
              h.div.class("segmented").children(
                h.button
                  .class(`seg-btn${model.precision === "int8" ? " active" : ""}`)
                  .attr("type", "button")
                  .on("click", Message.SetPrecision({ precision: "int8" }))
                  .children("INT8 · 132 MB (Recommended)"),
                h.button
                  .class(`seg-btn${model.precision === "fp16" ? " active" : ""}`)
                  .attr("type", "button")
                  .on("click", Message.SetPrecision({ precision: "fp16" }))
                  .children("FP16 · 260 MB (Highest)"),
              ),
            ),

            h.div.class("field").children(
              h.div.class("field-head").children(
                h.span.children("Style Guidance (CFG)"),
                h.span.class("field-val").children(`${model.cfgScale.toFixed(2)}×`),
              ),
              h.input
                .attrs({ type: "range", min: "1.0", max: "2.0", step: "0.05" })
                .value(String(model.cfgScale))
                .on("input", ({ value }) => Message.SetCfgScale({ value: Number.parseFloat(value) })),
            ),
          ),

          // Style Tags & Advanced Card
          h.section.class("card").children(
            h.h2.class("card-title").children("3. Style Tags"),

            h.div.class("preset-row").children(
              h.button
                .class("btn btn-sm")
                .attr("type", "button")
                .on("click", Message.ApplyPreset({ preset: "clean-flow" }))
                .children("Clean + Flow"),
              h.button
                .class("btn btn-sm")
                .attr("type", "button")
                .on("click", Message.ApplyPreset({ preset: "jumps" }))
                .children("Jump Aim"),
              h.button
                .class("btn btn-sm")
                .attr("type", "button")
                .on("click", Message.ApplyPreset({ preset: "tech" }))
                .children("Tech / SV"),
              h.button
                .class("btn btn-sm")
                .attr("type", "button")
                .on("click", Message.ApplyPreset({ preset: "neutral" }))
                .children("Neutral"),
            ),

            h.div.class("field").children(
              h.div.class("field-hint").children("Positive tags (steer toward)"),
              h.div.class("pill-grid").children(
                ...FEATURED_POS_TAGS.map((tag) =>
                  h.button
                    .class(`pill${model.posTags.includes(tag) ? " pos-on" : ""}`)
                    .attr("type", "button")
                    .on("click", Message.TogglePosTag({ tag }))
                    .children(tag.replace(/^[^/]+\//, "")),
                ),
              ),
            ),

            h.div.class("field").children(
              h.div.class("field-hint").children("Negative tags (steer away from)"),
              h.div.class("pill-grid").children(
                ...FEATURED_NEG_TAGS.map((tag) =>
                  h.button
                    .class(`pill${model.negTags.includes(tag) ? " neg-on" : ""}`)
                    .attr("type", "button")
                    .on("click", Message.ToggleNegTag({ tag }))
                    .children(tag.replace(/^[^/]+\//, "")),
                ),
              ),
            ),

            h.details.class("advanced").children(
              h.summary.children("Advanced (Mapper ID, Manual BPM, Metadata, Seed)"),
              h.div.class("two-col").children(
                h.div.class("field").children(
                  h.div.class("field-hint").children("Mapper User ID (optional)"),
                  h.input
                    .attrs({ type: "text", placeholder: "e.g. 123456" })
                    .value(model.mapperUserId)
                    .on("input", ({ value }) => Message.SetMapperUserId({ value })),
                ),
                h.div.class("field").children(
                  h.div.class("field-hint").children("Seed"),
                  h.input
                    .attrs({ type: "number", step: "1" })
                    .value(String(model.seed))
                    .on("input", ({ value }) => Message.SetSeed({ value: Number.parseInt(value || "42", 10) })),
                ),
              ),
              h.div.class("two-col").children(
                h.div.class("field").children(
                  h.div.class("field-hint").children("Manual BPM (blank = auto)"),
                  h.input
                    .attrs({ type: "text", placeholder: "auto" })
                    .value(model.manualBpm)
                    .on("input", ({ value }) => Message.SetManualBpm({ value })),
                ),
                h.div.class("field").children(
                  h.div.class("field-hint").children("Offset ms (blank = auto)"),
                  h.input
                    .attrs({ type: "text", placeholder: "auto" })
                    .value(model.manualOffsetMs)
                    .on("input", ({ value }) => Message.SetManualOffsetMs({ value })),
                ),
              ),
              h.div.class("two-col").children(
                h.div.class("field").children(
                  h.div.class("field-hint").children("Artist override"),
                  h.input
                    .attrs({ type: "text", placeholder: "from filename" })
                    .value(model.artistOverride)
                    .on("input", ({ value }) => Message.SetArtistOverride({ value })),
                ),
                h.div.class("field").children(
                  h.div.class("field-hint").children("Title override"),
                  h.input
                    .attrs({ type: "text", placeholder: "from filename" })
                    .value(model.titleOverride)
                    .on("input", ({ value }) => Message.SetTitleOverride({ value })),
                ),
              ),
            ),
          ),

          // Primary Generate / Cancel Action Card
          h.section.class("card").children(
            model.generating
              ? h.button
                  .class("btn btn-danger")
                  .attr("type", "button")
                  .on("click", Message.ClickedCancel())
                  .children("Cancel Generation")
              : h.button
                  .class("btn btn-primary")
                  .attr("type", "button")
                  .prop("disabled", !model.audioName)
                  .on("click", Message.ClickedGenerate())
                  .children(
                    model.result ? "Regenerate Beatmap" : "Generate Beatmap in Browser",
                  ),

            (model.generating || model.progressFraction > 0) &&
              h.div.class("progress-box").children(
                h.div.class("progress-track").children(
                  h.div
                    .class("progress-fill")
                    .style({ width: `${Math.round(Math.max(0, Math.min(1, model.progressFraction)) * 100)}%` }),
                ),
                h.div.class("progress-label").children(
                  h.span.children(model.progressLabel),
                  h.span.children(
                    `${Math.round(model.progressFraction * 100)}%${model.activeBackend ? ` · ${model.activeBackend}` : ""}`,
                  ),
                ),
              ),

            model.error && h.div.class("error-box").children(model.error),
          ),
        ),

        // RIGHT COLUMN: Live Playfield Canvas + Blood rosu-pp Audit + Downloads
        h.div.class("stack").children(
          h.section.class("card").children(
            h.h2.class("card-title").children(
              h.span.children(
                model.result
                  ? `${model.result.artist} - ${model.result.title} [${model.result.version}]`
                  : "Playfield Preview",
              ),
              model.result &&
                h.span
                  .class("badge ok")
                  .children(`Bo${model.result.totalCandidates} #${model.result.bestCandidate} · ${model.result.elapsedSec.toFixed(1)}s`),
            ),

            h.div.class("canvas-frame").children(
              Canvas.view(h, {
                width: SCENE_W,
                height: SCENE_H,
                pixelRatio: "auto",
                shapes,
              })
                .style({ width: "100%", height: "auto", display: "block" })
                .children("osu!standard beatmap preview canvas"),
            ),

            model.result &&
              h.div.class("transport").children(
                h.button
                  .class("btn btn-sm")
                  .attr("type", "button")
                  .on("click", Message.TogglePlayPreview())
                  .children(model.previewPlaying ? "Pause" : "Play"),
                h.button
                  .class("btn btn-sm")
                  .attr("type", "button")
                  .on("click", Message.StepPreview({ deltaMs: -5000 }))
                  .children("-5s"),
                h.button
                  .class("btn btn-sm")
                  .attr("type", "button")
                  .on("click", Message.StepPreview({ deltaMs: 5000 }))
                  .children("+5s"),
                h.input
                  .attrs({
                    type: "range",
                    min: "0",
                    max: String(Math.max(1000, Math.round(model.result.durationMs))),
                    step: "25",
                  })
                  .value(String(Math.round(model.previewTimeMs)))
                  .on("input", ({ value }) =>
                    Message.SeekPreview({ timeMs: Number.parseFloat(value) }),
                  ),
                h.span.class("transport-time").children(
                  `${formatClock(model.previewTimeMs)} / ${formatClock(model.result.durationMs)}`,
                ),
              ),

            model.result &&
              h.div.class("metrics-grid").children(
                h.div.class("metric").children(
                  h.div.class("metric-k").children("Stars (Blood)"),
                  h.div.class("metric-v accent").children(`${model.result.stars.toFixed(2)}★`),
                ),
                h.div.class("metric").children(
                  h.div.class("metric-k").children("Aim / Speed"),
                  h.div.class("metric-v").children(`${model.result.aim.toFixed(2)} / ${model.result.speed.toFixed(2)}`),
                ),
                h.div.class("metric").children(
                  h.div.class("metric-k").children("SS PP"),
                  h.div.class("metric-v").children(`${Math.round(model.result.pp)} pp`),
                ),
                h.div.class("metric").children(
                  h.div.class("metric-k").children("Objects"),
                  h.div.class("metric-v").children(`${model.result.nObjects}`),
                ),
                h.div.class("metric").children(
                  h.div.class("metric-k").children("Sliders"),
                  h.div.class("metric-v").children(`${model.result.sliderPct.toFixed(0)}%`),
                ),
                h.div.class("metric").children(
                  h.div.class("metric-k").children("Max Combo"),
                  h.div.class("metric-v").children(`${model.result.maxCombo}x`),
                ),
                h.div.class("metric").children(
                  h.div.class("metric-k").children("Reading"),
                  h.div.class("metric-v").children(`${model.result.reading.toFixed(2)}`),
                ),
                h.div.class("metric").children(
                  h.div.class("metric-k").children("BPM"),
                  h.div.class("metric-v").children(`${model.result.bpm.toFixed(1)}`),
                ),
              ),

            model.result &&
              h.div.class("actions-row").children(
                h.button
                  .class("btn btn-primary")
                  .attr("type", "button")
                  .on("click", Message.DownloadOsz())
                  .children("Download .osz (Ready for osu!)"),
                h.button
                  .class("btn")
                  .attr("type", "button")
                  .on("click", Message.DownloadOsu())
                  .children("Download .osu"),
              ),
          ),

          // Architecture / How It Works Card
          h.section.class("card").children(
            h.h2.class("card-title").children("Client-Side Pipeline"),
            h.div.class("pipeline-steps").children(
              h.div.class("step-box").children(
                h.div.class("step-num").children("Stage 0 · DSP"),
                h.div.class("step-title").children("Stereo HPSS + Beat Grid"),
                h.p.class("step-desc").children(
                  "Web Audio API decodes your song into 22 kHz stereo, extracts harmonic/percussive Mel + onset flux features, and detects BPM & downbeat phase.",
                ),
              ),
              h.div.class("step-box").children(
                h.div.class("step-num").children("Stage 1 · ONNX"),
                h.div.class("step-title").children("WebGPU / WASM Transformer"),
                h.p.class("step-desc").children(
                  "4-graph KV-cached ONNX inference (encoder, AdaLN cond, outer + micro steps) with polar-flow physics masks and 79 community style tags.",
                ),
              ),
              h.div.class("step-box").children(
                h.div.class("step-num").children("Stage 2 · Mappu Core WASM"),
                h.div.class("step-title").children("Exact rosu-pp & Physics"),
                h.p.class("step-desc").children(
                  "A 203 KB zero-import Blood WebAssembly core (`mappu_core.wasm`) drives physics masks, slider geometry, and exact rosu-pp Best-of-K selection in a Web Worker.",
                ),
              ),
              h.div.class("step-box").children(
                h.div.class("step-num").children("Stage 3 · Export"),
                h.div.class("step-title").children("Instant .osz Packaging"),
                h.p.class("step-desc").children(
                  "Validates zero slider overlaps across redlines, inserts break periods, bundles your audio into a playable .osz archive, and previews live on Canvas.",
                ),
              ),
            ),
          ),
        ),
      ),
    );
  },
});
