"""`mappu <command> [args...]`: one entry point for every tool in the package.

Hydra commands take overrides (``key=value``, ``-cn <config>``); the rest use argparse.
Run a command with ``--help`` for its options.
"""
import importlib
import sys

# name -> (module exposing main(), one-line description)
COMMANDS = {
    "generate": ("mappu.engine.pipeline", "Generate an osu!standard beatmap from audio with Mappu"),
    "v32": ("mappu.inference.pipeline", "Legacy V32 Whisper-style generator [hydra: audio_path=... difficulty=5]"),
    "train": ("mappu.training.train", "Supervised V32 training [hydra: -cn v32 | -cn lora_v32 ...]"),
    "test": ("mappu.training.test", "Evaluate a V32 checkpoint on a held-out split [hydra]"),
    "rl": ("mappu.rl.cli", "LoRA fine-tuning: index, features, train (SFT/GRPO), ablate, eval, pairs, rate, dpo"),
    "push": ("mappu.tools.push_to_hub", "Upload a trained V32 checkpoint to Hugging Face [hydra]"),
    "cuda-check": ("mappu.cli", "Print the GPU and test a CUDA matrix multiplication"),
}


def cuda_check():
    import shutil
    import torch
    from mappu import core as mappu_core
    from mappu.engine.pipeline import select_torch_device

    dev = select_torch_device("auto")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, selected device: {dev}", flush=True)
    print(f"mappu_core backend: {mappu_core.active_backend()}, ffmpeg: {shutil.which('ffmpeg') or 'missing'}", flush=True)
    if dev.type == "cuda":
        torch.cuda.init()
        print(torch.cuda.get_device_name())
    x = torch.ones((64, 64), device=dev)
    if abs((x @ x).sum().item() - 64 ** 3) > 1e-2:
        raise SystemExit(f"{dev.type.upper()} matrix multiplication failed")
    print(f"{dev.type.upper()} matrix multiplication passed")


def usage() -> str:
    width = max(map(len, COMMANDS))
    lines = ["usage: mappu <command> [args...]", "", "commands:"]
    lines += [f"  {name:<{width}}  {help_}" for name, (_, help_) in COMMANDS.items()]
    return "\n".join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return
    name = argv.pop(0)
    if name not in COMMANDS:
        raise SystemExit(f"Unknown command {name!r}\n\n{usage()}")
    if name == "cuda-check":
        return cuda_check()
    module, _ = COMMANDS[name]
    # Hydra and argparse read sys.argv, so present the sub-command as the program.
    sys.argv = [f"mappu {name}", *argv]
    return importlib.import_module(module).main()


if __name__ == "__main__":
    main()
