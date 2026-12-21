"""`mapperatorinator <command> [args...]`: one entry point for every tool in the package.

Hydra commands take overrides (``key=value``, ``-cn <config>``); the rest use argparse.
Run a command with ``--help`` for its options.
"""
import importlib
import sys

# name -> (module exposing main(), one-line description)
COMMANDS = {
    "generate": ("mapperatorinator.inference.pipeline", "Generate a beatmap from audio [hydra: audio_path=... difficulty=5]"),
    "train": ("mapperatorinator.training.train", "Supervised training [hydra: -cn v32 | -cn lora_v32 ...]"),
    "test": ("mapperatorinator.training.test", "Evaluate a checkpoint on a held-out split [hydra]"),
    "rl": ("mapperatorinator.rl.cli", "LoRA fine-tuning: index, features, train (SFT/GRPO), ablate, eval, pairs, rate, dpo"),
    "push": ("mapperatorinator.tools.push_to_hub", "Upload a trained checkpoint to Hugging Face [hydra]"),
    "cuda-check": ("mapperatorinator.cli", "Print the GPU and test a CUDA matrix multiplication"),
}


def cuda_check():
    import torch

    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
    torch.cuda.init()
    print(torch.cuda.get_device_name())
    x = torch.ones((64, 64), device="cuda")
    if (x @ x).sum().item() != 64 ** 3:
        raise SystemExit("CUDA matrix multiplication failed")
    print("CUDA matrix multiplication passed")


def usage() -> str:
    width = max(map(len, COMMANDS))
    lines = ["usage: mapperatorinator <command> [args...]", "", "commands:"]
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
    sys.argv = [f"mapperatorinator {name}", *argv]
    return importlib.import_module(module).main()


if __name__ == "__main__":
    main()
