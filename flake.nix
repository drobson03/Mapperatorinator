{
  description = "Mapperatorinator for x86_64 Linux";
  inputs = {
    nixpkgs.url = "https://channels.nixos.org/nixpkgs-unstable/nixexprs.tar.zst";
    muscriptor = {
      url = "github:muscriptor/muscriptor/2d8f3289cd65b743fb2aee9ce78131214a744ca4";
      flake = false;
    };
    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };
  outputs = { nixpkgs, self, muscriptor, uv2nix, pyproject-nix, pyproject-build-systems, ... }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      python = pkgs.python311;
      workspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ./.; };
      cudaWheels = builtins.filter (pkgs.lib.hasPrefix "nvidia-")
        (map (p: p.name) (builtins.fromTOML (builtins.readFile ./uv.lock)).package);
      pythonSet = (pkgs.callPackage pyproject-nix.build.packages { inherit python; }).overrideScope
        (pkgs.lib.composeManyExtensions [
          pyproject-build-systems.overlays.wheel
          (workspace.mkPyprojectOverlay { sourcePreference = "wheel"; })
          (final: prev: {
            numba = prev.numba.overrideAttrs (old: {
              buildInputs = (old.buildInputs or []) ++ [ pkgs.tbb ];
            });
            # uv 0.13.13 can segfault unpacking Pygments on some hosts.
            pygments = prev.pygments.overrideAttrs (old: {
              nativeBuildInputs = old.nativeBuildInputs ++ [ final.hooks.pyprojectPypaInstallHook ];
              installPhase = "pyprojectPypaInstallPhase";
            });
          })
          # These wheels load shared libraries from sibling wheels at runtime.
          (final: prev: pkgs.lib.genAttrs (cudaWheels ++ [
            "pyqt5" "pyqt5-qt5" "pyqtwebengine" "pyqtwebengine-qt5"
            "torchcodec" "torchaudio" "torch" "triton" "cuda-bindings"
          ]) (name: prev.${name}.overrideAttrs { autoPatchelfIgnoreMissingDeps = [ "*" ]; }))
          (final: prev: pkgs.lib.genAttrs [ "slider" "antlr4-python3-runtime" "proxy-tools" ] (name:
            prev.${name}.overrideAttrs (old: {
              nativeBuildInputs = (old.nativeBuildInputs or []) ++ final.resolveBuildSystem { setuptools = []; };
            })))
        ]);
      env = pythonSet.mkVirtualEnv "mapperatorinator-env" workspace.deps.default;
      site = "${env}/${python.sitePackages}";
      cudaLibs = pkgs.lib.concatMapStringsSep ":" (dir: "${site}/nvidia/${dir}/lib") [
        "cublas" "cuda_cupti" "cuda_nvrtc" "cuda_runtime" "cudnn" "cufft" "cufile"
        "curand" "cusolver" "cusparse" "cusparselt" "nccl" "nvjitlink" "nvshmem" "nvtx"
      ];
      libs = "${cudaLibs}:/run/opengl-driver/lib:${site}/PyQt5/Qt5/lib:${site}/torch/lib:" + pkgs.lib.makeLibraryPath (with pkgs; [
        stdenv.cc.cc.lib zlib ffmpeg_7 libGL glib dbus nss nspr fontconfig
        libx11 libxcb libxext libxrender libxi libxfixes libxcomposite libxdamage
        libxrandr libxtst libxkbcommon libxkbfile libxshmfence libdrm mesa udev wayland
        xcbutilimage xcbutilkeysyms xcbutilrenderutil xcbutilwm xcbutilcursor
        freetype krb5 libpulseaudio alsa-lib libsndfile cups at-spi2-core pango cairo expat
      ]);
      lazer = pkgs.callPackage ./lazer { };
      launcher = pkgs.writeShellApplication {
        name = "mapperatorinator";
        runtimeInputs = [ lazer env pkgs.ffmpeg_7 pkgs.xdg-utils ];
        text = ''
          export LD_LIBRARY_PATH="${libs}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export PYTHONNOUSERSITE=1
          export PYTHONPATH="${muscriptor}''${PYTHONPATH:+:$PYTHONPATH}"
          export PYWEBVIEW_GUI=qt
          export MAPPER_FILE_PICKER=${pkgs.zenity}/bin/zenity
          if [[ "''${1:-}" == cuda-check ]]; then
            exec python - <<'PY'
          import torch
          print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
          torch.cuda.init()
          print(torch.cuda.get_device_name())
          x = torch.ones((64, 64), device="cuda")
          if (x @ x).sum().item() != 64 ** 3:
              raise SystemExit("CUDA matrix multiplication failed")
          print("CUDA matrix multiplication passed")
          PY
          fi
          root="''${XDG_CACHE_HOME:-$HOME/.cache}/mapperatorinator/${builtins.baseNameOf self.outPath}"
          mkdir -p "$root"
          if [[ ! -d "$root/app" ]]; then
            tmp=$(mktemp -d "$root/tmp.XXXXXXXX")
            cp -rT ${self.outPath} "$tmp"
            chmod -R u+w "$tmp"
            mv -Tn "$tmp" "$root/app"
          fi
          case "''${1:-}" in
            grpo) shift; exec python "$root/app/osuT5/train_grpo.py" "$@" ;;
            rlhf) shift; exec python "$root/app/osuT5/rlhf.py" "$@" ;;
            cli) shift; script=inference.py ;;
            mai-mod) shift; script=mai_mod.py ;;
            *) script=web-ui.py ;;
          esac
          cd "$root/app"
          exec python "./$script" "$@"
        '';
      };
    in {
      packages.${system} = { default = launcher; inherit lazer; };
      devShells.${system}.default = pkgs.mkShell {
        packages = [ launcher lazer env pkgs.uv pkgs.ffmpeg_7 ];
        LD_LIBRARY_PATH = libs;
        PYTHONPATH = "${muscriptor}";
        UV_NO_SYNC = "1";
        UV_PYTHON = python.interpreter;
        UV_PYTHON_DOWNLOADS = "never";
      };

      checks.${system}.smoke = pkgs.runCommand "mapperatorinator-smoke" {
        nativeBuildInputs = [ launcher env pkgs.ffmpeg_7 ];
        LD_LIBRARY_PATH = libs;
      } ''
        export HOME="$TMPDIR"
        python -c 'import torch; assert torch.version.cuda == "12.8"; assert torch.backends.cudnn.is_available(); print(torch.ones(2).sum())'
        python -c 'from pygments.lexers import PythonLexer; assert list(PythonLexer().get_tokens("x = 1"))'
        mapperatorinator cli --help > /dev/null
        mkdir "$TMPDIR/library"
        NODE_PATH=${lazer}/lib/node_modules ${pkgs.nodejs}/bin/node ${./lazer/fixture.cjs} "$TMPDIR/library"
        mapperatorinator grpo --lazer "$TMPDIR/library" --index-only | grep -F "1 osu!standard"
        python - <<'PY'
        from pathlib import Path
        import pandas as pd
        [index] = (Path.home() / ".cache/mapperatorinator/lazer").glob("*/metadata.parquet")
        row = pd.read_parquet(index).iloc[0]
        assert (row.Ranked, row.Id, row.UserId, row.DifficultyRating) == (1, 12, 35, 4.2)
        PY
        cd ${self.outPath}
        python -c 'import runpy, torchcodec, torchaudio; runpy.run_path("web-ui.py"); import webview.platforms.qt'
        QT_QPA_PLATFORM=offscreen python - <<'PY'
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtWebEngineWidgets import QWebEnginePage
        app = QApplication([])
        page = QWebEnginePage()
        PY
        (cd osuT5 && PYTHONPATH=${muscriptor} HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m unittest test_auxiliary test_grpo test_dpo test_difficulty_params test_rosu_metrics test_bs_roformer test_timing_merge test_breaks)
        touch "$out"
      '';
    };
}
