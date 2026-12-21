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
      rosuPpPySrc = pkgs.lib.fileset.toSource {
        root = ./rosu-pp;
        fileset = pkgs.lib.fileset.unions [
          ./rosu-pp/rosu-pp/Cargo.toml
          ./rosu-pp/rosu-pp/src
          ./rosu-pp/rosu-pp-py/Cargo.toml
          ./rosu-pp/rosu-pp-py/Cargo.lock
          ./rosu-pp/rosu-pp-py/pyproject.toml
          ./rosu-pp/rosu-pp-py/README.md
          ./rosu-pp/rosu-pp-py/LICENSE
          ./rosu-pp/rosu-pp-py/rosu_pp_py.pyi
          ./rosu-pp/rosu-pp-py/src
        ];
      };
      rosuPpPyWheel = pkgs.stdenv.mkDerivation {
        name = "rosu_pp_py-4.0.2-cp311-cp311-linux_x86_64.whl";
        src = rosuPpPySrc;
        cargoRoot = "rosu-pp-py";
        cargoDeps = pkgs.rustPlatform.importCargoLock {
          lockFile = ./rosu-pp/rosu-pp-py/Cargo.lock;
        };
        nativeBuildInputs = [
          pkgs.rustPlatform.cargoSetupHook
          pkgs.cargo
          pkgs.rustc
          pkgs.maturin
          python
        ];
        buildPhase = ''
          runHook preBuild
          maturin build --offline --release --manifest-path rosu-pp-py/Cargo.toml --interpreter ${python.interpreter} --out wheels
          runHook postBuild
        '';
        installPhase = ''
          runHook preInstall
          cp wheels/rosu_pp_py-*.whl "$out"
          runHook postInstall
        '';
      };
      pythonSet = (pkgs.callPackage pyproject-nix.build.packages { inherit python; }).overrideScope
        (pkgs.lib.composeManyExtensions [
          pyproject-build-systems.overlays.wheel
          (workspace.mkPyprojectOverlay { sourcePreference = "wheel"; })
          (final: prev: {
            numba = prev.numba.overrideAttrs (old: {
              buildInputs = (old.buildInputs or []) ++ [ pkgs.tbb ];
            });
            rosu-pp-py = prev.rosu-pp-py.overrideAttrs {
              src = rosuPpPyWheel;
            };
          })
          # These wheels load shared libraries from sibling wheels at runtime.
          (final: prev: pkgs.lib.genAttrs (cudaWheels ++ [
            "torchcodec" "torchaudio" "torch" "triton" "cuda-bindings"
          ]) (name: prev.${name}.overrideAttrs { autoPatchelfIgnoreMissingDeps = [ "*" ]; }))
          (final: prev: pkgs.lib.genAttrs [ "slider" "antlr4-python3-runtime" ] (name:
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
      libs = "${cudaLibs}:/run/opengl-driver/lib:${site}/torch/lib:" + pkgs.lib.makeLibraryPath (with pkgs; [
        stdenv.cc.cc.lib zlib ffmpeg_7 libsndfile
      ]);
      lazer = pkgs.callPackage ./lazer { };
      # Only the package itself, so docs and Nix edits do not rebuild the launcher.
      src = pkgs.lib.fileset.toSource { root = ./.; fileset = ./mapperatorinator; };
      launcher = pkgs.writeShellApplication {
        name = "mapperatorinator";
        # torch.compile (and so flex_attention) builds kernels with a C compiler; CPU inductor hashes headers with openssl.
        runtimeInputs = [ lazer env pkgs.ffmpeg_7 pkgs.xdg-utils pkgs.stdenv.cc pkgs.openssl ];
        text = ''
          export LD_LIBRARY_PATH="${libs}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export PYTHONNOUSERSITE=1
          # A checkout already on PYTHONPATH (the dev shell) wins over the packaged copy.
          export PYTHONPATH="''${PYTHONPATH:+$PYTHONPATH:}${src}:${muscriptor}"
          exec python -m mapperatorinator "$@"
        '';
      };
    in {
      packages.${system} = { default = launcher; inherit lazer; };
      devShells.${system}.default = pkgs.mkShell {
        packages = [ launcher lazer env pkgs.uv pkgs.ffmpeg_7 pkgs.openssl ];
        LD_LIBRARY_PATH = libs;
        PYTHONPATH = "${muscriptor}";
        shellHook = ''
          export PYTHONPATH="$(git rev-parse --show-toplevel 2>/dev/null || pwd):$PYTHONPATH"
        '';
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
        mapperatorinator --help > /dev/null
        mapperatorinator generate --help > /dev/null
        mkdir "$TMPDIR/library"
        NODE_PATH=${lazer}/lib/node_modules ${pkgs.nodejs}/bin/node ${./lazer/fixture.cjs} "$TMPDIR/library"
        mapperatorinator rl index "$TMPDIR/library" | grep -F "1 osu!standard"
        python - <<'PY'
        from pathlib import Path
        import pandas as pd
        [index] = (Path.home() / ".cache/mapperatorinator/lazer").glob("*/metadata.parquet")
        row = pd.read_parquet(index).iloc[0]
        assert (row.Ranked, row.Id, row.UserId, row.DifficultyRating) == (1, 12, 35, 4.2)
        PY
        export PYTHONPATH=${src}:${muscriptor}
        python -c 'import torchcodec, torchaudio, librosa, mapperatorinator.inference.pipeline, mapperatorinator.training.train, mapperatorinator.rl.cli'
        HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m unittest discover -s ${./tests} -t ${./tests}
        touch "$out"
      '';
    };
}
