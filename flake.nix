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
      # The Rust original, which tests/test_rosu_parity.py compares the Blood port with.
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
      # Blood is not in nixpkgs. Releases before 1.0 may break the source, so bump this with care.
      blood = pkgs.stdenv.mkDerivation rec {
        pname = "blood";
        version = "0.0.19";
        src = pkgs.fetchurl {
          url = "https://github.com/anomalyco/blood/releases/download/v${version}/blood-${version}-linux-x86_64.tar.gz";
          sha256 = "1ed9c1a22f26a5de04901a0cd2ac4e5dc86fc74dc1151231d30cc01f88a1b9c8";
        };
        sourceRoot = ".";
        # The standard library only loads into the exact compiler file it was built with, so
        # patchelf is out. Run the untouched binary where its loader path exists instead.
        dontFixup = true;
        installPhase = ''
          runHook preInstall
          root=$(dirname "$(find . -name std-store -type d | head -n1)")
          mkdir -p "$out/libexec" "$out/bin"
          cp -a "$root" "$out/libexec/blood"
          cat > "$out/bin/blood" <<EOF
          #!${pkgs.runtimeShell}
          binds=()
          for dir in /*; do
            [ "\$dir" = /lib64 ] || binds+=(--dev-bind "\$dir" "\$dir")
          done
          exec ${pkgs.bubblewrap}/bin/bwrap "\''${binds[@]}" --ro-bind ${pkgs.glibc}/lib /lib64 \
            --chdir "\$PWD" -- $out/libexec/blood/blood "\$@"
          EOF
          chmod +x "$out/bin/blood"
          runHook postInstall
        '';
      };
      # Left alone, Blood picks an unwrapped clang, which does not know where libc is.
      bloodCC = "${pkgs.llvmPackages.stdenv.cc}/bin/clang";
      # The osu!standard part of rosu-pp, ported to Blood. The Python side loads it with ctypes.
      rosuBlood = pkgs.llvmPackages.stdenv.mkDerivation {
        name = "rosu-blood";
        src = pkgs.lib.fileset.toSource {
          root = ./rosu-pp/rosu-pp-blood;
          fileset = pkgs.lib.fileset.fileFilter (f: f.hasExt "blood") ./rosu-pp/rosu-pp-blood;
        };
        nativeBuildInputs = [ blood pkgs.llvmPackages.bintools ];
        # Do not require a CPU newer than the rest of the environment does.
        BLOOD_CPU = "generic";
        BLOOD_CC = bloodCC;
        buildPhase = ''
          runHook preBuild
          export HOME="$TMPDIR"
          blood build . --emit cdylib -o librosu_blood.so
          runHook postBuild
        '';
        doCheck = true;
        checkPhase = "blood test";
        installPhase = ''
          runHook preInstall
          install -D librosu_blood.so "$out/lib/librosu_blood.so"
          runHook postInstall
        '';
      };
      rosuBloodLib = "${rosuBlood}/lib/librosu_blood.so";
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
          export ROSU_BLOOD_LIB="''${ROSU_BLOOD_LIB:-${rosuBloodLib}}"
          # A checkout already on PYTHONPATH (the dev shell) wins over the packaged copy.
          export PYTHONPATH="''${PYTHONPATH:+$PYTHONPATH:}${src}:${muscriptor}"
          exec python -m mapperatorinator "$@"
        '';
      };
    in {
      packages.${system} = { default = launcher; inherit lazer blood; rosu-blood = rosuBlood; };
      devShells.${system}.default = pkgs.mkShell {
        packages = [ launcher lazer env pkgs.uv pkgs.ffmpeg_7 pkgs.openssl blood pkgs.lld ];
        LD_LIBRARY_PATH = libs;
        ROSU_BLOOD_LIB = rosuBloodLib;
        BLOOD_CC = bloodCC;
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
        ROSU_BLOOD_LIB = rosuBloodLib;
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
