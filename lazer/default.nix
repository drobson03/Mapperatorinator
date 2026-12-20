{ buildNpmPackage, importNpmLock, fetchurl, autoPatchelfHook, stdenv, nodejs }:
let
  binding = fetchurl {
    url = "https://static.realm.io/realm-js-prebuilds/20.2.0/realm-v20.2.0-napi-v6-linux-x64.tar.gz";
    hash = "sha256-6AhxyQj5ZsbnY85Xv0zLl45OhgczcvzeMg5j6D9SaTg=";
  };
in buildNpmPackage {
  meta.mainProgram = "lazer-index";
  pname = "mapperatorinator-lazer";
  version = "1.0.0";
  src = ./.;
  npmDeps = importNpmLock { npmRoot = ./.; };
  npmConfigHook = importNpmLock.npmConfigHook;
  npmFlags = [ "--ignore-scripts" ];
  dontNpmBuild = true;
  nativeBuildInputs = [ autoPatchelfHook ];
  buildInputs = [ stdenv.cc.cc.lib ];
  installPhase = ''
    mkdir -p "$out/bin" "$out/lib"
    rm -rf node_modules/realm/{prebuilds,binding,vendor}
    tar xf ${binding} -C node_modules/realm
    cp -r node_modules index.cjs "$out/lib/"
    makeWrapper ${nodejs}/bin/node "$out/bin/lazer-index" --add-flags "$out/lib/index.cjs"
  '';
}
