{
  description = "Grad CLI and local server from the stable GitHub release";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

  outputs = { self, nixpkgs }:
    let
      release = builtins.fromJSON (builtins.readFile ./release.json);
    in {
      packages = builtins.mapAttrs (system: asset:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          inherit (release) version;
        in {
          default = pkgs.stdenvNoCC.mkDerivation {
            pname = "grad";
            inherit version;
            src = pkgs.fetchurl {
              url = "https://github.com/Gradiated/grad/releases/download/v${version}/${asset.name}";
              inherit (asset) sha256;
            };
            dontConfigure = true;
            dontBuild = true;
            # Keep the signed Darwin executables intact.
            dontFixup = true;
            installPhase = ''
              mkdir -p "$out/bin"
              cp grad grad-server "$out/bin/"
              ${pkgs.lib.optionalString (system == "aarch64-darwin") ''
                cp grad-mlx mlx.metallib "$out/bin/"
              ''}
              install -Dm644 LICENSE "$out/share/licenses/grad/LICENSE"
            '';
            meta.mainProgram = "grad";
          };
        }) release.assets;
    };
}
