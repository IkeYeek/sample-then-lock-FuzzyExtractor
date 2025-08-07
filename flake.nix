{
  description = "Fuzzy Extractor dev env, only numpy";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";  # for recent Python
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
        };

        pythonEnv = pkgs.python314.withPackages (ps: with ps; [
          numpy
          ipython  # optional, handy for REPL
        ]);
      in {
        devShells.default = pkgs.mkShell {
          packages = [ pythonEnv ];

          shellHook = ''
            echo "Python dev shell with NumPy ready."
            echo "Python: $(python --version)"
          '';
        };
      });
}
