{
  description = "sm_61 Strata port — reproducible Nix build (engine 0.1.73, CUDA 12.9, sm_61)";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
      cuda = pkgs.cudaPackages_12_9;

      strata-sm61 = pkgs.gcc14Stdenv.mkDerivation {
        pname = "strata-sm61";
        version = "0.1.73";

        src = pkgs.fetchFromGitHub {
          owner = "Niko1221";
          repo = "Strata";
          rev = "781d7d55abe30e99eb9394a8601f68536cf99f6c";
          sha256 = "sha256-x8C99llXhHJWGsaHHqLq2vIS9qgweB/Kyl2i6CZ7l9w=";
        };

        patches = [
          ./sm61/patches/strata-sm61-port.patch
          ./sm61/patches/strata-iqtypes-sm61.patch
          ./sm61/patches/strata-usage-percent-fix.patch
          ./sm61/patches/strata-sm61-turbo-opt.patch
        ];

        nativeBuildInputs = [
          pkgs.cmake
          pkgs.ninja
          pkgs.python3
          pkgs.makeWrapper
        ];
        buildInputs = [ cuda.cudatoolkit cuda.libcublas ];

        configurePhase = ''
          cmake -S engine -B build -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_CUDA_ARCHITECTURES=61 \
            -DCMAKE_CUDA_COMPILER=${cuda.cudatoolkit}/bin/nvcc \
            -DSTRATA_ENABLE_CUDA=ON \
            -DSTRATA_EXPERIMENTAL_SM60=ON \
            -DSTRATA_GEOMETRY=q4_lite
        '';

        buildPhase = ''
          cmake --build build --target strata -j $NIX_BUILD_CORES
        '';

        installPhase = ''
          install -Dm755 build/strata $out/bin/strata
          # /run/opengl-driver/lib first: the toolkit's stub libcuda must not win
          # over the real driver library at runtime.
          wrapProgram $out/bin/strata \
            --prefix LD_LIBRARY_PATH : "/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath [ cuda.cudatoolkit cuda.libcublas ]}"
        '';

        meta = {
          description = "Strata inference engine, sm_61 (Pascal) port — Qwen4-35B-A3B";
          license = pkgs.lib.licenses.mit;
          platforms = [ "x86_64-linux" ];
          mainProgram = "strata";
        };
      };
    in {
      packages.${system} = {
        inherit strata-sm61;
        default = strata-sm61;
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pkgs.cmake
          pkgs.ninja
          pkgs.git
          pkgs.python3
          cuda.cudatoolkit
        ];
      };
    };
}
