{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  # rustup reads the same rust-toolchain.toml as CI.
  packages = with pkgs; [
    rustup pkg-config python313 uv maturin sqlite git nodejs
  ];
}
