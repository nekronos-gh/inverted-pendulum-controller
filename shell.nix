{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  nativeBuildInputs = with pkgs; [ pkg-config gcc uv python313 ];
  buildInputs = with pkgs; [ pango cairo fontconfig glib harfbuzz ffmpeg ];
}
