#!/usr/bin/env bash
# Install the pinned Linux build for CI and the development container.
set -euo pipefail
version=0.23.6
case "$(uname -m)" in
  x86_64) digest=8f5132b3522412d04e395e0b25f6d68613ad272a873e54a2b3ebf664873024a4 ;;
  aarch64) digest=266448fffbf7c7004ca399d0e76dd699541771096d8a42aede98cebe2a029d02 ;;
  *) echo "Unsupported architecture" >&2; exit 1 ;;
esac
test "$(uname -s)" = Linux || { echo "Use your system package manager on non-Linux hosts" >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
file="zola-v${version}-$(uname -m)-unknown-linux-gnu.tar.gz"
curl --fail --location --silent --show-error --retry 3 "https://github.com/getzola/zola/releases/download/v$version/$file" -o "$tmp/zola.tar.gz"
echo "$digest  $tmp/zola.tar.gz" | sha256sum --check
tar -xzf "$tmp/zola.tar.gz" -C "$tmp" zola
install -Dm755 "$tmp/zola" "${1:-$HOME/.local/bin}/zola"
