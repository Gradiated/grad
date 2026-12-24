#!/bin/bash
# Called from the repository root. Xcode compiles the Metal shaders as well.
set -euo pipefail
out="$PWD/target/grad-mlx"
mkdir -p "$out"
cd cli/mlx
xcodebuild build -onlyUsePackageVersionsFromResolvedFile -scheme GradMLX -configuration Release -destination 'platform=macOS,arch=arm64' \
    -derivedDataPath "$out" CODE_SIGNING_ALLOWED=NO >"$out.log" 2>&1 || {
    grep -i 'error:' "$out.log" | tail -20
    tail -25 "$out.log"
    exit 1
}
products="$out/Build/Products/Release"
cp "$products/GradMLX" "$out/grad-mlx"
lib=$(find -L "$products" -name default.metallib -print -quit)
test -s "$lib"
cp "$lib" "$out/mlx.metallib"
