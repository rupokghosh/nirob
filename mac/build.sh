#!/bin/bash
# Builds "Nirob.app" in the tool's folder:  ./mac/build.sh
# The app remembers where this folder is, so build again after moving the folder.
# The app itself can be dragged anywhere, for example into Applications.
set -e
cd "$(dirname "$0")/.."
project="$(pwd)"
app="$project/Nirob.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
cp mac/Info.plist "$app/Contents/Info.plist"
go build -ldflags "-X 'main.project=$project'" -o "$app/Contents/MacOS/launcher" mac/launcher.go
codesign --force --sign - "$app"
echo "Built $app"
