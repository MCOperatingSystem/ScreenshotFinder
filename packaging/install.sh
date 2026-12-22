#!/usr/bin/bash
# Installs ScreenshotFinder into DESTDIR.  Usage: install.sh DESTDIR SOLVER_BINARY
set -euo pipefail
dest=$1
solver=$2
install -Dm755 "$solver" "$dest/usr/lib/screenshotfinder/screenshotfinder-solve"
# The graphics card helper is built next to the solver.
install -Dm755 "$(dirname -- "$solver")/screenshotfinder-gpu" "$dest/usr/lib/screenshotfinder/screenshotfinder-gpu"
for f in screenshotfinder/*.py; do
    install -Dm644 "$f" "$dest/usr/lib/screenshotfinder/$f"
done
install -Dm755 /dev/stdin "$dest/usr/bin/screenshotfinder" <<'SH'
#!/bin/sh
export PYTHONPATH=/usr/lib/screenshotfinder${PYTHONPATH:+:$PYTHONPATH}
exec python3 -m screenshotfinder "$@"
SH
install -Dm755 /dev/stdin "$dest/usr/bin/screenshotfinder-app" <<'SH'
#!/bin/sh
export PYTHONPATH=/usr/lib/screenshotfinder${PYTHONPATH:+:$PYTHONPATH}
exec python3 -m screenshotfinder.app "$@"
SH
install -Dm644 data/io.github.mcoperatingsystem.ScreenshotFinder.desktop \
    "$dest/usr/share/applications/io.github.mcoperatingsystem.ScreenshotFinder.desktop"
install -Dm644 LICENSE "$dest/usr/share/licenses/screenshotfinder/LICENSE"
install -Dm644 README.md "$dest/usr/share/doc/screenshotfinder/README.md"
