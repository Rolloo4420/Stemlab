#!/bin/bash
# Build check: open the installed app the way a double-click does, run a job in its window, screenshot, close it.
set -u
mkdir -p shots wt wt2
APP=/Applications/StemLab.app
running() { pgrep -f "$APP/Contents/MacOS/StemLab" | wc -l | tr -d ' '; }
waitfor() { for _ in $(seq 1 "$2"); do [ -f "$1" ] && return 0; sleep 2; done; echo "timed out waiting for $1"; return 1; }
show() {   # small copy of a screenshot into the log
  sips -Z 1200 -s format jpeg -s formatOptions 45 "$1" --out "$1.jpg" >/dev/null && { echo "-----BEGIN SCREENSHOT $2-----"; base64 -b 200 -i "$1.jpg"; echo "-----END SCREENSHOT-----"; }
}
fail=0

open -n "$APP" --args --windowtest "$PWD/wt"
waitfor wt/ready.json 450 || fail=1
cat wt/ready.json; echo
grep -q '"ok": true' wt/ready.json || fail=1
screencapture -x shots/mac-window.png && show shots/mac-window.png mac-window
echo "processes with the window open: $(running)"

# a second double-click must not start a second copy
before=$(running); open -n "$APP"; sleep 25
echo "processes after opening it again: $(running) (before: $before)"
[ "$(running)" -le "$before" ] || { echo "a second copy kept running"; fail=1; }

touch wt/go              # the app now closes its window
for _ in $(seq 1 30); do [ "$(running)" = 0 ] && break; sleep 2; done
echo "processes after closing the window: $(running)"
[ "$(running)" = 0 ] || { pgrep -fl "$APP"; fail=1; pkill -9 -f "$APP/Contents/MacOS/StemLab"; }

open -n "$APP" --args --windowtest "$PWD/wt2" --download
if waitfor wt2/ready.json 150; then
  cat wt2/ready.json; echo; sleep 6
  screencapture -x shots/mac-save-dialog.png && show shots/mac-save-dialog.png mac-save-dialog
else fail=1; fi
pkill -9 -f "$APP/Contents/MacOS/StemLab"
exit $fail
