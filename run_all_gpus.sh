#!/usr/bin/env bash
# Runs run_test.py on each Colab GPU tier via google-colab-cli, archives to Drive, pushes to GitHub, cleans up.
# Usage:  ./run_all_gpus.sh            (all tiers)      ./run_all_gpus.sh L4 A100   (chosen tiers only)
set -uo pipefail

COLAB_BIN="${COLAB_BIN:-$HOME/colab-cli-venv/bin/colab}"
REPO_URL="https://github.com/waqasrasul/salt-finger-sim-test.git"
REPO_DIR="${REPO_DIR:-$HOME/salt-finger-sim-test}"
if [ "$#" -gt 0 ]; then TIERS=("$@"); else TIERS=("L4" "G4" "A100" "T4"); fi
FAILED=()

# local clone used only to commit the results (kept free of large files)
[ -d "$REPO_DIR/.git" ] || git clone "$REPO_URL" "$REPO_DIR"

create_session_with_retry() {
  local session="$1" gpu="$2" attempt=1 max_attempts=12 wait=15
  "$COLAB_BIN" --auth adc stop -s "$session" >/dev/null 2>&1 || true
  while [ "$attempt" -le "$max_attempts" ]; do
    echo "[$gpu] Allocating session '$session' (attempt $attempt/$max_attempts)..."
    if "$COLAB_BIN" --auth adc new -s "$session" --gpu "$gpu"; then return 0; fi
    echo "[$gpu] Allocation failed (503 / quota); waiting ${wait}s..."
    sleep "$wait"
    wait=$(( wait < 120 ? wait * 2 : 120 ))            # back off: 15, 30, 60, 120, 120 ...
    attempt=$((attempt + 1))
  done
  echo "[$gpu] Could not allocate '$session' after $max_attempts attempts." >&2
  return 1
}

run_tier() {
  local tier="$1" session="salt-${1,,}"
  local mp4="assets/salt_finger_${tier}.mp4" meta="assets/simulation_meta_${tier}.json"
  echo "============================================================"
  echo "Benchmarking GPU tier: $tier (session=$session)"
  echo "============================================================"
  create_session_with_retry "$session" "$tier" || return 1
  "$COLAB_BIN" --auth adc drivemount -s "$session" || true

  "$COLAB_BIN" --auth adc ssh -s "$session" -- "
    set -e
    cd /content
    python3 -c 'import cupy' 2>/dev/null || pip install -q cupy-cuda12x || pip install -q cupy-cuda13x
    rm -rf /content/salt-finger-sim-test
    git clone --depth 1 '$REPO_URL' /content/salt-finger-sim-test
    cd /content/salt-finger-sim-test
    python3 -u run_test.py --tier '$tier'
    mkdir -p /content/drive/MyDrive/salt_finger_test
    cp '$mp4' '$meta' /content/drive/MyDrive/salt_finger_test/
  " || return 1

  mkdir -p "$REPO_DIR/assets"
  "$COLAB_BIN" --auth adc download -s "$session" "/content/salt-finger-sim-test/$mp4" "$REPO_DIR/$mp4" || return 1
  "$COLAB_BIN" --auth adc download -s "$session" "/content/salt-finger-sim-test/$meta" "$REPO_DIR/$meta" || return 1

  ( cd "$REPO_DIR" \
    && git pull --rebase --autostash -q \
    && git add -f "$mp4" "$meta" \
    && { git commit -m "Add $tier salt-finger benchmark outputs" || true; } \
    && git push ) || return 1
  return 0
}

for tier in "${TIERS[@]}"; do
  session="salt-${tier,,}"
  if run_tier "$tier"; then
    echo "[$tier] done."
  else
    echo "[$tier] FAILED." >&2; FAILED+=("$tier")
  fi
  # always free local disk and the Colab session, even after a failure
  rm -f "$REPO_DIR/assets/salt_finger_${tier}.mp4" "$REPO_DIR/assets/simulation_meta_${tier}.json"
  "$COLAB_BIN" --auth adc stop -s "$session" >/dev/null 2>&1 || true
  df -h "$HOME" | tail -1
done

if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "Finished with failures: ${FAILED[*]}" >&2; exit 1
fi
echo "All requested tiers (${TIERS[*]}) completed and pushed to GitHub."
