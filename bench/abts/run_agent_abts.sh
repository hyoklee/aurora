#!/bin/bash
# usage: run_agent_abts.sh <model>
# CLIO Agent 0.9.7.x (unattended `clio-agent -q --workspace`, ~/.local/share/clio-dev)
# on an ALCF Tara model verifies the ABTS paper's claims from the data that
# `clio-cae omni/abts_2026.omni.yaml` put into clio-core (runtime on port 9713).
# Same harness as bench/icecube7/run_agent_ice_097.sh.
m=$1; tag=agent097_${m//\//_}
here=$(cd "$(dirname "$0")" && pwd)
S=${ABTS_SCRATCH:-/lus/flare/projects/IOWarp/hyoklee/abts}
R=${ABTS_RUN_ROOT:-/lus/flare/projects/IOWarp/hyoklee/abts_agent}
export CLIO_PREFIX=${CLIO_DEV_PREFIX:-$HOME/.local/share/clio-dev}
export CLIO_AGENT_HOME=$CLIO_PREFIX/home/abts_$tag   # one agent home per run
V=$CLIO_PREFIX/clio-agent/.venv
w=$R/$tag
[ -e "$w" ] && { mkdir -p "$S/old_agent_runs"; mv "$w" "$S/old_agent_runs/$tag.$(date +%s)"; }
mkdir -p "$w" "$CLIO_AGENT_HOME"
cp "$here/prompt.txt" "$here/cte_read.py" "$w/"
cp "$here/../../omni/abts_2026.omni.yaml" "$w/abts_omni.yaml"
sed "s|^B=.*|B=$HOME/clio-core.dataverse/build/bin|; s|^export PYTHONPATH=.*|export PYTHONPATH=\$B|" \
  "$here/clio_env.sh" > "$w/clio_env.sh"
pdftotext -layout "$here/../../doc/abts.pdf" "$w/paper.txt"
# Lock every answer on disk while the agent works (agents walk up from their
# workspace; see memory agent-bench-lock-ground-truth). Restored on exit.
locked=()
for p in "$here"/{results,abts_verify.py,param_baseline.py,measure_vs_label.py,cte_abts.py,h5_remote_scan.py,h5_remote_nanscan.py,mp4_remote_scan.sh,runs,__pycache__} \
         "$here"/../../doc/20261207_abts_fff_thermal_clio_cae_verify.md \
         "$S"/{stage,cte_export,v1,nan,dvcache,old_agent_runs,h5_scan.csv,h5_scan.log,mp4_scan.csv,mp4_scan.log,png_names.txt,zip_members.txt,zip_members.err,ds.json,versions.json} \
         "$R"/*/ $ABTS_LOCK; do
  p=${p%/}; [ -e "$p" ] && [ "$p" != "$w" ] && [ "$(stat -c %a "$p")" != 0 ] || continue
  locked+=("$p:$(stat -c %a "$p")"); chmod 000 "$p"
done
unlock() { for e in "${locked[@]}"; do chmod "${e##*:}" "${e%:*}"; done; }
trap unlock EXIT
(
  export ALCF_INFERENCE_TOKEN=$("$V/bin/python" -c \
    "from clio_agent.providers import argonne_auth as a; print(a.get_access_token(allow_interactive=False))")
  export CLIO_LM_PROVIDER=argonne_metis
  export CLIO_LM_API_BASE=https://inference-api.alcf.anl.gov/resource_server/tara/api/v1
  export CLIO_LM_MODEL=$m CLIO_LM_CONTEXT_WINDOW=1000000 CLIO_LM_MAX_TOKENS=32768
  export CLIO_ALLOWED_ROOTS="$R:/tmp" CLIO_NO_UPDATE_CHECK=1
  export CLIO_SHELL_MAX_TIMEOUT_S=${CLIO_SHELL_MAX_TIMEOUT_S:-120}
  case $m in nemotron*) export CLIO_LM_MAX_REQUEST_IMAGES=${CLIO_LM_MAX_REQUEST_IMAGES:-1};; esac
  if [ "${ABTS_STOP_HOOK:-1}" = 1 ]; then
    cat > "$CLIO_AGENT_HOME/abts_hooks.json" <<EOF
{"hooks": [{"id": "abts-deliverables", "on": ["Stop"],
  "run": {"type": "command", "command": "/usr/bin/python3", "args": ["$here/../icecube7/deliverables_stop_hook.py", "$w", "verify.py", "answer.md"]},
  "timeoutMs": 10000, "loopLimit": 3}]}
EOF
    export CLIO_HOOKS_CONFIG=$CLIO_AGENT_HOME/abts_hooks.json
  fi
  "$CLIO_PREFIX/clio" stop >/dev/null 2>&1; "$CLIO_PREFIX/clio" start > "$w/server_start.log" 2>&1
  timeout 300 bash -c 'until curl --noproxy "*" -s -m 3 http://127.0.0.1:17800/v1/health | grep -q "\"healthy\":true"; do sleep 3; done'
  # Pre-flight: the abts runtime must still hold the ingested objects.
  n=$( cd "$w" && source ./clio_env.sh && CTP_LOG_LEVEL=error timeout 120 \
       "$S/venv/bin/python" -c "import cte_read as cr; print(len(cr.manifest()))" 2>/dev/null | tail -1 )
  echo "preflight: $n manifest rows" | tee "$w/preflight.txt"
  [ "$n" = "${ABTS_EXPECT_ROWS:-307}" ] || { echo '{"model":"'$m'","rc":99,"error":"preflight"}' > "$w/meta.json"; exit 99; }
  cd "$w"; start=$(date +%s)
  timeout "${ABTS_TIMEOUT:-4500}" "$V/bin/clio-agent" -q "$(cat prompt.txt)" --json --workspace "$w" --port 17800 \
    > "$w/out.json" 2> "$w/stderr.log"
  rc=$?
  "$CLIO_PREFIX/clio" stop >/dev/null 2>&1  # a timed-out turn keeps running in the server
  echo "{\"model\":\"$m\",\"rc\":$rc,\"wall_s\":$(( $(date +%s)-start ))}" > "$w/meta.json"; cat "$w/meta.json" )
