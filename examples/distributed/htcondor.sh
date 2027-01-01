#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Submit the tasks of a prepared run to HTCondor, then the merge, with DAGMan.
#   PYTHON=/path/to/venv/bin/python bash htcondor.sh RUN
# RUN, the inputs and PYTHON must be visible from the execute nodes.
set -euo pipefail
run=$(realpath "$1")
here=$(dirname "$(realpath "$0")")
python=$(command -v "${PYTHON:-python3}")
case "$run$here$python" in *[[:space:]\"\'\$]*) echo "paths without spaces, quotes or dollars required" >&2; exit 1;; esac
tasks=$("$python" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["edges"])-1)' "$run/plan.json")
mkdir -p "$run/logs"
common="universe = vanilla
executable = $python
transfer_executable = false
should_transfer_files = no
getenv = false
request_memory = 1GB
request_disk = 100MB
log = $run/logs/condor.log"
cat > "$run/task.sub" <<E2
$common
arguments = $here/sampled_tdi.py task $run \$(Process) --workers 2
request_cpus = 2
max_retries = 2
output = $run/logs/\$(Process).out
error = $run/logs/\$(Process).err
queue $tasks
E2
cat > "$run/merge.sub" <<E2
$common
arguments = $here/sampled_tdi.py merge $run
request_cpus = 1
output = $run/logs/merge.out
error = $run/logs/merge.err
queue
E2
printf 'JOB tasks %s\nJOB merge %s\nPARENT tasks CHILD merge\n' "$run/task.sub" "$run/merge.sub" > "$run/tdi.dag"
condor_submit_dag -f "$run/tdi.dag"
