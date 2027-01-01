#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Run the distributed example with a real one-node scheduler, from the wheels.
# It installs packages and starts daemons as root: use a throwaway container.
#   docker run --rm --init --hostname node -v "$PWD:/repo:ro" -v DIST:/dist:ro IMAGE \
#       bash /repo/scripts/check_schedulers.sh slurm|htcondor
set -euo pipefail
kind=$1
[ -f /.dockerenv ] || { echo "run this in a container" >&2; exit 1; }
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
case $kind in
    slurm) packages="slurm-wlm munge";;
    htcondor) packages="minicondor";;
    *) echo "slurm or htcondor required" >&2; exit 1;;
esac
# shellcheck disable=SC2086
apt-get install -y -qq --no-install-recommends python3-venv $packages >/dev/null
useradd -m user
python3 -m venv /opt/tdi
tag=$(/opt/tdi/bin/python -c 'import sys; print("cp%d%d"%sys.version_info[:2])')
/opt/tdi/bin/pip install -q --no-deps /dist/gw_*.whl /dist/lisa_tdi-*.whl /dist/lisa_tdi_native-*-"$tag"-*.whl
/opt/tdi/bin/pip install -q "numpy>=1.26,<3"
/opt/tdi/bin/python -I /repo/scripts/check_installation.py
cp -r /repo/examples/distributed /opt/example
run=/home/user/run
as_user() { su user -c "cd /home/user && PYTHON=/opt/tdi/bin/python $*"; }
tdi="/opt/tdi/bin/python /opt/example/sampled_tdi.py"
as_user "$tdi example $run"
as_user "$tdi prepare $run --links $run/links.f64 --delays $run/delays.npz --cadence-s 0.25 --tasks 6"
if [ "$kind" = slurm ]; then
    mkdir -p /run/munge /var/spool/slurm /etc/slurm; chown munge /run/munge
    [ -f /etc/munge/munge.key ] || { head -c 1024 /dev/urandom > /etc/munge/munge.key; chown munge /etc/munge/munge.key; chmod 400 /etc/munge/munge.key; }
    su munge -s /bin/bash -c /usr/sbin/munged
    cat > /etc/slurm/slurm.conf <<C
ClusterName=test
SlurmctldHost=$(hostname)
SlurmUser=root
StateSaveLocation=/var/spool/slurm
SlurmdSpoolDir=/var/spool/slurmd
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
SelectType=select/cons_tres
SelectTypeParameters=CR_Core
ReturnToService=2
SlurmdParameters=config_overrides
NodeName=$(hostname) CPUs=4 RealMemory=2000 State=UNKNOWN
PartitionName=test Nodes=ALL Default=YES MaxTime=10 State=UP
C
    # No cgroup is used; the v1 plugin starts without a writable hierarchy.
    echo "CgroupPlugin=cgroup/v1" > /etc/slurm/cgroup.conf; mkdir -p /var/spool/slurmd
    slurmctld
    slurmd || { slurmd -D -vv 2>&1 | head -40; exit 1; }
    for _ in $(seq 30); do sinfo -h -o %t 2>/dev/null | grep -q idle && break; sleep 1; done
    sinfo --version; sinfo
    as_user "bash /opt/example/slurm.sh $run"
    queue="squeue -h"
else
    condor_version | head -1
    # minicondor: every role on this machine.
    printf 'CONDOR_HOST=127.0.0.1\nuse ROLE: CentralManager, Submit, Execute\nNETWORK_INTERFACE=127.0.0.1\nuse SECURITY: HOST_BASED\nALLOW_WRITE=127.0.0.1\nALLOW_READ=*\nALLOW_ADMINISTRATOR=127.0.0.1\nNUM_CPUS=4\nMEMORY=2000\nNEGOTIATOR_INTERVAL=5\nSTART=TRUE\nFILESYSTEM_DOMAIN=test\nUID_DOMAIN=test\n' \
        > /etc/condor/config.d/99-test
    condor_master
    for _ in $(seq 60); do condor_status -af Name 2>/dev/null | grep -q . && break; sleep 1; done
    condor_status
    as_user "bash /opt/example/htcondor.sh $run"
    queue="condor_q -allusers -af ClusterId"
fi
for _ in $(seq 120); do [ -f $run/xyz.f64 ] && break; [ -z "$($queue)" ] && break; sleep 2; done
sleep 2
tail -n 2 $run/logs/*.out
# The same computation as a single task must give the same bytes.
as_user "$tdi prepare $run-one --links $run/links.f64 --delays $run/delays.npz --cadence-s 0.25 --tasks 1"
as_user "$tdi task $run-one 0" ; as_user "$tdi merge $run-one"
cmp $run/xyz.f64 $run-one/xyz.f64
echo "$kind: identical to the single task"
