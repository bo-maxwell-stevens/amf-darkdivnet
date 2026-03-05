#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <hpc_user> <hpc_host> [remote_dir]"
  echo "Example: $0 stevens hpc.example.edu /gpfs/helios/home/stevens/AMF_analysis"
  exit 1
fi

HPC_USER="$1"
HPC_HOST="$2"
REMOTE_DIR="${3:-/gpfs/helios/home/${HPC_USER}/AMF_analysis}"
LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Syncing local -> HPC"
echo "  local:  ${LOCAL_DIR}/"
echo "  remote: ${HPC_USER}@${HPC_HOST}:${REMOTE_DIR}/"

ssh "${HPC_USER}@${HPC_HOST}" "mkdir -p \"${REMOTE_DIR}\""

rsync -az --progress \
  "${LOCAL_DIR}/" \
  "${HPC_USER}@${HPC_HOST}:${REMOTE_DIR}/"

echo "Done."
