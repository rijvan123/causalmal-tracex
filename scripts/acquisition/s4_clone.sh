#!/usr/bin/env bash
# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Stage   : S4 acquisition step (2): clone D1, D3, D4, O2 and the ATT&CK STIX repository through the git proxy.
# Rules   : GIT_LFS_SKIP_SMUDGE=1 so LFS objects are never pulled by git (D1 logs come from the media host with
#           pointer-hash checks; MOTIF.7z is never fetched); shallow, blob-less, sparse clones; nothing is executed.
set -u
root="${1:-/home/user/work/data/raw}"; log="${2:-/home/user/work/s4/logs/s4_git_clone.log}"
export GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0
mkdir -p "$root"; cd "$root"
clone () {  # usage: clone <dir> <url> <sparse patterns...>
  local dir="$1" url="$2"; shift 2
  if [ ! -d "$dir/.git" ]; then
    git clone --depth 1 --filter=blob:none --sparse "$url" "$dir" >> "$log" 2>&1 || { echo "CLONE FAILED $url" >> "$log"; return 1; }
  fi
  ( cd "$dir" && git sparse-checkout set --no-cone "$@" >> "$log" 2>&1 )
  ( cd "$dir" && echo "$dir $(git rev-parse HEAD) $(git log -1 --format=%cI) $url" ) >> "$log"
}
clone d1_attack_data      https://github.com/splunk/attack_data            '/datasets/**/*.yml' '/datasets/**/*.log' &
clone d3_security_datasets https://github.com/OTRF/Security-Datasets       '/datasets/atomic/windows/**' &
clone d4_motif            https://github.com/boozallen/MOTIF               '/dataset/*' '!/dataset/MOTIF.7z' &
clone o2_evtx_attack_samples https://github.com/sbousseaden/EVTX-ATTACK-SAMPLES '/*' &
clone attack_stix_data    https://github.com/mitre-attack/attack-stix-data '/index.json' '/enterprise-attack/*.json' &
wait
echo "done $(date -u +%FT%TZ)" >> "$log"
