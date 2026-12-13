#!/usr/bin/env bash
# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Stage   : S4 host re-probe (prompt Section 2.4: "S4 re-probes every host with a 10-second request, logs the answer").
# Method  : one GET per URL through the workspace proxy, 10-second limit, at most 3 redirects.
#           connect_code = proxy CONNECT answer (200 = tunnel opened, 403 = host not allowed by the egress policy);
#           http_code    = answer of the origin server (a 4xx origin answer still proves the host is reachable).
# Output  : CSV at $1 (default s4_host_probe.csv).
out="${1:-s4_host_probe.csv}"
echo "group,host,url,connect_code,http_code,time_s,curl_exit,verdict,probed_utc" > "$out"
probe () {  # usage: probe <group> <url>
  local group="$1" url="$2" host res cc hc t ex verdict now
  host=$(echo "$url" | awk -F/ '{print $3}')                       # host part of the URL
  now=$(date -u +%Y-%m-%dT%H:%M:%SZ)                               # probe time (UTC)
  res=$(curl -sS -L --max-redirs 3 -o /dev/null --max-time 10 -A "s4-host-probe/1.0" \
        -w "%{http_connect},%{http_code},%{time_total}" "$url" 2>/tmp/s4_probe_err); ex=$?
  cc=$(echo "$res" | cut -d, -f1); hc=$(echo "$res" | cut -d, -f2); t=$(echo "$res" | cut -d, -f3)
  if [ "$cc" = "403" ] || grep -q "403" /tmp/s4_probe_err; then verdict="BLOCKED (proxy 403)"
  elif [ "$ex" = "28" ]; then verdict="TIMEOUT"
  elif [ "$hc" -ge 200 ] 2>/dev/null && [ "$hc" -lt 400 ]; then verdict="REACHABLE"
  elif [ "$hc" -ge 400 ] 2>/dev/null; then verdict="REACHABLE (origin $hc)"
  else verdict="FAILED (curl $ex)"; fi
  echo "$group,$host,$url,$cc,$hc,$t,$ex,$verdict,$now" >> "$out"
}
# --- GitHub routes (D1, D3, D4, O2 by git; D2 and ATT&CK by raw files; D1 logs by the LFS media host)
probe github "https://github.com/splunk/attack_data.git/info/refs?service=git-upload-pack"
probe github "https://api.github.com/repos/splunk/attack_data"
probe github "https://raw.githubusercontent.com/mpasco/MemMal-D2024/main/README.md"
probe github "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/index.json"
probe github "https://media.githubusercontent.com/media/splunk/attack_data/master/datasets/attack_techniques/T1003.001/atomic_red_team/windows-sysmon.log"
probe github "https://objects.githubusercontent.com/"
probe github "https://codeload.github.com/mpasco/MemMal-D2024/tar.gz/refs/heads/main"
# --- Packages (R9 pins the PyTorch CPU wheel index)
probe packages "https://pypi.org/simple/torch/"
probe packages "https://files.pythonhosted.org/"
probe packages "https://download.pytorch.org/whl/cpu/torch/"
probe packages "https://download-r2.pytorch.org/whl/cpu/"
probe packages "https://registry.npmjs.org/docx"
probe packages "http://archive.ubuntu.com/ubuntu/dists/noble/Release"
# --- Data hosts (optional sets and latest-data candidates)
probe data "https://huggingface.co/api/datasets?search=ember2024"
probe data "https://zenodo.org/api/records/15375145"
probe data "https://data.mendeley.com/datasets/b8fmtzvpy8/3"
probe data "https://ieee-dataport.org/"
probe data "https://cybersciencelab.com/datasets/windows-apt-2025/"
probe data "https://attack.mitre.org/"
probe data "https://securitydatasets.com/"
probe data "https://research.splunk.com/"
# --- Reference verification (S8 check script)
probe refs "https://doi.org/10.1016/j.cose.2024.103864"
probe refs "https://api.crossref.org/works/10.1016/j.cose.2024.103864"
probe refs "https://api.openalex.org/works/doi:10.1016/j.cose.2024.103864"
probe refs "https://www.nature.com/srep/author-instructions/submission-guidelines"
probe refs "https://www.sciencedirect.com/"
probe refs "https://ieeexplore.ieee.org/"
probe refs "https://link.springer.com/"
echo "written: $out"
