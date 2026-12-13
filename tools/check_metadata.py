# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.XXXXXXX
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Check author metadata and placeholders in every repository file.

Usage: python tools/check_metadata.py [--final]
Without --final the Zenodo DOI token 10.5281/zenodo.XXXXXXX is allowed (before update_doi.py has run).
With --final any remaining DOI token is an error. Exit code 0 = pass, 1 = fail.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN = "10.5281/zenodo.XXXXXXX"
PLACEHOLDERS = ["[Author", "Your Name", "[Affiliation", "[City", "TODO", "example.com", "user@"]
AUTHOR = "Rijvan Beg"
EMAIL = "rijvan.beg@gmail.com"
AFFIL = "SRM University-AP"
REQUIRED = {  # file: strings that must appear
    "README.md": [AUTHOR, EMAIL, AFFIL, "Amaravati-522240", "zenodo"],
    "CITATION.cff": ["Beg", "Rijvan", EMAIL, AFFIL],
    "CITATION.bib": ["Beg, Rijvan", AFFIL],
    ".zenodo.json": ["Beg, Rijvan", AFFIL],
    "LICENSE": ["Copyright (c) 2026 Rijvan Beg"],
    "pyproject.toml": [AUTHOR, EMAIL],
}
TEXT_EXT = (".py", ".sh", ".md", ".cff", ".bib", ".json", ".toml", ".txt", ".yml", ".yaml", ".cfg", "LICENSE", ".gitignore")
HEADER_EXT = (".py", ".sh", ".toml", ".yml", ".yaml", ".cfg")
SKIP_DIRS = {".git", "results", "provenance", "__pycache__"}
SELF = {os.path.join("tools", "check_metadata.py"), os.path.join("tools", "update_doi.py"),
        os.path.join("tests", "test_metadata.py")}


def main(final=False):
    errors, n = [], 0
    for rel, need in REQUIRED.items():
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            errors.append(f"missing file: {rel}")
            continue
        s = open(p, encoding="utf-8").read()
        errors += [f"{rel}: missing '{x}'" for x in need if x not in s]
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        for f in fns:
            rel = os.path.relpath(os.path.join(dp, f), ROOT)
            if not f.endswith(TEXT_EXT) or rel in SELF:
                continue
            s = open(os.path.join(dp, f), encoding="utf-8", errors="replace").read()
            n += 1
            for ph in PLACEHOLDERS:
                if ph in s:
                    errors.append(f"{rel}: placeholder '{ph}'")
            if final and TOKEN in s:
                errors.append(f"{rel}: DOI token still present")
            if f.endswith(HEADER_EXT) and AUTHOR not in s[:2000]:
                errors.append(f"{rel}: header block without author")
    print(f"checked {n} files; {len(errors)} problem(s)")
    for e in errors:
        print("  -", e)
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main("--final" in sys.argv))
