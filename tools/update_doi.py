# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.XXXXXXX
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Insert the Zenodo DOI everywhere the token 10.5281/zenodo.XXXXXXX appears.

Usage: python tools/update_doi.py 10.5281/zenodo.1234567 [file.docx ...]
Updates every text file in the repository (README badge, CITATION.cff, CITATION.bib, .zenodo.json,
pyproject.toml, code header blocks, docs) and, if given, Word files such as the manuscript and the
cover letter (python-docx needed). Prints a report of every file and the number of replacements.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN = "10.5281/zenodo.XXXXXXX"
BADGE_TOKEN = "zenodo.XXXXXXX"
SELF = {os.path.join("tools", "update_doi.py"), os.path.join("tools", "check_metadata.py"),
        os.path.join("tests", "test_metadata.py")}


def update_docx(path, doi):
    import docx
    d = docx.Document(path)
    count = 0

    def paras(container):
        for p in container.paragraphs:
            yield p
        for t in container.tables:
            for row in t.rows:
                for c in row.cells:
                    yield from paras(c)
    for p in paras(d):
        if TOKEN not in p.text:
            continue
        for r in p.runs:                      # token inside one run
            if TOKEN in r.text:
                count += r.text.count(TOKEN)
                r.text = r.text.replace(TOKEN, doi)
        if TOKEN in p.text and p.runs:        # token split across runs: merge text into the first run
            full = p.text
            count += full.count(TOKEN)
            p.runs[0].text = full.replace(TOKEN, doi)
            for r in p.runs[1:]:
                r.text = ""
    d.save(path)
    return count


def main(doi, extra):
    if not re.fullmatch(r"10\.5281/zenodo\.\d+", doi):
        sys.exit("DOI must look like 10.5281/zenodo.1234567")
    report = []
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [x for x in dns if x not in {".git", "__pycache__"}]
        for f in fns:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, ROOT)
            if rel in SELF:
                continue
            try:
                s = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, IsADirectoryError):
                continue
            if BADGE_TOKEN in s:
                k = s.count(BADGE_TOKEN)
                open(p, "w", encoding="utf-8").write(s.replace(BADGE_TOKEN, doi.split("/", 1)[1]))
                report.append((rel, k))
    for path in extra:
        report.append((path, update_docx(path, doi)))
    for rel, k in report:
        print(f"{rel}: {k} replacement(s)")
    print(f"{len(report)} file(s) updated with {doi}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
