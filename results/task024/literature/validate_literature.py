"""Validate TASK-024A's source, claim and BibTeX index without a network.

Usage (repository root):
    python results/task024/literature/validate_literature.py
    python results/task024/literature/validate_literature.py --tex
Maintainer operation after verifying explicit source changes:
    python results/task024/literature/validate_literature.py --tex --seal
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BIB = ROOT / "paper" / "task024" / "references.bib"
REL = "results/task024/literature/"
CUTOFF = "2026-12-25"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def getline(path):
    text = path.read_text(encoding="utf-8")
    require(not text.startswith("\ufeff"), f"BOM in {path.name}")
    return text


def table(file):
    lines = getline(HERE / file).splitlines()
    data = list(csv.DictReader(lines, delimiter="\t", quoting=csv.QUOTE_NONE))
    require(data and len(lines) == len(data) + 1, file)
    require(all(None not in row.keys() and all(v is not None for v in row.values())
                for row in data), "Incomplete row in " + file)
    return data, lines[1:]


def bibfields(entry):
    fields = {}
    for line in entry.splitlines()[1:-1]:
        m = re.fullmatch(r"  ([a-z]+) = \{(.*)\},?", line)
        require(m, "Unexpected BibTeX layout: " + line)
        fields[m.group(1)] = m.group(2)
    return fields


def digest(data):
    return hashlib.sha256(data).hexdigest()


def leaves(s):
    return set(filter(None, s.split(";")))


def put(path, text):
    path.write_bytes(text.encode("utf-8"))


def bibliography_smoke(keys):
    programs = {x: shutil.which(x) for x in ("pdflatex", "bibtex")}
    require(all(programs.values()), "Installed pdflatex and bibtex required; do not install packages automatically")
    engines = {k: subprocess.run([v, "--version"], capture_output=True,
               text=True, errors="replace", check=True, timeout=25).stdout.splitlines()[0]
               for k, v in programs.items()}
    with tempfile.TemporaryDirectory(prefix="task024-literature-") as scratch:
        path = Path(scratch)
        shutil.copyfile(BIB, path / "references.bib")
        put(path / "allrefs.tex",
            "\\documentclass{article}\n\\begin{document}\n"
            "\\nocite{*}\\bibliographystyle{plain}\\bibliography{references}\n\\end{document}\n")
        sequence = ["pdflatex", "bibtex", "pdflatex", "pdflatex"]
        for program in sequence:
            args = [programs[program]]
            if "miktex" in engines[program].lower():
                args.append("--disable-installer")
            if program == "pdflatex":
                args += ["-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", "allrefs.tex"]
            else:
                args += ["allrefs"]
            r = subprocess.run(args, cwd=path, capture_output=True, text=True,
                               errors="replace", timeout=75)
            require(r.returncode == 0, f"{program} failed: {(r.stdout+r.stderr)[-1000:]}")
        bbl = (path / "allrefs.bbl").read_text(encoding="utf-8", errors="replace")
        actual = re.findall(r"\\bibitem\{([^}]+)\}", bbl)
        require(len(actual) == len(keys) and set(actual) == keys, "Missing or duplicate rendered bibitem")
        biblog = (path / "allrefs.blg").read_text(encoding="utf-8", errors="replace")
        require("Warning--" not in biblog and "error message" not in biblog, "BibTeX warning/error")
        log = (path / "allrefs.log").read_text(encoding="utf-8", errors="replace")
        require(not re.search(r"(?:undefined references|Citation .*undefined|Reference .*undefined)", log, re.I),
                "Unresolved all-entry citations")
        match = re.search(r"Output written on allrefs\.pdf \((\d+) pages?,", log)
        require(match and (path / "allrefs.pdf").read_bytes()[:4] == b"%PDF", "No complete QA PDF")
        return {"scope": "all 25 references compiled in isolation, not the main manuscript",
                "sequence": sequence, "engines": engines, "bibliography_style": "plain",
                "rendered_bibitems": len(actual), "pages": int(match.group(1)),
                "bibtex_warnings": 0, "unresolved_citations": 0}


def expected_files():
    checks = ["README.md", "sources.tsv", "claim_source_map.tsv", "nearest_work.tsv",
              "search_log.tsv", "evidence_index.tsv", "validate_literature.py", "validation.json"]
    return [BIB] + [HERE / path for path in checks]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", action="store_true")
    parser.add_argument("--seal", action="store_true", help="write per-row local evidence digests, QA record and checksums")
    a = parser.parse_args()
    require(not a.seal or a.tex, "Sealing requires an actual complete TeX test")
    source, src_rows = table("sources.tsv")
    claims, cl_rows = table("claim_source_map.tsv")
    nearest, _ = table("nearest_work.tsv")
    queries, _ = table("search_log.tsv")
    keys = {r["bibkey"] for r in source}
    require(len(keys) == len(source) == len(claims) == 25, "Source cardinality")
    require({r["bibkey"] for r in claims} == keys, "Claim/source keys")
    require(all(r["supported_statement"] and r["unsupported_inference_or_boundary"] and
                r["primary_source"].startswith("https://") and r["evidence_location"] for r in claims),
            "Claim is missing primary evidence or boundary")
    require(len({r["claim_id"] for r in claims}) == len(claims), "Duplicate claim keys")
    require(all(len(leaves(r["bibkeys"])) > 0 and leaves(r["bibkeys"]) <= keys for r in nearest),
            "Invalid nearest-work reference")
    require(all(leaves(r["retained_or_followed_keys"]) <= keys and r["date"] == CUTOFF and
                r["exact_query"] and r["screening_decision"] for r in queries), "Invalid query")
    require(len({r["search_id"] for r in queries}) == len(queries), "Duplicate query ID")
    dois = [r["doi_of_cited_version"].lower() for r in source if r["doi_of_cited_version"]]
    require(len(set(dois)) == len(dois) == 22, "Duplicate/missing DOI")
    require(all(re.fullmatch(r"10\.\d{4,9}/[^\s]+", d) for d in dois), "Malformed DOI")
    raw = getline(BIB)
    entries = re.findall(r"(?ms)^@(article|inproceedings)\{([^,\s]+),\n(.*?)^\}$", raw)
    require(len(entries) == len(keys) and {k for _, k, _ in entries} == keys, "Mismatch between DOI index and BibTeX")
    require(raw.count("{") == raw.count("}"), "Unbalanced braces")
    lookup = {r["bibkey"]: r for r in source}
    for typ, k, body in entries:
        f = bibfields("entry\n"+body+"}")
        r = lookup[k]
        require(f["year"] == r["publication_year"] and f.get("doi","").lower() == r["doi_of_cited_version"].lower(),
                f"Year/DOI mismatch {k}")
        require(f.get("pages", "").replace("--","-") == r["pages_of_cited_version"], f"page mismatch {k}")
        require(not r["article_number"] or "Article "+r["article_number"] in f.get("note",""), f"article ID mismatch {k}")
        require(r["checked_on"] == CUTOFF and r["status"].startswith("FORMAL") and
                r["authors_in_publication_order"] and r["checked_locator"], f"Unvetted work {k}")
        require(f["author"].count(" and ") + 1 == len(r["authors_in_publication_order"].split(" | ")),
                f"Author count mismatch {k}")
    years = Counter(r["publication_year"] for r in source)
    require([years[str(y)] for y in (2024, 2025, 2026)] == [8,5,6], "Window totals changed")
    claimhash = {r["bibkey"]: digest((line+"\n").encode("utf-8")) for r,line in zip(claims, cl_rows)}
    lines = ["bibkey\tsources_tsv_row_sha256\tclaim_source_map_tsv_row_sha256"]
    for r,line in zip(source,src_rows):
        lines.append("\t".join((r["bibkey"], digest((line+"\n").encode("utf-8")), claimhash[r["bibkey"]])))
    index = "\n".join(lines) + "\n"
    if a.seal:
        put(HERE / "evidence_index.tsv", index)
    else:
        require(getline(HERE / "evidence_index.tsv") == index, "Per-row evidence index changed")
    result = {"cutoff": CUTOFF, "formally_published": len(keys),
              "peer_review_not_equivalent_across_tracks": True, "formal_dois": len(dois),
              "records_by_publication_year": dict(sorted(years.items())), "source_to_claim_rows": len(claims),
              "nearest_comparison_rows": len(nearest), "literal_query_rows": len(queries),
              "unresolved_evidence_keys": 0}
    if a.tex:
        result["bibtex_QA"] = bibliography_smoke(keys)
    if a.seal:
        put(HERE / "validation.json", json.dumps(result, indent=2, ensure_ascii=True, sort_keys=True)+"\n")
    latest = "".join(digest(f.read_bytes())+"  "+f.relative_to(ROOT).as_posix()+"\n" for f in expected_files())
    if a.seal:
        put(HERE / "SHA256SUMS", latest)
    else:
        require(getline(HERE / "SHA256SUMS") == latest, "File checksum mismatch (also check checkout line endings)")
    print(json.dumps(result, sort_keys=True, ensure_ascii=True))


if __name__ == "__main__":
    main()
