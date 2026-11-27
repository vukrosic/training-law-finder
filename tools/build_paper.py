"""Turns a draft folder into a NeurIPS-style PDF, after checking what a formula paper must have.

    python3 tools/build_paper.py drafts/<slug>              # checks, reruns the claims, builds the PDF
    python3 tools/build_paper.py drafts/<slug> --no-verify  # skip rerunning CLAIMS.md (faster, for layout fixes)
    python3 tools/build_paper.py drafts/<slug> --draft      # build even with \\fillme left (to look at the layout)

Start a draft with:  mkdir -p drafts/<slug> && cp templates/neurips/paper.tex templates/neurips/refs.bib drafts/<slug>/

Checks before the build:
1. files      README.md (first line "AI draft, not checked by a person."), paper.tex, refs.bib, CLAIMS.md, NOVELTY.md;
              no script named after a Python module (numbers.py shadows the module scipy imports)
2. filled     no \\fillme{...} left in paper.tex
3. cites      paper.tex cites tlf2026repo (this repo) and rosic2026forgetting (the published forgetting paper)
4. AI line    paper.tex says it was written by an AI agent and not checked by a person
5. novelty    NOVELTY.md has the line "Gates 1-6: PASS": a paper is written only for a formula that passes
              every gate (agents/novelty.md); if results/novelty.json marks the pass as weak, the abstract says "weak"
   map        results/knob_map.json exists (tools/knob_map.py): every paper maps its target against its knob
6. range      NOVELTY.md names the problem ("Problem: forgetting") and the Limits section of paper.tex holds
              every number of the "Tested range:" line of problems/<problem>/README.md
7. listed     every number with 3 or more decimals in the text of paper.tex (not in math, not a rule
              number such as 0.005, not a number written in formula.py such as the normaliser 8e-3) is in the
              number column of CLAIMS.md
8. claims     every claim in CLAIMS.md reproduces (tools/verify_claims.py)

The build writes work/build/<slug>/ (git ignores work/), copies the PDF to drafts/<slug>/paper.pdf (git
ignores *.pdf) and always writes work/build/<slug>-source.zip: the files to upload to Overleaf or arXiv.
It uses latexmk, else pdflatex + bibtex, else tectonic. With none of them it says how to get a PDF.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STYLE = os.path.join(ROOT, "templates", "neurips")
AI_LINE = "AI draft, not checked by a person."
RULE_NUMBERS = {"0.005", "0.002", "0.010", "0.0050", "0.0020"}   # constants rule, gate margins (agents/novelty.md)


def check(folder, draft):
    errs = []
    need = ["README.md", "paper.tex", "refs.bib", "CLAIMS.md", "NOVELTY.md"]
    for f in need:
        if not os.path.exists(os.path.join(folder, f)):
            errs.append(f"files: {f} is missing")
    std = getattr(sys, "stdlib_module_names", set())
    for f in sorted(os.listdir(folder)):
        if f.endswith(".py") and f[:-3] in std:
            errs.append(f"files: {f} has the name of a Python module and breaks imports such as scipy; rename it")
    if errs:
        return errs
    if open(os.path.join(folder, "README.md")).readline().strip() != AI_LINE:
        errs.append(f'files: the first line of README.md must be "{AI_LINE}"')
    tex = open(os.path.join(folder, "paper.tex")).read()
    body = "\n".join(ln for ln in tex.splitlines() if not ln.lstrip().startswith("%") and "\\newcommand{\\fillme}" not in ln)
    left = body.count("\\fillme{")
    if left and not draft:
        errs.append(f"filled: {left} \\fillme{{...}} left in paper.tex")
    for key in ("tlf2026repo", "rosic2026forgetting"):
        if not re.search(r"\\cite[pt]?\*?(\[[^\]]*\])*\{[^}]*\b" + key + r"\b", body):
            errs.append(f"cites: paper.tex never cites {key}")
    if not (re.search(r"\bAI agent\b", body) and re.search(r"not (been )?checked by a person", body)):
        errs.append('AI line: paper.tex must say it was written by an AI agent and "not checked by a person"')
    nov = open(os.path.join(folder, "NOVELTY.md")).read()
    if "Gates 1-6: PASS" not in nov:
        errs.append('novelty: NOVELTY.md needs "Gates 1-6: PASS"; without a formula that passes every gate there is no '
                    'paper, and the result goes into work/paper-run/RESULT.md (agents/paper-run.md)')
    if not os.path.exists(os.path.join(folder, "results", "knob_map.json")):
        errs.append("map: results/knob_map.json is missing; every paper reports how the target changes with its knob "
                    "(python3 tools/knob_map.py <problem> <knob> --formula <formula> --out drafts/<slug>/results/knob_map.json)")
    nj = os.path.join(folder, "results", "novelty.json")
    if os.path.exists(nj) and json.load(open(nj)).get("weak"):
        ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S)
        if not ab or "weak" not in ab.group(1).lower():
            errs.append('weak: results/novelty.json says the gates passed by under 0.002; the abstract must say "weak"')
    errs += check_range(body, nov)
    fpath = os.path.join(folder, "formula.py")
    errs += check_listed(body, open(os.path.join(folder, "CLAIMS.md")).read(),
                         open(fpath).read() if os.path.exists(fpath) else "")
    return errs


def check_listed(body, claims, formula=""):
    text = body.split("\\begin{document}", 1)[-1]
    text = re.sub(r"\\(includegraphics|input|bibliography\w*)(\[[^\]]*\])?\{[^}]*\}", "", text)
    # formulas (math mode) and the repo's fixed rule numbers are not measured claims
    text = re.sub(r"\\begin\{(equation|align|gather)\*?\}.*?\\end\{\1\*?\}|\$\$.*?\$\$|\$[^$]*\$|\\\[.*?\\\]", "", text, flags=re.S)
    found = set(re.findall(r"(?<![\w.])\d+\.\d{3,}", text)) - RULE_NUMBERS
    # numbers of the formula's own definition (a normaliser such as 0.008 = 8e-3) are not measured claims
    defined = {float(t) for t in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?:e-?\d+)?", formula)}
    found = {n for n in found if float(n) not in defined}
    listed = set()
    for ln in claims.splitlines():
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(cells) >= 3:
            listed |= set(re.findall(r"\d+\.\d+", cells[2]))
    missing = sorted(found - listed, key=float)
    if missing:
        return [f"listed: numbers in paper.tex that are not a row of CLAIMS.md: {', '.join(missing[:12])}"
                + (" ..." if len(missing) > 12 else "")]
    return []


def numbers(text):
    text = text.replace("{,}", "").replace("\\,", "")
    return set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", text)))


def check_range(body, nov):
    m = re.search(r"^Problem:\s*([\w-]+)", nov, re.M)
    if not m:
        return ['range: NOVELTY.md needs a line "Problem: <name>", for example "Problem: forgetting"']
    readme = os.path.join(ROOT, "problems", m.group(1), "README.md")
    if not os.path.exists(readme):
        return [f"range: no problem folder problems/{m.group(1)}/"]
    line = re.search(r"^Tested range:(.*?)(?:A paper on this problem|$)", open(readme).read(), re.M | re.S)
    if not line:
        return []
    limits = re.search(r"\\section\*?\{Limits?\}(.*?)(\\section|\\bibliography|$)", body, re.S)
    if not limits:
        return ["range: paper.tex has no \\section{Limits}"]
    missing = sorted(numbers(line.group(1)) - numbers(limits.group(1)), key=float)
    if missing:
        return [f"range: the Limits section must state the tested range of problems/{m.group(1)}/README.md "
                f"(missing numbers: {', '.join(missing)})"]
    return []


def run(cmd, cwd, env):
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def build(folder, slug):
    out = os.path.join(ROOT, "work", "build", slug)
    if os.path.isdir(out):
        shutil.rmtree(out)
    shutil.copytree(folder, out, ignore=shutil.ignore_patterns("*.pdf", "*.aux", "*.log", "*.bbl", "*.blg", "*.out"))
    shutil.copy(os.path.join(STYLE, "tlf_neurips.sty"), out)
    with zipfile.ZipFile(os.path.join(ROOT, "work", "build", slug + "-source.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, files in os.walk(out):
            for f in files:
                z.write(os.path.join(base, f), os.path.relpath(os.path.join(base, f), out))
    env = dict(os.environ)
    tried = []
    if shutil.which("latexmk") and shutil.which("pdflatex"):
        tried.append("latexmk")
        code, log = run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"], out, env)
    elif shutil.which("pdflatex") and shutil.which("bibtex"):
        tried.append("pdflatex + bibtex")
        code, log = 0, ""
        for cmd in (["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"], ["bibtex", "paper"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"]):
            c, l = run(cmd, out, env)
            log += l
            if c and cmd[0] == "pdflatex":
                code = c
                break
    elif shutil.which("tectonic"):
        tried.append("tectonic")
        code, log = run(["tectonic", "paper.tex"], out, env)
    else:
        print("No LaTeX found (latexmk, pdflatex or tectonic). Three ways to get the PDF:\n"
              "  1. Overleaf: upload work/build/%s-source.zip as a new project (New Project > Upload Project), press Recompile.\n"
              "  2. tectonic, one small program: brew install tectonic  (Linux: conda install -c conda-forge tectonic), then rerun.\n"
              "  3. TeX Live: brew install --cask mactex-no-gui  /  sudo apt install texlive-latex-extra texlive-fonts-recommended latexmk" % slug)
        return 2
    pdf = os.path.join(out, "paper.pdf")
    if code or not os.path.exists(pdf):
        errs = [ln for ln in log.splitlines() if ln.startswith("!") or "Error" in ln or "Undefined" in ln][:15]
        print(f"LaTeX failed ({tried[0]}). First errors:\n  " + "\n  ".join(errs or log.splitlines()[-15:]))
        print(f"Full log: work/build/{slug}/paper.log")
        return 1
    final = open(os.path.join(out, "paper.log"), errors="replace").read() if os.path.exists(os.path.join(out, "paper.log")) else ""
    warn = [ln for ln in final.splitlines() if "undefined" in ln.lower() and ("Citation" in ln or "Reference" in ln)]
    for w in sorted(set(warn))[:10]:
        print("warning: " + w.strip())
    shutil.copy(pdf, os.path.join(folder, "paper.pdf"))
    pages = re.search(r"Output written on paper.pdf \((\d+) page", log)
    print(f"wrote {os.path.relpath(os.path.join(folder, 'paper.pdf'), ROOT)}" + (f" ({pages.group(1)} pages)" if pages else "")
          + f" with {tried[0]}; source zip for Overleaf/arXiv: work/build/{slug}-source.zip")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--draft", action="store_true")
    a = ap.parse_args()
    folder = os.path.abspath(a.folder)
    slug = os.path.basename(folder.rstrip("/"))
    errs = check(folder, a.draft)
    if errs and not a.draft:
        print("Not built. Fix these first:\n  " + "\n  ".join(errs))
        sys.exit(1)
    for e in errs:
        print("draft build, not ready: " + e)
    if not a.no_verify and not a.draft:
        if subprocess.run([sys.executable, os.path.join(ROOT, "tools", "verify_claims.py"), folder], cwd=ROOT).returncode:
            print("Not built: a claim does not reproduce. Fix the number in CLAIMS.md and paper.tex, or the command.")
            sys.exit(1)
    sys.exit(build(folder, slug))


if __name__ == "__main__":
    main()
