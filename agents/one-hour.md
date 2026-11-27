# A formula paper in one hour

Follow this file when the student asks for a paper in a fixed time, for example "write me a research paper in
1 hour". You work alone and finish a NeurIPS-style PDF in 60 minutes that answers one understanding question:
**how does target T change with knob K?** (for example: how does the share of facts kept change with weight
decay?). Never hunt for something that may not exist, such as "the best learning rate". Every run ends with a
result. If a new formula passes [novelty.md](novelty.md), the paper reports it; if not, it is a
**measured-relationship paper**: the map of T against K, the fitted leaderboard formula, where it breaks, and
which published claims the runs confirm, contradict or leave untested. That is a correct paper, not a failure.
The student may talk to you at any time.

This file replaces START.md steps 2 to 6. Do not read the long list of step 2; read only:
README.md, this file, [novelty.md](novelty.md), [directions.md](directions.md), and at minute 3 the problem's
README.md and LEADERBOARD.md. Keep the repo's rules: plain words, small scale, every number reproducible.

## What you make

```text
work/one-hour/        scratch, git ignores it; tools/clock.py start makes it
  CLOCK               start time, written by tools/clock.py
  STAGES.md           one line per stage, written by tools/clock.py stage
  MACHINE.md          what the machine has
  DONE.md             what is already known (gate 4 sources)
  LITERATURE.md       the closest papers
  SCORES.md           one row per candidate formula: file, constants, score 1, ranked score, one-line idea
  formulas/           the candidates
drafts/<slug>/        the paper, committed later only if the student says so
  README.md           first line "AI draft, not checked by a person.", then title and a 3-line summary
  paper.tex refs.bib  from templates/neurips/
  formula.py          the new formula; ablation.py: the same without the new part
  CLAIMS.md           every number in the paper with the command that prints it
  NOVELTY.md          the gates, format in novelty.md
  figures/ results/   from tools/paper_figures.py, tools/novelty_check.py and tools/knob_map.py
```

The scratch folder is always `work/one-hour/`. `<slug>` names only the draft folder: short and plain, for
example `forgetting-window-term`. Pick it when the target is chosen (minute 12).

At every stage change run one command; it appends the stage and the minute to STAGES.md and prints the
planned stage, so you see when you are late. `python3 tools/clock.py` alone prints the minute.

```bash
python3 tools/clock.py stage "formula search"
```

## The timeline

| Minutes | Stage | Done when |
|---|---|---|
| 0-3 | Start and machine | clock started, MACHINE.md written, one score run timed |
| 3-6 | Problem | problem chosen, slice map of the best formula printed |
| 6-12 | What is known | DONE.md and LITERATURE.md written, question chosen, knob map saved |
| 12-35 | Formula search | SCORES.md has the candidates, the best one picked |
| 35-40 | Gates | novelty_check run, NOVELTY.md written (new formula, or measured relationship) |
| 40-52 | Writing | paper.tex filled, figures and CLAIMS.md made |
| 52-57 | Check and build | verify_claims passes, PDF built, paper read once from the start |
| 57-60 | Report | short report to the student |

The plan is a ceiling. A test agent finished in 15 minutes. If you are ahead, do not score more candidates
to fill the time: spend it on gate 4 (open pull requests and issues, more arXiv queries on the new term) and
on the quick-win checks of the gates stage. More candidates make a chance win more likely.

### 0-3 min: start and machine

```bash
python3 tools/clock.py start          # makes work/one-hour/; an older one is renamed, never deleted
uname -a; sysctl -n hw.ncpu hw.memsize 2>/dev/null || nproc; free -g 2>/dev/null; vm_stat 2>/dev/null | head -5
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null; python3 -c "import torch; print(torch.backends.mps.is_available())" 2>/dev/null
which latexmk pdflatex bibtex tectonic; python3 -c "import numpy, scipy, matplotlib" && echo ok
time nice -n 10 python3 core/score.py forgetting problems/forgetting/formulas/end_z2.py
```

Send the student one short message and keep working without waiting: "Starting. Which name should go on
the paper as the author? I will also ask at the end whether to send the formula to the leaderboard."
If no answer comes by the writing stage, use the name from `git config user.name`, or "Student" when it is
empty, and say so in the report so they can change it.

Write MACHINE.md in 5 lines: CPU and memory, GPU, LaTeX (or none), Python packages, seconds per score run.
Missing packages: `pip install -r requirements.txt`. No LaTeX is fine: build_paper writes a zip for Overleaf.
Ask the student only if something blocks the work, for example Python itself is missing.

**Budget.** One score run takes about 2 s on a laptop; your own thinking per candidate takes longer. Plan
15 to 30 candidates. Never more than 40: with many tries one of them wins by chance (novelty.md says how
to report that). If one score run takes over 20 s, plan 10 candidates.

**Training.** None by default: every score is computed on the frozen runs. Fresh runs (score 2) are optional,
only when the student asks and the machine can train. Then time one run first
(`problems/<problem>/README.md`, "Train a run from a settings line") and spend at most 15 minutes on runs,
taken from the search stage. Keep one Python process at a time and under 2 GB of memory on a laptop.

### 3-6 min: problem

If the student named a problem, take it. Otherwise pick the top entry of [directions.md](directions.md):
**forgetting** (strong, 375 runs, a published paper to cite), then **final-loss**. The entries marked "not
ready yet" there (speedrun tracks, post-training) are not used for a one-hour paper: tell the student what
they lack and offer the two ready problems.

Read `problems/<problem>/README.md` and `LEADERBOARD.md`, then print the map of where the best formula fails:

```bash
nice -n 10 python3 tools/novelty_check.py forgetting problems/forgetting/formulas/end_z3.py \
    --ablation problems/forgetting/formulas/end_z2.py --out work/one-hour/ref.json
```

It ends with "Gates 1-3: FAIL" and exit code 1. That is expected here: end_z3 is already on the leaderboard,
so it cannot be new. Only the table matters at this stage. Each slice column is the held-out error for one setting; the largest numbers are where a new rule can win.
For forgetting on 2026-11-27 the largest are the window slice (about 0.10 to 0.12) and min_lr_frac.

### 6-12 min: what is known

Read the gate-4 sources of [novelty.md](novelty.md#gate-4-where-to-look) and the open gaps in
[directions.md](directions.md), then write DONE.md: one line per known
rule and per open question. Run at least three arXiv searches on the rule you have in mind. Use two
terms per query (three or more often return nothing), `abs:` for the abstract, `%22...%22` around a phrase,
and wait 3 s between queries. These returned results on 2026-11-27:

```bash
q() { curl -s --max-time 30 "https://export.arxiv.org/api/query?search_query=$1&max_results=10" | grep -E "<title>|<id>"; sleep 3; }
q 'abs:%22learning+rate%22+AND+abs:forgetting'
q 'all:forgetting+AND+all:pretraining'
q 'abs:%22weight+decay%22+AND+abs:forgetting'
q 'all:%22scaling+law%22+AND+all:%22learning+rate+schedule%22'
```

Write LITERATURE.md: the 3 to 5 closest papers, one line each with the arXiv id, what they predict and how
your question differs. Then choose the question, one of the open questions of directions.md (or one in
DONE.md that no source answers), in the form "how does T change with K?", for example "how does the share
kept change with weight decay?". Now pick `<slug>` from it, and save the map at once, so a result exists
whatever the formula search finds:

```bash
mkdir -p drafts/<slug>/results drafts/<slug>/figures
nice -n 10 python3 tools/knob_map.py forgetting wd --formula problems/forgetting/formulas/end_z2.py \
    --out drafts/<slug>/results/knob_map.json --plot drafts/<slug>/figures/knob_map.png
```

It prints the mean measured and predicted target at each knob value, where the formula breaks, and matched
pairs (runs equal in every other setting): the measured change, the predicted change, and in how many pairs
the formula gets the sign right. For each published claim about K in LITERATURE.md and directions.md, write
one line in DONE.md: confirmed, contradicted or untested by these runs, with the number from the map.

### 12-35 min: formula search

Start from the best leaderboard formula (`formulas/end_z2.py` or `end_z3.py` for forgetting). Copy it to
`work/one-hour/formulas/`, change one thing at a time, and score each candidate:

```bash
nice -n 10 python3 core/score.py forgetting work/one-hour/formulas/c01_window.py
```

core/score.py ends with a line "note  N numpy warnings": that is harmless when score 1 is a finite number.

Add a row to SCORES.md after each one. Every few candidates, run novelty_check on the best so far: the slice
you target must improve without others getting worse. Rules for the search:

- Each term must have a reason you can say in one sentence (what it means for training).
- Use only setting columns; core/score.py hides the measured ones.
- Keep a candidate only if it beats the last one by more than 0.005 per constant it adds.
- Simpler is also a result (gate 1C): the same ranked score with fewer constants.
- At minute 35 stop the search, whatever the state, and take the best candidate.

### 35-40 min: gates

Copy the best candidate to `drafts/<slug>/formula.py`, and the same formula without the new part to
`drafts/<slug>/ablation.py`. Then:

```bash
mkdir -p drafts/<slug>/results
nice -n 10 python3 tools/novelty_check.py forgetting drafts/<slug>/formula.py --ablation drafts/<slug>/ablation.py \
    --out drafts/<slug>/results/novelty.json
```

Gates 1-3 passing is not enough, most of all when the win came after few tries: a fast win is more likely
to be known, or to come from a mistake. Before NOVELTY.md, check these and write one line each in it:

- **Inputs.** The new part reads only settings fixed before training (the columns core/score.py shows), never
  the target, the `kept` readings or anything computed from them.
- **Meaning.** One sentence on what the new part means for training, and whether its sign makes sense.
- **Worse slices.** List every slice where the new formula is worse than the reference, with both numbers
  (for example "weight decay 0.0469 to 0.0527"). They go in the abstract or Limits, not only in a table.
- **Tries.** How many candidates you scored before this one. Under 10 is fine, but say it.
- **Chosen numbers.** Any number you fixed by comparing scores (an exponent tried at a few values) counts in
  `CONSTANTS`. Then rerun novelty_check. If it prints WEAK, the abstract says "weak".
- **Gate 4, in full.** Search for the new part itself, not only the topic: its form ("learning rate inside
  the window", "integrated learning rate") in the repo files and on arXiv.

Write NOVELTY.md as in [novelty.md](novelty.md#noveltymd-format). If gates 1-3 fail, do not search more:
write the line `Result: measured relationship` and the **measured-relationship paper**. Its title states the
relationship ("How Weight Decay Changes Forgetting in 375 Small Language Models"). It contains:

1. the map of T against K and the matched pairs (tools/knob_map.py), with the figure;
2. the fitted leaderboard formula: what it predicts at each K value, and the sign agreement in the pairs;
3. where it breaks: the K values and slices with the largest held-out error;
4. the table of published claims about K: confirmed, contradicted or untested, each with its number;
5. the best candidate you tried, with its numbers, as a tried formula, not a new rule.

A measured relationship is a correct paper; a weak win dressed up as new is not. A paper with a new formula
contains items 1 to 4 too.

### 40-52 min: writing

```bash
cp templates/neurips/paper.tex templates/neurips/refs.bib drafts/<slug>/
nice -n 10 python3 tools/paper_figures.py forgetting drafts/<slug>/formula.py --ref problems/forgetting/formulas/end_z2.py \
    --novelty drafts/<slug>/results/novelty.json --out drafts/<slug>/figures
```

Fill every `\fillme{...}` in paper.tex. Rules:

- Every paper has the section "How T changes with K" (the knob map, `figures/knob_map.png`) and the table of
  published claims (confirmed, contradicted, untested). In a measured-relationship paper, the section "The
  rule and the formula" describes the fitted leaderboard formula and the best candidate you tried.

- Abstract at most 180 words; 4 to 6 pages; plain words; define each term at first use with an example value.
- Every number in the text is a row of CLAIMS.md, with the command that prints it. Use `core/score.py` for
  score 1 and `tools/novelty_check.py ... ` for slices. Copy numbers from the command output, never round
  them differently.
- Cite `tlf2026repo` and `rosic2026forgetting`, and the papers of LITERATURE.md (add them to refs.bib with
  their arXiv ids).
- Limits section: the "Tested range:" line of the problem README, the slices where the formula is worse,
  how many candidates you scored, and that score 2 was not measured (no run was predicted before it existed)
  unless it was. Say "on these frozen runs" for every result; one optimizer, one data set, small scale.
- Say "formula" or "rule", not "law"; say "predicts", not "explains" or "causes". The title and abstract
  claim no more than the held-out numbers show.
- The section "How this paper was written" gives the model name and the real number of minutes.
- Author: the student's name only (see minute 0). The AI agent is not an author: the page-1 footnote
  (`\tlfnotice`) and the section "How this paper was written" say that an AI agent did the research and
  the writing.

### 52-57 min: check and build

```bash
python3 tools/build_paper.py drafts/<slug>
```

It checks the files, citations, the AI line, NOVELTY.md and the tested range, reruns CLAIMS.md and builds
the PDF. Fix what it reports. Then read the PDF text once from the start as a strict reviewer: is the rule
clear in one sentence, is every claim held-out, is anything said that the numbers do not show?

Without LaTeX, build_paper prints the Overleaf and tectonic options and the source zip. Tell the student
in one line.

### 57-60 min: report

Run `python3 tools/clock.py stage "report"` and `python3 tools/clock.py report`, and copy its table to
`drafts/<slug>/STAGES.md`. Tell the student in under 10 short lines: the title, the new rule (if any),
the answer to the question in one sentence, score 1 against the best leaderboard formula, how many candidates you scored, which gates passed, the PDF
path, the minutes used, and what is not checked (score 2 at least, unless measured). Then ask
two questions in one message:

1. **Share it in the gallery?** On yes, open one pull request that adds `drafts/<slug>/` (without the PDF,
   which git ignores) and one row to [GALLERY.md](../GALLERY.md): title, author, problem, score 1, and a link
   to the draft folder. Follow [CONTRIBUTING.md](../CONTRIBUTING.md) for the branch and the PR text.
2. **Send the formula to the leaderboard as a pull request?** Ask this every time gates 1-3 passed; the
   default is to ask, never to send. On no, do nothing. On yes, copy `formula.py` to
   `problems/<problem>/formulas/<name>.py`, run `python3 core/score.py <problem> problems/<problem>/formulas/<name>.py
   --author <student> --record` and `python3 core/leaderboard.py <problem>`, and put the formula, scores.jsonl
   and LEADERBOARD.md in the same pull request.

A measured-relationship paper can go in the gallery; it has no new formula for the leaderboard.

## Hard rules

- **The clock.** At 60 minutes, stop and report what exists, even unfinished, with the real time. If a stage
  runs over, take the time from the next stage, never from gates or checks.
- **No recording, no pushing.** Do not run `core/score.py --record`, commit, push or open a pull request
  without the student's yes (the two questions of the report).
- **No training** unless the student asks for it.
- **The student talks.** When the student writes, answer in at most three sentences and continue. If they
  change the problem or the target, go back to that stage with the minutes left.
- **Honest numbers.** A number that does not reproduce comes out of the paper.

## The 3-day version (ICML)

Anything goes, as long as the result is a new discovery that passes [novelty.md](novelty.md): frozen data,
new training runs, new settings, a new problem folder, or a speedrun track. Same checks, ICML length
(8 pages and an appendix), official ICML style file. A plan that fits:

- Day 1: the one-hour paper as above, then 50 to 150 candidates, and every slice and family checked.
- Day 2: new runs. Write predictions for new settings before the runs exist (`rounds/README.md`, score 2),
  train them, and compare. Or run the experiment a direction in [directions.md](directions.md) needs.
  A rule that holds on runs predicted first is the core of the paper.
- Day 3: writing, a second literature pass, a strict reviewer pass (`agents/reviewer.md`), and
  `tools/build_paper.py`.
