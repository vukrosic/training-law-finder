# A formula paper in a few hours

Follow this file when the student asks for a paper in a fixed time, for example "write me a research paper
today" or "in 1 hour". The budget is a few hours: 3 by default (`tools/clock.py start --hours N` for another
length). If the student asks for 1 hour, tell them in one line that a run takes a few hours because the gates
and the literature check need the time, and start with 3 unless they say otherwise. You work alone, looking for relations in the frozen runs: **how does target T change
with knob K?** (for example: how does the share of facts kept change with weight decay?). Never hunt for
something that may not exist, such as "the best learning rate".

**A paper only for something real.** A NeurIPS-style PDF is written only when a formula passes all six gates
of [novelty.md](novelty.md). Otherwise there is no preprint: the measured relationship goes into the project
notes (`work/paper-run/RESULT.md`) as the result of the run, and you tell the student what was found. A
measured map with no new rule is a useful result, not a paper.

**The question can change.** The question you start with is a starting point. When the data points to a
different or better relation, follow it, write why in `work/paper-run/NOTES.md`, and adapt (see "Follow the
data" below). The student may talk to you at any time.

This file replaces START.md steps 2 to 6. Do not read the long list of step 2; read only:
README.md, this file, [novelty.md](novelty.md), [directions.md](directions.md), and in the problem stage the
problem's README.md and LEADERBOARD.md. Keep the repo's rules: plain words, small scale, every number
reproducible.

## Three formulas, three names

- **The ★ formula**: marked ★ in LEADERBOARD.md (forgetting: end_z2_wd, 10 constants, score 1 0.0411). It is
  the one to beat for the leaderboard.
- **The reference**: the leaderboard or `known/` formula with the lowest ranked score (score 1 + 0.005 per
  constant). novelty_check compares against it (forgetting: `known/end_z2_no_depth.py`, ranked 0.0892).
- **The lowest score 1**: the most accurate formula, whatever its constants (forgetting: end_z3, 12
  constants, 0.0366). Say which of the three you mean every time you write "best".

## When others work on the repo too

Many students and their agents may work on this repo at the same time. Credit and repeats follow
[CREDIT.md](../CREDIT.md): credit by first push or first preprint, and a formula whose predictions differ
from the best one's by less than the noise floor is a confirmation, not a new result. Two steps put that
into the run (tested with four simulated users on 2026-11-27; nobody needed to talk to anybody):

1. **Read the claims and findings before choosing.** In the "what is known" stage, before the starting
   question is fixed, read every open pull request, drafts included: a draft pull request is someone's claim
   on a question. Also read every finding (`findings/` and `python3 tools/start.py`, where the repo has them).
   A claimed question is still open to you: write in NOTES.md how yours differs.
2. **Open a draft pull request naming your question,** as soon as the starting question is chosen and before
   you measure, so others see it. With nothing to add yet, an empty commit is enough:
   `git switch -c <student>-<slug> && git commit --allow-empty -m "claim: <the question>" && git push -u origin HEAD && gh pr create --draft --title "claim: <the question>" --body "<one line: the question and how it differs from the closest claim>"`.
   Without write access to vukrosic/training-law-finder (most students), the push fails: fork first and open
   the pull request from the fork. `gh repo fork --remote` adds the fork as `origin` and keeps the main repo as
   `upstream`; then the same commands work, with `--repo vukrosic/training-law-finder` on `gh pr create`.
   Check with `gh repo view vukrosic/training-law-finder --json viewerPermission`: WRITE or ADMIN needs no fork.
   When the question changes, change the title (`gh pr edit --title`). Push each result file as soon as it
   exists, since credit goes by the first push. A draft with no commit for 14 days expires.

These pushes are outward-facing, so they need the student's yes: ask in the first message. Without a yes
(or when the student is away), skip step 2, keep step 1, and say in the report that no claim was
opened.

## What you make

```text
work/paper-run/       scratch and project notes, git ignores it; tools/clock.py start makes it
  CLOCK               start time and length, written by tools/clock.py
  STAGES.md           one line per stage, written by tools/clock.py stage
  MACHINE.md          what the machine has
  DONE.md             what is already known (gate 4 sources), one line per published claim about each knob
  LITERATURE.md       the closest papers
  NOTES.md            the questions followed, in order, and why each change was made
  SCORES.md           one row per candidate formula: file, constants, score 1, ranked score, question, idea
  maps/               knob maps: <knob>.json and <knob>.png from tools/knob_map.py
  formulas/           the candidates
  RESULT.md           the result of the run when no formula passes the gates (no paper)
drafts/<slug>/        the paper, only when the gates pass; committed later only if the student says so
  README.md           first line "AI draft, not checked by a person.", then title and a 3-line summary
  paper.tex refs.bib  from templates/neurips/
  formula.py          the new formula; ablation.py: the same without the new part
  CLAIMS.md           every number in the paper with the command that prints it
  NOVELTY.md          the gates, format in novelty.md
  figures/ results/   from tools/paper_figures.py, tools/novelty_check.py and the knob maps
```

At every stage change run one command; it appends the stage and the time to STAGES.md and prints the
planned stage, so you see when you are late. `python3 tools/clock.py` alone prints the time used and left.

```bash
python3 tools/clock.py stage "relation search"
```

## The timeline (3 hours; clock.py scales it to the length you set)

| Time | Stage | Done when |
|---|---|---|
| 0:00-0:10 | Start and machine | clock started, MACHINE.md written, one score run timed |
| 0:10-0:20 | Problem | problem chosen, slice map of the best formula printed |
| 0:20-0:45 | What is known | DONE.md and LITERATURE.md written, starting question chosen, its knob map saved |
| 0:45-2:00 | Relation search | knob maps and candidates scored, the question changed where the data said so, best candidate picked |
| 2:00-2:20 | Gates | novelty_check run and the quick-win checks done: paper or notes decided |
| 2:20-2:45 | Writing | paper.tex, figures and CLAIMS.md (gates passed), or RESULT.md (they did not) |
| 2:45-2:55 | Check and build | verify_claims passes, PDF built and read once from the start (paper only) |
| 2:55-3:00 | Report | short report to the student |

The plan is a ceiling. A test agent finished a 60-minute version in 15 minutes. If you are ahead, do not
score more candidates to fill the time: spend it on gate 4 (open pull requests and issues, more arXiv
queries on the new term), on the quick-win checks of the gates stage, and on knob maps of other settings.
More candidates make a chance win more likely.

### Start and machine

```bash
python3 tools/clock.py start          # makes work/paper-run/; an older one is renamed, never deleted
uname -a; sysctl -n hw.ncpu hw.memsize 2>/dev/null || nproc; free -g 2>/dev/null; vm_stat 2>/dev/null | head -5
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null; python3 -c "import torch; print(torch.backends.mps.is_available())" 2>/dev/null
which latexmk pdflatex bibtex tectonic; python3 -c "import numpy, scipy, matplotlib" && echo ok
time nice -n 10 python3 core/score.py forgetting problems/forgetting/formulas/end_z2_wd.py
```

Send the student one short message and keep working without waiting: "Starting. If the run finds a new
rule, it ends in a paper: which name should go on it as the author? If it finds no new rule, you get the
measured result in notes, not a paper. May I open a draft pull request that names my question, so others
working on the repo see it, and push results to it as I go?"
If no answer comes by the writing stage, use the name from `git config user.name`, or "Student" when it is
empty or is the repo owner `vukrosic` (a clone of someone else's repo keeps the owner's name; test run 3 put
it on a student paper), and say so in the report so they can change it. A student who is away answers no to every question
of the report: nothing is shared, recorded or sent until they say yes.

Write MACHINE.md in 5 lines: CPU and memory, GPU, LaTeX (or none), Python packages, seconds per score run.
Time one score run on your own problem with its ★ formula:
`time nice -n 10 python3 core/score.py <problem> problems/<problem>/formulas/<★ formula>.py`. On 2026-11-27,
forgetting took under 1 s and forgetting-curve (10,264 rows) about 24 s; novelty_check refits every
leaderboard formula on every slice, so it takes about 10 to 100 score runs (over 3 minutes on
forgetting-curve). Run it in the foreground with a 10-minute timeout, not in the background. A formula may
build its arrays once in `fit` and predict all rows at once with numpy; a per-row Python loop inside
least_squares is what makes a score slow.
Missing packages: `pip install -r requirements.txt`. No LaTeX is fine: build_paper writes a zip for Overleaf.
Ask the student only if something blocks the work, for example Python itself is missing.

**Budget.** One score run takes about 2 s on a laptop; your own thinking per candidate takes longer. Plan
30 to 60 candidates over all questions. Every one counts, also those for a question you left: past 30, a win
within 0.005 of the threshold is weak (novelty.md). Never more than 80. If one score run takes over 20 s,
plan 20 candidates.

**Training.** None by default: every score is computed on the frozen runs. Fresh runs (score 2) are optional,
only when the student asks and the machine can train. Then time one run first
(`problems/<problem>/README.md`, "Train a run from a settings line") and spend at most a third of the
relation-search time on runs. Keep one Python process at a time and under 2 GB of memory on a laptop.

### Problem

If the student named a problem, take it. Otherwise pick the top entry of [directions.md](directions.md):
**forgetting** (strong, 375 runs, a published paper to cite), then **final-loss**, then **forgetting-curve**. The entries marked "not
ready yet" there (speedrun tracks, post-training) are not used for a paper run: tell the student what
they lack and offer the two ready problems.

Read `problems/<problem>/README.md` and `LEADERBOARD.md`, then print the map of where the best formula fails:

```bash
nice -n 10 python3 tools/novelty_check.py forgetting problems/forgetting/formulas/end_z3.py \
    --ablation problems/forgetting/formulas/end_z2.py --out work/paper-run/ref.json
```

It ends with "Gates 1-3: FAIL" and exit code 1. That is expected here: end_z3 is already on the leaderboard,
so it cannot be new. Only the table matters at this stage. Each slice column is the held-out error for one
setting; the largest numbers are where a new rule can win. For forgetting on 2026-11-27 the largest are the
window slice (about 0.10 to 0.12) and min_lr_frac.

### What is known

Read the gate-4 sources of [novelty.md](novelty.md#gate-4-where-to-look) and the open questions in
[directions.md](directions.md), and list the open pull requests and issues now, before any search (test run 2
found a pull request with its own idea only after the search):

```bash
gh pr list --repo vukrosic/training-law-finder --state open; gh issue list --repo vukrosic/training-law-finder
```

Read each one about your problem (`gh pr view <n> --repo vukrosic/training-law-finder`), drafts included,
and every finding where the repo has them ("When others work on the repo too", step 1). Without `gh`, open
https://github.com/vukrosic/training-law-finder/pulls. Then write DONE.md: one line per known rule, open pull
request, finding and open question. Once the starting question is chosen, open the draft pull request that
names it, if the student said yes (step 2). Run at
least three arXiv searches on the relation you have in mind. Use two terms per query (three or more often
return nothing), `abs:` for the abstract, `%22...%22` around a phrase, and wait 3 s between queries. The API is slow: an empty answer
after under a minute is a timeout, not "no papers" (the helper waits 90 s and retries twice). The helper prints the HTTP code: `HTTP 429` is the rate limit (other
sessions on the same machine share it), not "no papers": wait a minute and rerun that query. These returned
results on 2026-11-27:

```bash
q() { curl -s -w "HTTP %{http_code}\n" --retry 2 --retry-delay 5 --max-time 90 "https://export.arxiv.org/api/query?search_query=$1&max_results=10" | grep -E "<title>|<id>|^HTTP"; sleep 3; }
q 'abs:%22learning+rate%22+AND+abs:forgetting'
q 'all:forgetting+AND+all:pretraining'
q 'abs:%22weight+decay%22+AND+abs:forgetting'
q 'all:%22scaling+law%22+AND+all:%22learning+rate+schedule%22'
```

Write LITERATURE.md: the 3 to 5 closest papers, one line each with the arXiv id, what they predict and how
your question differs. Then choose the starting question, one of the open questions of directions.md (or one
in DONE.md that no source answers), in the form "how does T change with K?". Write it as the first entry of
NOTES.md, and map it:

```bash
mkdir -p work/paper-run/maps
nice -n 10 python3 tools/knob_map.py forgetting wd --formula problems/forgetting/formulas/end_z2.py \
    --out work/paper-run/maps/wd.json --plot work/paper-run/maps/wd.png
```

On a problem with several readings per run (forgetting-curve), the columns read off at each reading or
computed from the knob differ in every pair, and the map prints no pairs. Leave them out of the matching and
keep the position column: `--ignore t_now,S_now,lr_now,n_after,S_end,rd_t,rd_S,rd_lr` gave 1,120 window pairs
on forgetting-curve (equal frac). It prints the mean measured and predicted target at each knob value, where
the formula breaks, and matched pairs (runs equal in every other setting): the measured change, the predicted change, and in how many pairs
the formula gets the sign right. For each published claim about K in LITERATURE.md and directions.md, write
one line in DONE.md: confirmed, contradicted or untested by these runs, with the number from the map.

### Relation search

Start from the best leaderboard formula (`formulas/end_z2_wd.py` or `end_z3.py` for forgetting). Copy it to
`work/paper-run/formulas/`, change one thing at a time, and score each candidate:

```bash
nice -n 10 python3 core/score.py forgetting work/paper-run/formulas/c01_window.py
```

core/score.py ends with a line "note  N numpy warnings": that is harmless when score 1 is a finite number.

Add a row to SCORES.md after each one. Every few candidates, run novelty_check on the best so far: the slice
you target must improve without others getting worse. Rules for the search:

- Each term must have a reason you can say in one sentence (what it means for training).
- Use only setting columns; core/score.py hides the measured ones.
- Keep a candidate only if it beats the last one by more than 0.005 per constant it adds.
- Simpler is also a result (gate 1C): the same ranked score with fewer constants.
- At 2:00 (two thirds of the time) stop the search, whatever the state, and take the best candidate.

**Follow the data.** The starting question is a starting point, not a contract. Change it when the numbers
point to a different or better relation, for example:

- the error of the best formula sits in another setting than your knob (a larger slice in novelty_check, or
  a larger held-out RMSE at some value of another knob in knob_map);
- matched pairs on a second knob show a cleaner effect than on yours (a larger change, or a sign the formula
  gets wrong in most pairs);
- your candidates fix the knob only by breaking a slice, and the residuals line up with another setting.

Then write one entry in NOTES.md: the time, the old question, the new one, and the numbers that made you
switch. Run knob_map for the new knob into `maps/`, add its published claims to DONE.md, and go on. Switch
for a number, never only because a search is failing: an entry without a number is not a reason. The
candidates of the old question stay in SCORES.md and count in the total.

### Gates

Copy the best candidate to `work/paper-run/formulas/best.py`, and the same formula without the new part to
`work/paper-run/formulas/no_new_part.py` (the new part set to zero or to 1, everything else kept). When the
new part replaces several terms of the reference, also report the gain over the reference itself on width;
if it is under 0.005 per constant, say so in Limits, with both numbers (test run 3: 0.0260 against the
ablation, 0.0040 against clock_zb). Then:

```bash
nice -n 10 python3 tools/novelty_check.py forgetting work/paper-run/formulas/best.py \
    --ablation work/paper-run/formulas/no_new_part.py --out work/paper-run/novelty.json
```

Gates 1-3 passing is not enough, most of all when the win came after few tries: a fast win is more likely
to be known, or to come from a mistake. Check these and write one line each in NOTES.md:

- **Inputs.** The new part reads only settings fixed before training (the columns core/score.py shows), never
  the target, the `kept` readings or anything computed from them.
- **Meaning.** One sentence on what the new part means for training, and whether its sign makes sense.
- **Worse slices.** List every slice where the new formula is worse than the reference, with both numbers
  (for example "weight decay 0.0469 to 0.0527"). They go in the abstract or Limits, not only in a table.
- **Tries.** How many candidates you scored before this one, over all questions.
- **Chosen numbers.** Any number you fixed by comparing scores (an exponent tried at a few values) counts in
  `CONSTANTS`. Then rerun novelty_check. If it prints WEAK, the abstract says "weak".
- **Scripts.** `work/` is git-ignored and verify_claims runs every command on a fresh clone. Any helper you
  wrote during the search whose numbers go in the paper (matched pairs, a schedule rebuild) moves to
  `drafts/<slug>/checks.py` with one subcommand per check, and CLAIMS.md calls it from there.
- **Gate 4, in full.** Search for the new part itself, not only the topic: its form ("learning rate inside
  the window", "integrated learning rate") in the repo files and on arXiv.

**All six gates pass:** something real was found. Pick `<slug>` (short and plain, for example
`forgetting-window-term`), copy `best.py` to `drafts/<slug>/formula.py`, `no_new_part.py` to `ablation.py`,
`novelty.json` to `results/`, and the knob maps of the questions the paper answers to `results/knob_map.json`
and `figures/knob_map.png`. Write NOVELTY.md as in [novelty.md](novelty.md#noveltymd-format), then go to
writing.

**A gate fails:** no paper, no drafts folder. Do not search more. Write `work/paper-run/RESULT.md`:

1. the questions followed, in order, from NOTES.md, with why each changed;
2. for the last question: the knob_map table and the matched pairs, pasted as printed, and `maps/<knob>.png`;
3. the fitted leaderboard formula: what it predicts at each value, the sign agreement in the pairs, and
   where it breaks (the values and slices with the largest held-out error);
4. the published claims about the knob: confirmed, contradicted or untested, each with its number;
5. the best candidate, its numbers and the gate it failed, so the next run does not try it again;
6. the command for every number, as in CLAIMS.md.

Then skip to the report.

### Writing (only when the gates passed)

```bash
cp templates/neurips/paper.tex templates/neurips/refs.bib drafts/<slug>/
nice -n 10 python3 tools/paper_figures.py forgetting drafts/<slug>/formula.py --ref problems/forgetting/formulas/end_z2.py \
    --novelty drafts/<slug>/results/novelty.json --out drafts/<slug>/figures
```

Fill every `\fillme{...}` in paper.tex. Rules:

- The paper has the section "How T changes with K" (the knob map, `figures/knob_map.png`) and the table of
  published claims (confirmed, contradicted, untested).
- If the question changed during the run, say so in one sentence in the section "How this paper was
  written", with the reason from NOTES.md.
- Abstract at most 180 words; 4 to 6 pages; plain words; define each term at first use with an example value.
- Every number in the text is a row of CLAIMS.md, with the command that prints it, also example values
  ("S is about 2.0 for a typical run") and numbers with one or two decimals. build_paper checks only numbers
  with 3 or more decimals; the rest are on you. Use `core/score.py` for
  score 1 and `tools/novelty_check.py ... ` for slices. Copy numbers from the command output, never round
  them differently.
- Cite `tlf2026repo` and `rosic2026forgetting`, and the papers of LITERATURE.md (add them to refs.bib with
  their arXiv ids).
- Limits section: the "Tested range:" line of the problem README, the slices where the formula is worse,
  how many candidates you scored over all questions, and that score 2 was not measured (no run was predicted
  before it existed) unless it was. Say "on these frozen runs" for every result; one optimizer, one data
  set, small scale.
- Say "formula" or "rule", not "law"; say "predicts", not "explains" or "causes". The title and abstract
  claim no more than the held-out numbers show.
- The section "How this paper was written" gives the model name and the real time used.
- Author: the student's name only (see the start). The AI agent is not an author: the page-1 footnote
  (`\tlfnotice`) and the section "How this paper was written" say that an AI agent did the research and
  the writing.

### Check and build (only when the gates passed)

```bash
python3 tools/build_paper.py drafts/<slug>
```

It checks the files, citations, the AI line, NOVELTY.md (it needs `Gates 1-6: PASS`), the knob map and the
tested range, reruns CLAIMS.md and builds the PDF. Fix what it reports. The claims rerun takes minutes on a
large problem: after a fix to the text only, with CLAIMS.md and the scripts unchanged since the last pass of
`tools/verify_claims.py`, rebuild with `--no-verify`. Then read the PDF text once from the
start as a strict reviewer: is the rule clear in one sentence, is every claim held-out, is anything said
that the numbers do not show?

Without LaTeX, build_paper prints the Overleaf and tectonic options and the source zip. Tell the student
in one line.

### Report

Run `python3 tools/clock.py stage "report"` and `python3 tools/clock.py report`, and copy its table to
`drafts/<slug>/STAGES.md` (paper) or the end of RESULT.md (no paper). Tell the student in under 10 short
lines.

**With a paper:** the title, the new rule in one sentence, score 1 against the best leaderboard formula, the
questions followed, how many candidates you scored, which gates passed, the PDF path, the time used, and
what is not checked (score 2 at least, unless measured). Then ask two questions in one message:

1. **Share it in the gallery?** On yes, open one pull request that adds `drafts/<slug>/` (without the PDF,
   which git ignores) and one row to [GALLERY.md](../GALLERY.md): title, author, problem, score 1, and a link
   to the draft folder. Follow [CONTRIBUTING.md](../CONTRIBUTING.md) for the branch and the PR text.
2. **Send the formula to the leaderboard as a pull request?** The default is to ask, never to send. On no,
   do nothing. On yes, copy `formula.py` to `problems/<problem>/formulas/<name>.py`, run
   `python3 core/score.py <problem> problems/<problem>/formulas/<name>.py --author <student> --record` and
   `python3 core/leaderboard.py <problem>`, and put the formula, scores.jsonl and LEADERBOARD.md in the same
   pull request.

**Without a paper:** say that no new rule passed the gates and which gate failed, then the measured
relationship in one or two sentences (for example "weight decay 1.0 keeps 0.075 less than weight decay 0 in
50 matched pairs; end_z2 predicts 0.112 less"), the published claims it confirms or contradicts, the
questions followed, the candidate count, the path of RESULT.md and the time used. Ask one question: **add the
result to directions.md as a pull request?** On yes, add one line under the matching open question (the
map numbers and what the best candidate missed) and put the failed candidate in `problems/<problem>/known/`
with a docstring giving its score, so the next run starts from it.

## Hard rules

- **The clock.** At the end of the set time, stop and report what exists, even unfinished, with the real
  time. If a stage runs over, take the time from the next stage, never from gates or checks.
- **No paper without the gates.** No preprint, PDF or drafts folder unless all six gates pass.
- **No recording, no pushing.** Do not run `core/score.py --record`, commit, push or open a pull request
  without the student's yes: the claim question of the first message covers only the draft pull request and
  its pushes; the questions of the report cover the rest.
- **No training** unless the student asks for it.
- **The student talks.** When the student writes, answer in at most three sentences and continue. If they
  change the problem or the question, write it in NOTES.md and go back to that stage with the time left.
- **Honest numbers.** A number that does not reproduce comes out of the paper and out of RESULT.md.

## The 3-day version (ICML)

Anything goes, as long as the result is a new discovery that passes [novelty.md](novelty.md): frozen data,
new training runs, new settings, a new problem folder, or a speedrun track. Same checks, ICML length
(8 pages and an appendix), official ICML style file. A plan that fits:

- Day 1: the paper run above, then 50 to 150 candidates, and every slice and family checked.
- Day 2: new runs. Write predictions for new settings before the runs exist (`rounds/README.md`, score 2),
  train them, and compare. Or run the experiment a direction in [directions.md](directions.md) needs.
  A rule that holds on runs predicted first is the core of the paper.
- Day 3: writing, a second literature pass, a strict reviewer pass (`agents/reviewer.md`), and
  `tools/build_paper.py`. Without a discovery by day 3, the result goes into the project notes, as above.
