# Novelty checklist for a formula paper

A paper from this repo reports one new relation, "how target T changes with knob K", as a formula that
passes the six gates below; this file says what counts as new and what does not. A paper is written only
for something real: `tools/build_paper.py` builds one only if `NOVELTY.md` (in `drafts/<slug>/`, format at
the bottom of this file) says `Gates 1-6: PASS`. When a gate fails there is no paper: the measured map of
T against K, the fitted leaderboard formula, where it breaks and the published claims it checks go into
the project notes (`work/paper-run/RESULT.md`, see [paper-run.md](paper-run.md)).

The biggest risk is presenting work that is already done as new. When in doubt, it is not new.

## The six gates

Gates 1-3 are computed by one command:

```bash
python3 tools/novelty_check.py <problem> drafts/<slug>/formula.py --ablation drafts/<slug>/ablation.py \
    --out drafts/<slug>/results/novelty.json
```

`ablation.py` is the new formula with the new part removed (the term set to zero, or the old form put back).
When the new part replaces several terms of the reference, gate 3 uses that ablation, and the paper also
states the gain over the reference itself on width; under 0.005 per constant it goes in Limits. A candidate
that passes only gate 1C (fewer constants, no better score) needs no ablation drop: it adds nothing to remove.
"Leaderboard" means every formula in `problems/<problem>/scores.jsonl` plus the reported variants in
`problems/<problem>/known/`. A "slice" holds out one value of one setting at a time: width (that is score 1),
layers, steps, peak learning rate, weight decay, window and so on. The **reference** is the leaderboard or
`known/` formula with the lowest ranked score, not the ★ formula: for forgetting it is now
`known/end_z2_no_depth.py` (9 constants, ranked 0.0892).

| Gate | Passes when | Checked by |
|---|---|---|
| 1. Better | **A** ranked score (score 1 + 0.005 per constant) at least 0.002 below the best leaderboard formula, and no other slice more than 0.01 worse; or **B** one slice with 2 or more held-out groups at least max(0.01, 15% of the best leaderboard error on it, 0.005 per extra constant) better than every leaderboard formula, without hurting any slice; or **C** fewer constants than the reference, a ranked score no worse, and no slice hurt | novelty_check |
| (weak) | the gate that passed did so by less than 0.002 past its threshold; novelty_check prints WEAK, and build_paper then requires "weak" in the abstract | novelty_check, build_paper |
| 2. Not a repeat | the mean in-sample prediction gap to every listed formula with the same or fewer constants is at least the noise floor ([CREDIT.md](../CREDIT.md)); under it, the formula is a repeat (a confirmation). Matching a formula with more constants is a simplification and counts as new | novelty_check |
| 3. The new part matters | removing it costs at least 0.005 per constant it adds, on width (gate 1A) or on the slice it fixes (1B) | novelty_check |
| 4. Not already known | none of the sources below reports the same rule with a number; you searched the literature and wrote `LITERATURE.md` | you |
| 5. Claims reproduce | every number in paper.tex is a row of `CLAIMS.md`, and `python3 tools/verify_claims.py drafts/<slug>` passes | verify_claims |
| 6. Limits stated | paper.tex states the tested range from the problem README, the slices where the formula is worse, and how many candidate formulas were tried | you, and build_paper for the range |

## What does not count as new

- **Refitting the constants** of a known formula, or rewriting it in another form that gives the same
  predictions (gate 2 catches this: ln(a) + ln(b) for ln(ab), a constant moved into another, a reparameterization).
- **A win only in-sample.** Every claim is held-out: score 1 or a slice from novelty_check.
- **A fixed number chosen by comparing scores** (for example an exponent tried at 1, 3/4 and 1/2) is a fitted
  constant: count it in `CONSTANTS`. Only numbers fixed before any score was seen (a normalizer such as 8e-3,
  a number from a paper) are free.
- **A slice with one held-out group.** If a setting has two values and one holds more than 2/3 of the rows
  (window: A has 275 of 375), only the small group is held out. That is one test, not a pattern, so it cannot
  pass gate 1B; a term for that setting has to win on width (gate 1A or 1C). It still counts for "no slice
  hurt": a candidate more than 0.01 worse on it fails gate 1.
- **A term that buys less than 0.005 per constant** on width or on the slice it is for.
- **A win on a group of fewer than 5 rows.** novelty_check never holds such groups out; do not quote them.
- **Using a measured column** (one that is read from the run, not set before it). `core/score.py` hides them; do
  not read them back from the rows file.
- **Choosing the grouping after the fact.** Report every slice novelty_check prints, not the ones that look good.
- **Dropping rows, editing the data or changing the scorer.** The frozen data and `core/score.py` stay as they are.
- **A rule already reported with a number** in any source of gate 4, even if no formula file exists for it.
- **One of many tries passed by chance.** Say in the paper how many candidates you scored, over every question
  you followed. If you scored more than 30 and the win is within 0.005 of the threshold, call it weak.

An item that is only listed as an **open question** (no number, no formula) is a fair target. Cite where it is
listed as open and say that this paper answers it.

## Gate 4: where to look

Read all of these before the formula search starts, and write what each already reports to `work/paper-run/DONE.md`:

1. `agents/directions.md` (open gaps) and `problems/<problem>/README.md`, sections "Known open parts" and "Published work to beat".
2. `problems/<problem>/LEADERBOARD.md` and the docstring of every file in `problems/<problem>/formulas/` and `known/`.
3. For forgetting: `drafts/forgetting-rules/paper.tex` (the published paper, Zenodo DOI 10.5281/zenodo.24575889)
   and `drafts/forgetting-rules/NEXT-STEPS.md`. For other problems: any folder in `drafts/` or `papers/` about it.
4. `IDEAS.md`, `CLAIMS.md`, and the open pull requests and issues: `gh pr list --repo vukrosic/training-law-finder --state open`
   and `gh issue list --repo vukrosic/training-law-finder` (skip if `gh` is missing, and say so in NOVELTY.md).
5. The literature: at least three arXiv searches on the rule (`https://export.arxiv.org/api/query?search_query=...`),
   plus the papers in `templates/neurips/refs.bib`. Write the closest 3 to 5 papers to `LITERATURE.md`, one line
   each: what they predict and how the new rule differs.

### Known for the forgetting problem (2026-11-27)

These are reported with numbers. Finding them again is not new.

- Facts fade with the learning-rate sum after them (S), not with steps; the end-of-run formula end_z2
  (10 constants, score 1 0.0441), end_z2_wd (10 constants, 0.0411, ★) and end_z3 (12 constants, 0.0366).
- The depth term can be dropped: 9 constants, score 1 0.0442 (`known/end_z2_no_depth.py`).
- Lower learning rate after the facts keeps more; a constant schedule multiplies r by 1.73.
- A higher peak costs less than its size, least in small models (rule 4 of the paper).
- Weight decay speeds forgetting (rule 5); later facts are kept more (rule 6, the direction only).
- A batch term `-0.359 * ln(batch/64)` on the onset halves the error on batch-96 rows (few rows).
- The share of the schedule spent below half the peak helps on three blind runs.
- Published: the cumulative weight decay of Bordt et al. 2025 (`formulas/cum_wd.py`, a bound, score 1 0.8012),
  the power law in steps of Chang et al. 2024, and the learning-rate moving average of Bergsma et al. 2026.
- Picking the run with the lowest S finds the best schedule as often as the formula (NEXT-STEPS check 5).

- Merged pull request 15 (`formulas/end_z2_wd.py`, now ★): end_z2 times the product of (1 - lr × wd) after the facts, about exp(-wd × S): score 1
  0.0441 to 0.0411 with no new constant. The same factor with the linear weight-decay and depth terms removed
  (8 constants, 0.0433) fails gate 1 on the steps and window slices.

Also read [CLAIMS.md](../CLAIMS.md): each claim there is reported with a number, so finding it again is not new.

Open with no formula yet (fair targets): the open questions in [directions.md](directions.md), first of all why
weight decay 1.0 and the window are still missed, and the window position.

When a draft reports a formula that is not added to the leaderboard, add it to `problems/<problem>/known/`
so the next search does not report it again.

## NOVELTY.md format

```markdown
# Novelty: <title>

Problem: forgetting. Candidates scored: 23. Searched: 2026-11-27 14:05.

## Gates 1-3
<paste the table and gate lines printed by tools/novelty_check.py>

## Gate 4: not already known
- Repo sources read: problems/forgetting/README.md, LEADERBOARD.md, formula docstrings, known/, the
  published paper, NEXT-STEPS.md, IDEAS.md, open PRs and issues (list them or say none).
- Closest repo item: <item> - how this differs.
- arXiv searches: "<query 1>", "<query 2>", "<query 3>". Closest paper: <title, arXiv id> - how this differs.

## Gate 5: claims
tools/verify_claims.py: <N> of <N> claims reproduce.

## Gate 6: limits
Tested range sentence, the slices where the formula is worse, the number of candidates: all in Section Limits.

Gates 1-6: PASS
```

Write `Gates 1-6: PASS` only when every gate passed. When one fails, there is no NOVELTY.md and no paper:
write the gate that failed and the best candidate's numbers in `work/paper-run/RESULT.md`, as
[paper-run.md](paper-run.md) says. A weak win is not dressed up as a paper to have one.
