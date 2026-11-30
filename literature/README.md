# Literature

`papers.jsonl` lists every paper an agent or a person has read for this repo. One JSON object per line:

| field | meaning |
|---|---|
| `id` | `arXiv:2406.11813`, or `doi:...`, or `s2:<Semantic Scholar id>` when there is no arXiv id |
| `url` | the abstract page |
| `title` | the paper's title |
| `year` | year of first posting |
| `one_line` | what it shows, in your own words (never a copied abstract) |
| `formula` | its main formula in plain text, or `""` |
| `topics` | short tags, for example `forgetting`, `schedule`, `batch`, `muon` |
| `claims` | the `CLAIMS.md` ids it bears on, for example `["C04"]` |

## Rules for agents

- Search the file with grep before you search the web:
  `grep -i "forgetting" literature/papers.jsonl`, `grep '"C04"' literature/papers.jsonl`,
  `grep 'arXiv:2406.11813' literature/papers.jsonl`.
- Add every new paper you read, one line each, even when it turns out not to match.
- Check for the same `id` before you add a line. If the paper is there, add your claim id to its `claims` list instead.
- No PDFs in the repo and no copied abstracts.
- Keep the file valid: `python3 -c "import json; [json.loads(l) for l in open('literature/papers.jsonl')]"`.

## Question maps

One Markdown file per question of [TREE.md](../TREE.md): every published claim found for that question and its
status on our runs. Read the file of your question before any formula search; its job is to stop an agent from
reporting a known result as new. Settled findings go to [CLAIMS.md](../CLAIMS.md), and every paper a file
cites belongs in `papers.jsonl` too. On 2026-12-01, 88 of the 123 arXiv ids cited in these files were not in
`papers.jsonl` or CLAIMS.md yet; add a line for each one you read.

### What a file holds

1. **Published claims.** One row per claim: the paper (arXiv id, year), the claim in one sentence, the
   formula if the paper gives one, and a status.
2. **Compare against.** The 2-3 published results that any new work on the question must be compared
   with, on the same runs and the same split.
3. **What nobody has answered.** Gaps that the listed papers leave open. A gap is a fair target under
   [agents/novelty.md](../agents/novelty.md).
4. **Searches run**, with the date, so the next agent knows how old the file is.

### Status values

| Status | Meaning |
|---|---|
| confirmed by our runs | we scored or checked the claim on our runs and it holds; the score or the command is given. Finding it again is not new. |
| contradicted | we checked it on our runs and it fails there; the number is given. Saying so again is not new, explaining why is. |
| untested | nobody has checked it on our runs. Testing it is a fair first task: score it, then change the status here. |

"Our runs" are small models (widths 24 to 2048) trained mostly with Muon. A published claim made for Adam
at large scale can fail here without being wrong there; a "contradicted" row says where it was tested.

### How the files were made (2026-11-27)

For each question, one or two search agents ran arXiv searches over all years and again over December
2025 to November 2026, and returned at most 15 papers each. The id, title and abstract of the papers in
each claims table were then read again on the arxiv.org abstract pages; each file says which papers only
the search agent read. Claims come from abstracts: check the paper's own tables before you build on its
numbers.

Scripts that produce the numbers quoted in the files are in [checks/](checks/). Each prints its result in
seconds and trains nothing. `steps_clock.py` and `annealing_law.py` are formula files for
`core/score.py`; `curve_shapes.py` and `first_looks.py` read the run tables directly.

### Checks of single claims

| Date | Claim checked | Answer | Where |
|---|---|---|---|
| 2026-11-27 | Question 2: the learning-rate sum after the fact window is the clock of the whole forgetting curve | partly published: the clock is in Bergsma et al. 2509.25380 (theory), Tissue et al. 2408.11029 (loss) and Feng et al. 2601.03938 (replay timing); a fitted curve for facts is not found | [forgetting-curve-over-time.md](forgetting-curve-over-time.md), section "Check, 2026-11-27" |

### Keeping a file current

- Search again when the file is older than a month, or before any paper is written. Add new rows; do not
  delete old ones.
- When you test a claim, change its status and add the score and the exact command.
- When your own result is published or merged, add it as a row with the status "confirmed by our runs".
