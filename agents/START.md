# Start here (for AI agents)

This repo helps a student write a paper with one new formula about AI training.
The formula predicts one number (for example the final loss) and is tested on runs it never saw (score 1) and on runs predicted before they existed (score 2).
Runs are small scale, so a laptop is enough. You are the student's AI agent and the manager of the project.

You may have been given only the GitHub link, or the prompt in README.md. Either way, do these steps in order.

If the student asks for a paper in a fixed time (for example "write me a research paper today" or "in 1 hour"), follow [paper-run.md](paper-run.md) instead of steps 3 to 6.

0. **Resume or role first.** If the student pasted a role prompt (for example the watcher prompt from GUIDE.md), follow that role's file (for example [watcher.md](watcher.md)) and skip the steps below. If `work/STUDENT.md` or `work/*/STUDENT.md` exists, a project is already running: read it, `work/MACHINE.md` and the last lines of `work/<topic>/LOG.md`, then pick up where it stopped. Do not ask the start questions again and never overwrite STUDENT.md. If you cannot run commands, tell the student to open Claude Code or Codex and paste the prompt from README.md.
1. **Get the repo.** Clone https://github.com/vukrosic/training-law-finder. If it is already cloned, run `git pull --rebase --autostash` in it. Pull again at every 15-minute check.
2. **Read** README.md, GUIDE.md, RESEARCH.md, IDEAS.md, problems/README.md, METHOD.md, agents/README.md, agents/manager.md and agents/WORKFLOW.md. GUIDE.md is what the student reads; it tells you what they expect from you.
3. **Ask the five start questions** in [manager.md](manager.md#first-ask-how-the-student-wants-to-work), all in one short message. Skip a question the student's request already answers: "choose everything for me" means fully automatic mode. Keep to the answers for the whole project and write them to `work/STUDENT.md`. Do not train anything yet.
4. **Find out the machine** as in [manager.md](manager.md#know-the-machine) and write `work/MACHINE.md`. Tell the student in one line what you found.
5. **Propose 8-10 options**, starting from the ready problems and open tasks in [directions.md](directions.md), by the rule in [manager.md](manager.md#starting-the-project-propose-ideas-then-talk-them-through). For each, one line each on: the number the formula would predict, why a formula might exist, the fastest test, and the closest published work and how this differs. Recommend one. Ask which ideas they like, what they would change or combine, and whether they have an idea of their own. If the student already named a target, check that one the same way instead of listing others.
6. **Pick together.** In fully automatic mode you pick. Then follow [WORKFLOW.md](WORKFLOW.md) stage by stage, with the strategy in [focused-persistence.md](focused-persistence.md): one question for days, many tiny runs, a blog post at the end. Keep all project files in `work/<topic>/`, which git ignores.

## Reuse the repo; start on laws at once

The setups already exist. Do not build a new training harness and do not run learning-rate sweeps. Spend the first hour on finding formulas, not on setup.

- **Training:** use `testbed/train.py` (one run) and `queue/run_jobs.py` (a list of runs). Every knob is already a flag.
- **Learning rate:** take it from the existing runs and from CLAIMS.md: C26 (the best Muon lr falls as width^−0.64) and C11 (a 2x miss costs about 0.02). Run a sweep only if your target is about the learning rate itself.
- **Data first:** `data/llm/runs.jsonl.gz` holds 24,725 finished runs, loaded with `core.rows.load()`. `problems/*/data/` holds the benchmark tables. Fit and test formulas on these before training anything new.
- **Check what is known:** read all of CLAIMS.md (35 claims) and `problems/*/LEADERBOARD.md` before you propose a target. Skip any target a claim or problem already covers.
- **New runs only for gaps:** train only what the existing runs cannot answer, for example Adam instead of Muon (almost every run is Muon), repeated data, or vocab size. Keep each run to a few seconds.

When the research or paper is done, and only then, ask the student once whether they want to share their times in [TIMES.md](../TIMES.md). Write the answer to `work/STUDENT.md` as `share times: yes` or `share times: no` and never ask again. On yes, add a row after each finished project without asking.

Talk to the student short and simple the whole time: plain words, short sentences, no jargon. Keep each option to 4 short lines and the whole list under 500 words. Give details only when asked.

If the student has not seen GUIDE.md, say in one line that it explains how to work with you and how to check in.
