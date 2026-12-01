"""Speedrun baseline: train a Snake agent with PPO until the environment-step budget is used, then report the mean
food eaten on the 256 fixed evaluation games.

    python3 train.py                    # from speedrun/tracks/rl-tiny/
    python3 train.py --budget 2e5       # shorter run, not a record
    python3 train.py --full-count       # also counts every op of every update on this device

Agent: a small conv net (two 3 x 3 convs, one hidden layer) with a policy head and a value head. PPO with clipping,
GAE, Adam, learning rate falling linearly to 0. 64 games run side by side; each game that ends starts again
with the next training seed (0, 1, 2, ..., always below eval.EVAL_SEED). The evaluation plays the most likely
action. Learning runs on the GPU (cuda or mps); on the cpu the conv backward pass is about 20x slower.

FLOPs are reported, not the budget. They use the lm-tiny counter (common/flops.py, every op charged): acting
(forward pass, sampling), the value of the last observation, advantages (GAE) and the learning steps, each counted
on the meta device.
"""
import argparse
import contextlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRACK = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(TRACK, "eval.py")):  # a copy in records/<run>/ finds the track folder
    TRACK = os.path.dirname(TRACK)
sys.path[:0] = [TRACK, os.path.join(os.path.dirname(os.path.dirname(TRACK)), "common")]  # env, eval, flops
import env  # noqa: E402
import eval as ev  # noqa: E402
import flops  # noqa: E402

BUDGET = 2e6  # the speedrun budget, in environment steps (README.md)
N_ENVS, N_STEPS = 64, 128  # 8192 steps per update
EPOCHS, MINIBATCHES = 4, 4
LR, GAMMA, LAMBDA, CLIP, ENT, VF, MAX_GRAD = 5e-4, 0.99, 0.95, 0.2, 0.01, 0.5, 0.5
MEM_GB = 1.2  # cap on GPU memory for this process


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(4, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc = nn.Linear(32 * env.SIZE * env.SIZE, 128)
        self.pi = nn.Linear(128, env.N_ACTIONS)
        self.v = nn.Linear(128, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, obs):
        h = F.relu(self.c2(F.relu(self.c1(obs))))
        h = F.relu(self.fc(h.flatten(1)))
        return self.pi(h), self.v(h).squeeze(-1)


def build():
    model = Agent()
    return model, [torch.optim.Adam(model.parameters(), lr=LR, eps=1e-5)]


def act(model, obs):
    """One acting step for all games: forward pass, a sampled action and its log-probability, the value."""
    with torch.no_grad():
        logits, v = model(obs)
        dist = torch.distributions.Categorical(logits=logits, validate_args=False)
        a = dist.sample()
        return a, dist.log_prob(a), v


def advantages(rew, val, done, last_v):
    """GAE over the N_STEPS x N_ENVS rollout; returns advantages and value targets."""
    adv = torch.zeros_like(rew)
    gae = torch.zeros_like(last_v)
    for t in reversed(range(N_STEPS)):
        nv = last_v if t == N_STEPS - 1 else val[t + 1]
        nonterm = 1 - done[t]
        delta = rew[t] + GAMMA * nv * nonterm - val[t]
        gae = delta + GAMMA * LAMBDA * nonterm * gae
        adv[t] = gae
    return adv, adv + val


def update_step(model, opts, obs, act, old_logp, adv, ret):
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # per minibatch
    logits, v = model(obs)
    logp_all = F.log_softmax(logits, -1)
    logp = logp_all.gather(1, act[:, None]).squeeze(1)
    ratio = (logp - old_logp).exp()
    pg = -torch.min(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv).mean()
    entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
    loss = pg + VF * F.mse_loss(v, ret) - ENT * entropy
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD)
    for o in opts:
        o.step()
    model.zero_grad(set_to_none=True)
    return loss.detach()


def make_inputs():  # the arguments of update_step after model and optimizers, for the FLOP count
    n = N_ENVS * N_STEPS // MINIBATCHES
    return (torch.zeros(n, 4, env.SIZE, env.SIZE), torch.zeros(n, dtype=torch.long), torch.zeros(n),
            torch.zeros(n), torch.zeros(n))


def count_update():
    """FLOPs of one update (rollout of N_STEPS acting steps, GAE, EPOCHS x MINIBATCHES learning steps) by the
    fast count on the meta device, the count of each part and the non-standard ops (the scatter_add in the
    backward pass of the log-probability gather is one; it is charged 1 FLOP per element written)."""
    def obs():
        return (torch.zeros(N_ENVS, 4, env.SIZE, env.SIZE),)

    def rollout():
        return tuple(torch.zeros(N_STEPS, N_ENVS) for _ in range(3)) + (torch.zeros(N_ENVS),)
    parts = dict(
        act=flops.fast_count_inputs(build, lambda m, o, x: act(m, x), obs),
        last_value=flops.fast_count_inputs(build, lambda m, o, x: m(x), obs),
        advantages=flops.fast_count_inputs(build, lambda m, o, *r: advantages(*r), rollout),
        learn=flops.fast_count_inputs(build, update_step, make_inputs))
    n = {k: v[0] for k, v in parts.items()}
    total = N_STEPS * n["act"] + n["last_value"] + n["advantages"] + EPOCHS * MINIBATCHES * n["learn"]
    return total, n, sorted({op for _, rep in parts.values() for op in rep["nonstandard"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--full-count", action="store_true",
                    help="also count every op of every update on this device (acting, GAE, learning, batching)")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(min(1.0, MEM_GB * 1e9 / torch.mps.recommended_max_memory()))
    torch.manual_seed(0)
    model, opts = build()  # built on cpu so the starting weights are the same on every machine
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_iters = int(args.budget // (N_ENVS * N_STEPS))
    steps = n_iters * N_ENVS * N_STEPS
    iter_flops, part, nonstandard = count_update()
    print(f"device {device}, params {n_params:,}, budget {args.budget:.3g} env steps, updates {n_iters}, "
          f"steps {steps:,}")
    print(f"FLOPs per update {iter_flops:.4g} (fast count, every op: acting {part['act']:.4g} per batch of "
          f"{N_ENVS} games, last value {part['last_value']:.4g}, advantages {part['advantages']:.4g}, "
          f"learning {part['learn']:.4g} per minibatch); non-standard ops {nonstandard or 'none'}")
    meter = flops.Meter() if args.full_count else None

    games = env.Snake(N_ENVS)
    next_seed = N_ENVS
    obs = torch.from_numpy(games.reset(np.arange(N_ENVS))).to(device)
    finished = []
    t0 = time.time()
    for it in range(n_iters):
        with meter.step() if meter else contextlib.nullcontext():
            for g in opts[0].param_groups:
                g["lr"] = LR * (1 - it / n_iters)
            b_obs = torch.zeros(N_STEPS, N_ENVS, 4, env.SIZE, env.SIZE, device=device)
            b_act = torch.zeros(N_STEPS, N_ENVS, dtype=torch.long, device=device)
            b_logp, b_val, b_rew, b_done = (torch.zeros(N_STEPS, N_ENVS, device=device) for _ in range(4))
            for t in range(N_STEPS):
                a, logp, v = act(model, obs)
                b_obs[t], b_act[t], b_logp[t], b_val[t] = obs, a, logp, v
                o, r, d = games.step(a.cpu().numpy())
                finished += games.eaten[d].tolist()
                b_rew[t] = torch.from_numpy(r).to(device)
                b_done[t] = torch.from_numpy(d.astype(np.float32)).to(device)
                n_new = int(d.sum())
                assert next_seed + n_new <= ev.EVAL_SEED
                o = games.reset_where(d, np.arange(next_seed, next_seed + n_new))
                next_seed += n_new
                obs = torch.from_numpy(o).to(device)
            with torch.no_grad():
                _, last_v = model(obs)
            adv, ret = advantages(b_rew, b_val, b_done, last_v)
            n = N_ENVS * N_STEPS
            f_obs, f_act, f_logp, f_adv, f_ret = (x.reshape(n, *x.shape[2:]) for x in (b_obs, b_act, b_logp, adv, ret))
            for _ in range(EPOCHS):
                perm = torch.randperm(n, device=device)
                for mb in perm.chunk(MINIBATCHES):
                    update_step(model, opts, f_obs[mb], f_act[mb], f_logp[mb], f_adv[mb], f_ret[mb])
        if it % 25 == 0 or it == n_iters - 1:
            recent = finished[-200:]
            print(f"update {it}/{n_iters} steps {(it + 1) * n:,} games {len(finished)} "
                  f"food per game (last 200) {np.mean(recent) if recent else 0:.2f} time {time.time() - t0:.0f}s",
                  flush=True)
    if device == "mps":
        torch.mps.synchronize()
    train_time = time.time() - t0
    used = n_iters * iter_flops
    counted = dict(flops=float(f"{used:.6g}"), counter=flops.COUNTER)
    if meter:
        diff = meter.total / used - 1
        print(f"full count {meter.total:.4g} ({diff:+.2%} vs fast) " + json.dumps(meter.report()))
        counted.update(full_count=float(f"{meter.total:.6g}"))

    model.eval()
    t1 = time.time()
    score = ev.score(lambda o: model(o)[0].argmax(-1), device)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "per_item.json"), "w") as f:
        json.dump(score.pop("per_item"), f, separators=(",", ":"))
    result = dict(**score, version=ev.TRACK["version"], env_steps=steps, budget=args.budget,
                  **counted, updates=n_iters, train_games=len(finished),
                  params=n_params, device=device, train_seconds=round(train_time, 1),
                  eval_seconds=round(time.time() - t1, 1))
    print("result " + json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
