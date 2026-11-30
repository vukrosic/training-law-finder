# Closest published work (gate 0, 2026-11-27)

A Haiku search over search-engine snippets; full texts were not read, so treat details as unverified.
Closest first.

| paper | what it fits | size + RL compute + forgetting in one law? |
|---|---|---|
| The Art of Scaling RL Compute for LLMs (ScaleRL), arXiv 2510.13786, Oct 2025 | sigmoid of validation reward vs RL compute (ceiling, efficiency, midpoint) | no forgetting |
| Scaling Behaviors of LLM RL Post-Training (Tan et al.), arXiv 2509.25300, Sep 2025 | power law of test loss vs compute, model size, data; 0.5B-32B | size + compute, no forgetting |
| Predictive Scaling Laws for Efficient GRPO (Nimmaturi et al.), arXiv 2507.18014, Jul 2025 | exponential reward saturation with model size and start accuracy as inputs | size + steps, no forgetting |
| RL's Razor, arXiv 2509.04259, Sep 2025 | forgetting tracks KL(fine-tuned, base) on the new task's inputs | KL only, no size or compute term |
| Retaining by Doing, arXiv 2510.18874, Oct 2025 | RL forgets less than SFT at equal task gain; on-policy data is the reason | no formula |
| Scaling Laws for Forgetting with Pretraining Data Injection (Bethune et al.), arXiv 2502.06042, Feb 2025 | pretraining loss after fine-tuning = L0 + A D^b / ((1+Bp) N)^a + E | size + forgetting, but SFT, no RL compute |
| RL Finetunes Small Subnetworks, arXiv 2505.11711, May 2025 | RL changes 5-30% of weights | no formula |
| Predictable GRPO (Ghosh et al.), arXiv 2606.30789, Jun 2026 | reward curve as a damped oscillator; group size leaves the mean curve unchanged | settings only, no forgetting |
| Reasoning Gym, arXiv 2505.24760; TinyZero (GitHub) | testbeds: procedural tasks with difficulty; Countdown with GRPO (0.5B fails there) | no formula |

## Gap this track targets

No paper found fits one law that predicts both the accuracy gain and the rise in pretraining loss from
model size, RL compute and the settings (learning rate, KL weight, group size, difficulty). The pieces
exist apart: size + compute to reward (Tan, Nimmaturi, ScaleRL), size to forgetting for SFT (Bethune),
KL to forgetting with no size term (RL's Razor). A formula from this track counts only if it adds the
joint fit, scored on held-out model sizes or settings.
