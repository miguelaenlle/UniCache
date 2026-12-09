# Presenter Notes — CS 498 ML Systems (Team 8)

> [!TIP]
> These exact speaker notes are also **embedded inside every slide of `cs498_ml_systems_slides.pptx`** (PowerPoint Presenter View / Google Slides Speaker Notes). Total runtime is **~9–9.5 minutes**.

---

## Slide 1 — Title *(~15s)*
- Hi everyone, we're Team 8. Today we're presenting our work on making coding-agent autoresearch **interpretable, tail-safe, and practical** for live LLM serving—focusing on joint KV-cache eviction and request scheduling.

---

## Slide 2 — Problem: Static Serving Policies Flip Across Workloads *(~45s)*
- In LLM serving, latency is governed by two coupled choices: request admission order and prefix-cache eviction.
- Look at the 4 workload types on the right (evaluated in our GH200-calibrated simulator):
  - **Shared-Prefix Trace** *(Mooncake `T#1`, `0.6×`)*: `UniCache` wins (`64%`).
  - **Coding Trace** *(Alibaba `Bailian`, `0.13×`)*: `LFU` wins (`51%`), while `UniCache` drops to `44%`.
  - **Long-Output Trace** *(Mooncake `T#3`, `1.365×`)*: Session-aware `Continuum` wins (`45%`).
  - **Agentic Trace** *(`FreeInference` multi-turn agents, `3.0×`)*: `LeCaR` wins (`54%`).
- Four workloads, four different winners. The best policy depends heavily on workload and hardware—and degrades when traffic shifts (`SLO Goodput`: `TTFT <= 2s`, `ITL <= 50ms`).
- **Goal:** Use coding agents to synthesize workload- and hardware-adapted policies automatically.

---

## Slide 3 — Prior Work: Production Requirements & Tradeoffs *(~55s)*
- Looking across the 2024–2026 design space *(left 5-row ladder)*, prior systems are very effective at their target goals, yet none satisfies **all 3 production requirements** at once:
  1. **Static Serving Policies** *(`SGLang RadixAttention`, `UniCache`, `Continuum`)*: clean and predictable, **but fixed**—every new workload mix requires manual redesign.
  2. **Single-Agent Policy + Sim** *(`Vulcan / PolicySmith`, `ADRS / OpenEvolve`)*: evolves isolated heuristics fast offline, **but** accumulates evolutionary bloat, optimizes scalar fitness (no `p99` tail gate—`Vulcan`'s DSL checks crash safety, not statistical tail starvation), and relies on uncalibrated sims.
  3. **Multi-Agent Policy + Sim** *(`Glia` on `Vidur`)*: structured roles improve policy quality, **but** `Glia` minimizes mean completion time (risking `p99` starvation), lacks a LOC pruner, and runs in uncalibrated offline `Vidur`.
  4. **Full-Engine + Real GPUs** *(`VibeServe`, `RSI-InferenceBench`)*: hardware-accurate and expressive, **but** writes `4K–14K LOC` engine patches/forks and burns `4–100+` GPU-hours per campaign—impractical for auditable live online updates.
- *Right triangle:* Our goal is to satisfy **1. Interpretability**, **2. Tail Safety**, and **3. Online Speed** simultaneously—accepting small, bounded tradeoffs to unlock safe live adaptation.

---

## Slide 4 — System Design: End-to-End Workflow *(~60s)*
- Walk straight down the numbered workflow (`1 → 4`):
  1. **Calibrate & Split:** One offline profiling sweep on physical `GH200` (`Qwen3-32B-FP8`, `vLLM 0.33`, `13K` KV blocks) calibrates `AISim` (`140×` real-time speed). Each trace is split into **Tune** (seen by agents) and **Held-Out** (unseen evaluation).
  2. **3-Role Team on Tune** *(shared `30`-trial, `1h` budget, `~$6/run`)*:
     - **a. Researcher (`6` trials/pass × `4` passes = `24` trials):** Logs a hypothesis + *"who could lose"* prediction to `LEDGER.md` before every trial, editing one joint `policy.py` hook (`evict` + `order`).
     - **b. Auditor / Supervisor (after each 6-trial pass):** **Never reads code**—reads only `LEDGER.md` and per-class/tail metric reports, challenging tail/class losses, unproven mechanisms, and overfit constants before the Researcher's next pass.
     - **c. Ablator (final `6` trials):** Takes the best policy and **removes one mechanism at a time** (keeping any removal where mean latency holds within `1%` and `p99 <= 1.1×`, plus rounding constants)—cutting code by **`60%` (`~149 -> ~60 LOC`)** and writing plain-English `EXPLAIN.md`.
  3. **Guarded Gate:** Every trial passes an AST check and optimizes **smooth Mean E2E latency**, rejected if `p99 TTFT > 1.10× LRU`.
  4. **Live Online Loop:** `policy.py` runs zero-change in `vLLM`; online, a `6h` rolling drift check triggers this `1h` background search and **shadow-replays** the candidate (`p99 <= 1.1×`) on newest live logs before hot-swapping.

---

## Slide 5 — Overall Effectiveness *(~45s)*
- First, overall effectiveness across unseen Held-Out workloads (`n=3` averages: `Contended Chat` = Mooncake `T#2`, `Coding Trace` = `Bailian`, `Prod. Chat` = `Chutes`, `Long-Output` = Mooncake `T#3`):
  1. **Beats all static heuristics**, including SOTA session-aware `Continuum` and `UniCache` (`+2.7` to `+6.0 pp` over the strongest baseline per trace)—and even beats the clairvoyant **Eviction-Only Oracle (`OPT`)** on `Coding Trace` (`62.5%` vs. `53.3%`) by coordinating queue order with cache retention.
  2. **Beats naive autotuning loops** (untuned sim search and online 18-heuristic grids).
  3. **Matches unconstrained agent configs** (single-agent, full-engine, unguarded multi-agent) while adding **interpretability, tail safety, and sim accuracy**.

---

## Slide 6 — Interpretability: Clean Hook & Causal Ablation *(~45s)*
- Next, **how we achieve Interpretability**—and whether restricting the agent costs policy speed:
- **Explicit scope tradeoff:** We give up low-level CUDA kernel edits and target control-plane policy only.
- **Within policy optimization** (same `Claude Opus` model, `30` trials, `1h` budget, guarded objective on `Prefix`=`T#1`, `Chat`=`T#2`, `Decode`=`T#3`, `n=3`), opening up `68` Rust engine files (`52K LOC`) gives **zero speed advantage** over our single Python hook (`-34% / -27% / -12%` vs. `-32% / -25% / -11%`) because full-engine search burns trials on compile/invariant errors.
- *Bottom cards:* Instead of `237` added LOC across 4 Rust files (trapped in a sim fork), our **Causal Ablator** prunes `policy.py` by **60%** (`~149 -> 60–65 LOC`) that plugs unmodified into real vLLM.

---

## Slide 7 — Interpretability: Why One Joint Hook Suffices *(~40s)*
- **Why didn't that single `~60-line` hook lose speed vs. full-engine edits?** Because it jointly exposes **both** coupled control levers—cache eviction AND queue ordering:
  - **Eviction alone:** keeps prefixes warm, but short prompts still stall behind long FIFO jobs.
  - **Scheduling alone:** reorders the queue, but evicts shared prefixes (breaking `p99` at `1.14×` on `Contended Chat` = `T#2`).
  - **Joint hook:** wins on `Shared-Prefix` (`+10.9 pp`), `Contended Chat` (`+19.4 pp`), `Coding` (`+17.9 pp`), `Agentic` (`+12.3 pp`), and **`7/9` traces overall**.

---

## Slide 8 — Safety: Tail-Guarded Surrogate Objective *(~50s)*
- **How we achieve Tail-Latency Safety**—and its bounded "no free lunch" cost:
- *Top-left:* Binary `0/1` Goodput has a cliff at `2 s` TTFT—zero gradient past `2 s`, causing `19×–27×` p99 blowups when optimized directly on `Long-Output` (`T#3`).
- *Middle table (12 runs across 4 traces):* Unguarded Mean E2E latency (`Glia`-style) cuts average latency by **`-21%`**, *at the cost of* starving slow requests in `7/12` runs (**`1.71×` avg p99, `4.61×` worst**).
- *Bounded tradeoff (`Ours`):* Adding our `1.1×` p99 gate + blind Auditor gives up only **`4 pp`** of raw average speedup (**`-17%` vs. `-21%`**) to cut `p99` down to **`0.90×` avg (`1.19×` worst**, `11/12` runs within `1.1×`).

---

## Slide 9 — Online Practicality: Accurate, Fast Simulator *(~50s)*
- **Online Practicality (Part 1 — Fast, Hardware-Faithful Verification):** To adapt online without burning 1-to-1 GPUs like `VibeServe` or `RSI-InferenceBench`, CPU simulation must match real hardware.
- Because our hook never alters GPU kernels, **one offline sweep** on physical `GH200` characterizes step timing and true KV block capacity once—replaying **`140×` faster** on CPU.
- *Top chart (`Contended Chat` on physical GH200):* Untuned sim search hides queue stalls (`1.65×` avg p99) and lags calibrated search by `5 pp` on real GH200 (`+27 pp` vs. `+32 pp`).
- *Bottom chart (`1.8 pp` MAE across 12 runs):* `Chat-Tm` (`+28` sim vs. `+32` GPU), `Chat-Ev` (`+18` vs. `+19`), `Coding` (`+12` vs. `+14`), and `Prefix` (`+12` vs. `+12`) transfer zero-change (`*Decode` = `T#3`: `-14%` sim vs. `-13%` GPU latency; Goodput `+17` vs. `+2 pp` because GH200 `LRU` sits at `23 s` TTFT past the binary `2 s` cutoff).

---

## Slide 10 — Online Practicality: Actual Multi-Day Deployment *(~55s)*
- **Online Practicality (Part 2 — Actual Live Deployment):** Combine `140×` calibrated search, `p99` tail guards, and a `~60-line` hot-swappable hook across multi-day traffic shifts.
- *Top plot:* `90-hour` (`1.29M`-request) continuous 3-regime stream (`30h Chat -> 30h Coding -> 30h Reasoning`):
  - **Single-Window *(red)*:** tuned once pre-trace; collapses **below default `LRU`** in Phase 3 (`33.3%` vs. `41.0%`).
  - **18-Heuristic Grid *(blue)*:** sweeps fixed rules hourly (`58.0%` avg), but suffers `21/90` tail-violation hours.
  - **Ours *(green, `n=3`)*:** `6h` drift check triggers two `1h` background re-tunes (`h36`, `h64`); **shadow replay** on unseen live logs blocks risky `>1.10×` swaps, reaching **`62.2%` Goodput (`+4.2 pp` over Grid, `+10.5 pp` over `LRU`)** with only `4/90` transition violation hours.
- *Bottom table col 2 (`112h Chutes` single-service production trace, plot in Slide 13):* lifts unseen Day-2 surge Goodput to **`40.6%` (`+11.1 pp` over Grid)**.

---

## Slide 11 — Conclusions, Tradeoffs & Limitations *(~45s)*
- *Progressive waterfall (right):*
  1. Naive single-agent + untuned sim + raw Goodput -> `+23.5 pp` sim gap and `27×` p99 blowup.
  2. `+ Offline GH200 calibration` (`140×` speed) -> closes sim gap to `-0.7 pp`.
  3. `+ Tail-guarded latency surrogate` -> restores tail safety (`1.0×` p99).
  4. `+ 3-role Ablator & live shadow gate` -> `~60-line` vLLM hooks (`-60% LOC`), `+32 pp` on GH200, and `+4.2 pp` (`90h`) / `+11.1 pp` (surge) over online heuristic grids.
- *Explicit tradeoffs & limits:* policy-only scope (no kernel edits), `-17%` vs. `-21%` unconstrained E2E, one GPU sweep per hardware setup, single-node KV pool, and hour-scale reaction (`6h` trigger + `1h` search lags sub-hour flash bursts).

---

## Quick Q&A Cheat Sheet (Prior Work & Boundaries)
1. **"How do you differ from `Vulcan / PolicySmith` (`arXiv:2512.25065`)?"**
   - `Vulcan` validates isolating policy code from engine mechanisms! Two key differences: **(a)** `Vulcan`'s `Anvil` DSL guarantees *crash/memory safety*, whereas we also enforce *statistical `p99` tail-latency safety* against Goodput cliff-gaming; and **(b)** `Vulcan` evolves *single isolated knobs* offline (e.g., standalone cache miss rate in `libCacheSim`), whereas LLM serving requires *joint* KV eviction + queue ordering in a GPU-calibrated simulator (`AISim`) with live drift-triggered shadow swaps.
2. **"How do you differ from `Glia` (`arXiv:2510.27176`)?"**
   - `Glia` runs a 2-role `Researcher`+`Supervisor` loop offline on **base Vidur** minimizing **mean completion time**—which lacks block-level prefix KV eviction, risks `p99` tail starvation without a `p99` gate (`1.71×` avg / `4.61×` worst in our study), and has no `~60-LOC` Causal Ablator or GH200-calibrated live shadow deployment loop.
3. **"How do you differ from `VibeServe` (`arXiv:2605.06068`) and `RSInfer` (`arXiv:2612.05815`)?"**
   - `VibeServe` writes `4K–14K LOC` bespoke/patched engines directly on GPUs over **up to `100+` GPU-hours**—effective for one-off hardware porting, impractical for auditable live traffic shifts. `RSInfer` replaces stock vLLM with a custom microkernel for `1–5s` hot-reloads and TLA+ crash safety, *but* still burns `4–12 hour` real-GPU search campaigns and doesn't guard against `p99` Goodput-cliff starvation. We stay inside **stock vLLM** via a `~60-LOC` hook and search `140×` faster off-GPU.
4. **"Why did `*Decode` (`T#3`) get `+17 pp` Goodput in AISim vs. `+2 pp` on physical GH200 (Slide 9)?"**
   - Relative latency improvement transfers (`-14%` sim vs. `-13%` GPU, `+5.2 pp` hits), but on that high-load GH200 slice baseline `LRU` sits at `23 s` TTFT—far past the binary `2 s` cutoff.
