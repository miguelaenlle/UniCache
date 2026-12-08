# Presenter Notes — CS 498 ML Systems (Team 8)

> [!TIP]
> These exact speaker notes are also **embedded inside every slide of `cs498_ml_systems_slides.pptx`** (PowerPoint Presenter View / Google Slides Speaker Notes). Total runtime is **~9–9.5 minutes**, leaving 2.5–3 minutes for Q&A.

---

## Slide 1 — Title *(~15s)*
- Hi everyone, we're Team 8. Today we're presenting our work on making coding-agent autoresearch **fast, tail-safe, and interpretable** enough for live production LLM serving—focusing on joint KV-cache eviction and request scheduling.

---

## Slide 2 — Motivation: Static Serving Policies Flip Across Workloads *(~45s)*
- In LLM serving, latency is governed by two **coupled** control choices: which prefix KV blocks stay in GPU memory, and which queued requests enter the next batch.
- Look at the 4 traces on the right (evaluated in our GH200-calibrated simulator):
  - **Shared-prefix chat (`T#1`):** `UniCache` wins (`64%`).
  - **Agentic coding (`Bailian`):** `LFU` wins (`51%`), while `UniCache` drops to `44%`.
  - **Long-output decode (`T#3`):** Session-aware `Continuum` wins (`45%`).
  - **Multi-turn agents (`FreeInference`):** `LeCaR` wins (`54%`).
- Four workloads, four different winners. Fixed heuristics are clean and safe, **but static**—whenever traffic shifts, performance degrades (`SLO Goodput`: `TTFT <= 2s`, `ITL <= 50ms`).
- **Segue:** ML systems engineers need automated adaptation, so let's examine why existing paradigms aren't yet production-ready.

---

## Slide 3 — Prior Work: Production Requirements & Tradeoffs *(~55s)*
- Existing approaches are very effective at what they target, falling into three paradigms *(left matrix)*:
  1. **Hand-crafted & session-aware rules** *(e.g., `LRU`, `LeCaR`, `UniCache`, `Continuum`)*: clean and tail-safe, **but static**—they can't adapt when workloads shift.
  2. **Simulator-based agent systems** *(e.g., `Glia`)*: multi-agent search adapts and improves quality, **but** untuned simulators create large sim-to-real gaps, raw objectives get gamed, and generated policies are often verbose.
  3. **Real-GPU / full-engine agent loops** *(e.g., `VibeServe`, `RSI-InferenceBench`)*: achieve strong speedups via 1-to-1 GPUs or editing core engine files, **but** trade away iteration speed (impractical online), code clarity (engine forks), and tail safety.
- *Right triangle:* To deploy autoresearch in live production, an engineer needs **all 3 requirements at once**:
  1. **Fast + Accurate Verification** *(fast enough for live online loops, faithful to real GPUs)*,
  2. **Tail-Latency Safety** *(no gaming Goodput by starving slow paying customers)*,
  3. **Interpretability** *(small, reviewable policy code rather than sprawling engine forks)*.
- **No free lunch — our thesis:** We satisfy all 3 requirements simultaneously, accepting **small, bounded tradeoffs** in unconstrained peak speedup and scope to unlock safe live online adaptation that consistently beats static heuristics.

---

## Slide 4 — System Design: Satisfying All Three Requirements Online *(~60s)*
- Our core architectural insight is separating vLLM's **fixed data plane** (CUDA kernels & PagedAttention) from one **coupled control-plane hook** (`evict` + `order_queue`):
  1. **`1. Fast + Accurate` *(Box 2)*:** Because our hook never mutates GPU kernels, **one offline sweep** on physical `NVIDIA GH200` (`Qwen3-32B-FP8`, `vLLM 0.33`, `13K` KV blocks, `32` max seqs) calibrates AISim's data plane once—replaying **`140×` faster** on CPU (`-0.7 pp` vs. `+23.5 pp` error). *Tradeoff: one-time sweep + `~1.8 pp` sim residual.*
  2. **`2. Tail Safety` *(Box 4)*:** Candidates pass an AST safety check and optimize **smooth mean E2E latency** with a hard **`1.10×` p99 TTFT gate** vs. `LRU`. *Tradeoff: gives up `~4 pp` of raw average speedup to stop tail starvation.*
  3. **`3. Interpretability` *(Box 3)*:** A 3-role `Claude Opus` team (`<=30` sims, `<=1h`, `~$6/run`)—**Researcher** proposes, blind **Auditor** checks tail metrics, and **Causal Ablator** strips dead lines—outputs one `~60-line` `policy.py` shared unmodified by AISim and vLLM *(Box 5)*. *Tradeoff: policy scope only (no kernel edits).*
  4. **`Live Online Loop` *(Bottom bar)*:** Together, 1–3 make live updates practical—sustained drift over a `6h` window triggers a `1h` background search, and **shadow replay** on unseen live logs gates hot-swaps. *Tradeoff: hour-scale reaction, not sub-hour flash bursts.*

---

## Slide 5 — Headline Result: Beats Static Policies Across Workloads *(~45s)*
- Before testing Requirements 1–3 individually, here is the headline check: **even under our `p99` safety gate and `~60-line` hook constraint, do we still beat hand-crafted heuristics?**
- **Yes**—across unseen Held-Out splits (`n=3` averages in Calibrated AISim), our 3-role team beats every static heuristic and session-aware `Continuum` (`+2.7` to `+6.0 pp` over the strongest baseline per trace).
- On `Bailian` *(top right)*, Ours (`62.5%`, shown as `63%`) even exceeds the clairvoyant **Eviction-Only Oracle (`OPT`, `53.3%`) by `+9.2 pp`** by coordinating queue order with cache retention.

---

## Slide 6 — Req 1 (Fast + Accurate): Calibration Transfers to Real GPUs *(~50s)*
- **Requirement 1:** Can fast CPU simulation replace 1-to-1 GPUs in the search loop?
- *Top chart (`T#2` on physical GH200):* Tuning in the untuned simulator hides queue stalls—policies average `1.65×` p99 TTFT (up to `3.03×`) and lag calibrated search by `5 pp` on real GH200 (`+27 pp` vs. `+32 pp`).
- Across 12 transfer runs, one-time calibration tracks physical GH200 Goodput within **`1.8 pp` MAE at `140×` speed**—that `1.8 pp` residual is our bounded price for avoiding dedicated 1-to-1 GPUs.
- *Bottom chart (single policies replayed back-to-back on GH200 vs. AISim):* `T#2 Team` (`+28` sim vs. `+32` GPU), `T#2 Evict` (`+18` vs. `+19`), `Bailian` (`+12` vs. `+14`), and `T#1` (`+12` vs. `+12`) transfer zero-change.
- *Boundary case (`*T#3`):* Latency reduction transfers (`-14%` sim vs. `-13%` GPU), while Goodput is `+17 pp` sim vs. `+2 pp` GPU because GH200 `LRU` sits at `23 s` TTFT—deep past the binary `2 s` cutoff.

---

## Slide 7 — Req 2 (Tail Safety): Guarded Objective Stops Starvation *(~50s)*
- **Requirement 2:** How do we stop Goodput gaming, and what is the "no free lunch" cost?
- *Top-left:* Raw `0/1` Goodput has a cliff at `2 s` TTFT—zero gradient past `2 s`, causing `19×–27×` p99 blowups when optimized directly on `T#3`.
- *Middle table (12 runs across 4 traces):* Unguarded Mean E2E latency (`Glia`-style) cuts mean latency by **`-21%`**, *at the cost of* starving slow requests in `7/12` runs (**`1.71×` avg p99, `4.61×` worst**).
- *Our bounded tradeoff (`Ours, E2E + 1.1× Gate`):* We give up **`4 pp`** of unconstrained mean latency reduction (**`-17%` vs. `-21%`**) in exchange for cutting `p99` down to **`0.90×` avg (`1.19×` worst**, `11/12` runs within `1.1×`).

---

## Slide 8 — Req 3 (Interpretability): Clean Hook Matches Engine Edits *(~45s)*
- **Requirement 3:** What do we trade off by restricting agents to one Python file instead of full-engine edits (`VibeServe`-style)?
- **Explicit scope boundary:** We forgo low-level CUDA/kernel optimization and target control-plane policy only.
- **Within policy optimization** (same `Claude Opus` model, `30` trials, `1h` budget, guarded objective on `T#1–T#3`, `n=3`), opening up `68` Rust engine files (`52K LOC`) gives **zero speed advantage** over our single hook (`-34% / -27% / -12%` vs. `-32% / -25% / -11%`) because full-engine search burns trials on compile/invariant errors.
- *Bottom cards:* Instead of `237` added LOC across 4 Rust files (trapped in a sim fork), our **Causal Ablator** prunes `policy.py` by **60%** (`~149 -> 60–65 LOC`) that drops straight into real vLLM.

---

## Slide 9 — Req 3 (Hook Scope): Why Eviction & Queue Order Are Joint *(~40s)*
- **Why didn't that narrow `~60-line` hook lose policy speed?** Because it jointly exposes **both** coupled control levers:
  - **Eviction alone:** keeps prefixes warm, but short prompts still stall behind long FIFO jobs.
  - **Scheduling alone:** reorders queues, but evicts shared prefixes (breaking `p99` at `1.14×` on `T#2`).
  - **Joint hook:** coordinates cache retention with admission across `Bailian` (`+17.9 pp`), `FreeInf` (`+12.3 pp`), and **`7/9` traces overall**.

---

## Slide 10 — Online Deployment: Safe Adaptation Across Multi-Day Shifts *(~55s)*
- Combine Requirements `1 + 2 + 3`—fast calibrated search, tail safety, and a clean hot-swappable hook—and live multi-day adaptation works end-to-end:
- *Top plot:* `90-hour` (`1.29M`-request) continuous 3-regime stream (`T#1 Chat -> Bailian Code -> T#3 Reasoning`):
  - **Single-Window *(red)*:** tuned once pre-trace; collapses **below default `LRU`** in Phase 3 (`33.3%` vs. `41.0%`).
  - **18-Heuristic Grid *(blue)*:** sweeps hand-crafted rules hourly (`58.0%` avg), but suffers `21/90` tail-violation hours.
  - **Ours *(green, `n=3`)*:** `6h` drift check triggers two `1h` background re-tunes (`h36`, `h64`); **shadow replay** on unseen live logs blocks risky `>1.10×` swaps, reaching **`62.2%` Goodput (`+4.2 pp` over Grid, `+10.5 pp` over `LRU`)** with only `4/90` transition violation hours.
- *Bottom table col 2 (`Chutes` 112h single-service trace, plot in Slide 13):* lifts unseen Day-2 surge Goodput to **`40.6%` (`+11.1 pp` over Grid)**.

---

## Slide 11 — Conclusions, Tradeoffs & Limitations *(~45s)*
- *Progressive waterfall (right):* Steps cleanly through our 3 requirements:
  1. `+ Offline GH200 calibration` closes the `+23.5 pp` sim gap to `-0.7 pp` at `140×` speed.
  2. `+ Tail-guarded surrogate` stops `27×` / `4.6×` p99 blowups (trading `-17%` vs. `-21%` raw mean E2E).
  3. `+ 3-role team, Causal Ablator & shadow gate` deliver `~60-line` vLLM hooks (`+32 pp` on GH200) and safe multi-day online gains (`+4.2 pp` 90h, `+11.1 pp` surge).
- *Honest boundaries:* policy-only scope (no kernel edits), one-time GPU sweep per hardware/model setup, single-node KV pool, and hour-scale reaction (`6h` trigger + `1h` search lags sub-hour flash bursts).

---

## Quick Q&A Cheat Sheet
1. **"What is your 'no free lunch' cost compared to VibeServe / RSI-InferenceBench / Glia?"**
   - Four explicit, bounded tradeoffs: **(a)** we give up low-level kernel/engine optimizations (control-plane policy only); **(b)** our `1.1×` p99 gate gives up `4 pp` of unconstrained mean latency reduction (`-17%` vs. `-21%`) to protect tail users; **(c)** we pay one upfront GPU profiling sweep and a `~1.8 pp` sim residual for `140×` CPU speed; and **(d)** online gating reacts on `O(hours)`, not sub-hour flash spikes.
2. **"Why did `*T#3` get `+17 pp` Goodput in AISim vs. `+2 pp` on physical GH200 (Slide 6)?"**
   - Relative latency improvement transfers (`-14%` sim vs. `-13%` GPU, `+5.2 pp` cache hits), but on that high-load GH200 slice baseline `LRU` sits at `23 s` mean TTFT—far above the binary `2 s` Goodput threshold—so shaving 13% off `23 s` doesn't cross `2 s`.
3. **"How can your policy beat the clairvoyant `OPT` oracle on `Bailian` (Slide 5)?"**
   - `OPT` (Bélády's furthest-in-future) is optimal **only for cache eviction under fixed FIFO admission**. By reordering the waiting queue so prefix-sharing turns batch together before eviction, joint control shrinks the working set beyond FIFO `OPT` (`62.5%` vs. `53.3%`).
4. **"Why did `1/12` guarded runs on Slide 7 (`1.19×`) or `4/90` online hours on Slide 10 exceed `1.10×` p99?"**
   - The `1.10×` gate is enforced strictly on the **Tune / Shadow** window; small distribution shifts on the unseen **Held-Out** split or right at regime boundaries (`h30`, `h60`) account for those brief excursions before drift detection re-triggers.
