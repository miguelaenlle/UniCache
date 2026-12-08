# CS 498 (MLSys) Team 8 — Presenter Notes & Q&A Cheat Sheet

**Target pacing:** ~9–10 minutes total (~40–55 seconds per content slide). Every note below is also embedded directly in the PowerPoint Speaker Notes of [cs498_ml_systems_slides.pptx](file:///Users/miguel/.gemini/antigravity/brain/0e7b679b-0215-4fa4-8a08-c335444de63e/cs498_ml_systems_slides.pptx).

---

## Slide 1 — Title (~15 s)
- Hi everyone, we're **Team 8**. Today we're presenting our work on making coding-agent autoresearch **safe, interpretable, and practical** for live LLM serving—specifically joint **KV-cache eviction and request scheduling**.

---

## Slide 2 — Problem: Static Serving Policies Flip Across Workloads (~45 s)
- In LLM serving, latency is governed by two coupled choices: **which prefix KV blocks stay cached in GPU memory** and **which queued requests enter the next batch**.
- Look at the 4 traces on the right (measured in our GH200-calibrated simulator):
  - **Shared-prefix chat (`T#1`, `0.6×`):** `UniCache` wins (`64%`).
  - **Agentic coding (`Bailian`, `0.13×`):** `LFU` wins (`51%`), while `UniCache` drops to `44%`.
  - **Long-output decode (`T#3`, `1.365×`):** Session-aware `Continuum` wins (`45%`).
  - **Multi-turn agents (`FreeInference`, `3.0×`):** `LeCaR` wins (`54%`).
- **Takeaway:** Four workloads, four different winners. No fixed rule generalizes, and when traffic shifts, static policies fail our **Goodput SLO** (`TTFT <= 2 s` and `mean ITL <= 50 ms`).
- **Segue:** So why not use coding agents to synthesize workload-adapted policies automatically? Let's look at prior work.

---

## Slide 3 — Prior Work: What Works & What's Missing (~45 s)
- Prior systems fall into two camps, and each does real things well (**left**):
  - **Hand-crafted rules (`LRU`, `UniCache`, `Continuum`):** fast, simple, **highly interpretable**, and proven on real GPUs.
  - **Multi-agent search (`Glia`):** role-based workflows explore system designs systematically with clear reasoning logs.
  - **Engine-rewriting agents (`VibeServe`):** automated search uncovers deep, workload-specific optimizations.
- **What they miss (**right**) — four hurdles to running this in production:**
  1. **Accurate simulation:** uncalibrated simulators mislead search, while searching directly on real GPUs is far too slow.
  2. **Tail-latency safety:** optimizing Goodput or mean latency alone rewards starving slow requests.
  3. **Clean interface:** editing full engine internals creates brittle forks instead of a simple deployable hook.
  4. **Online adaptation:** offline-tuned policies go stale when live workloads shift.
- **Segue:** Our system is built specifically to solve **all four** of these gaps.

---

## Slide 4 — System Design: How We Fix All Four Gaps (~60 s)
- Here is how our architecture directly maps **1-to-1** onto those four gaps:
  1. **Calibrated Sim (Box 2):** Before any search, we run trace-free synthetic sweeps on a physical **NVIDIA GH200** serving **Qwen3-32B-FP8** (`vLLM 0.33`, `13K` KV blocks, `32` max sequences). Fitting AISim cuts Goodput error from `+23.5 pp` down to `-0.7 pp` while running **`140×` faster than real time** (`~10–30 s` per replay).
  2. **Guarded Objective (Box 4):** Every candidate passes an AST safety gate (pure fast math, no I/O) and is scored on **smooth mean E2E latency** subject to a hard **`1.10×` p99 TTFT gate** relative to LRU.
  3. **Pruned Python Hook (Box 3):** A 3-role **Claude Opus** team shares a `30`-submission, `<= 1 h` budget (`~$6/run`):
     - **Researcher** logs a hypothesis and edits one joint `policy.py` (eviction + queue order).
     - **Auditor** reviews block metrics without reading code to catch tail or class regressions.
     - **Ablator** spends the final submissions removing any mechanism that doesn't causally pay for itself.
     - That exact `policy.py` runs **unmodified** in both AISim and real vLLM (**Box 5**).
  4. **Gated Online Loop (Bottom bar):** Hourly `6h` rolling checks detect sustained drift, trigger a `1h` background re-tune, and validate the candidate via **shadow replay on unseen live logs** before swapping.
- *(Note: Agents only ever iterate on `Tune`; `Held-Out` stays hidden until final scoring.)*

---

## Slide 5 — Result 1: Adapts Across Diverse Workloads (~45 s)
- First, across diverse workloads (`n=3` independent team runs on unseen Held-Out splits in Calibrated AISim):
- Our 3-role team beats **every static heuristic** and **session-aware Continuum** across Mooncake (`T#2`, `T#3`), `Bailian` coding, and `Chutes` chat (`+2.7` to `+6.0 pp` lead over the strongest baseline on each trace).
- **Highlight `Bailian` (top right):** Ours (`62.5%`, plotted as `63%`) actually **beats the clairvoyant Eviction-Only Oracle (`OPT`, `53.3%`) by `+9.2 pp`**—because `OPT` only knows future cache hits under FIFO admission, while our agent jointly coordinates eviction *and* queue order.
- And unlike static session-priority rules (`Continuum`), it lifts Goodput without starving non-session prompts.

---

## Slide 6 — Result 2 (Gap 1): Calibration Enables Real-GPU Transfer (~50 s)
- Now let's test **Gap 1: Why calibrate the simulator?**
- **Top chart (`T#2` on physical GH200 `gh030`):** When our team tunes in the stock **untuned** simulator, the overly optimistic sim hides queue stalls—averaging `1.65×` p99 TTFT (up to `3.03×`!) in honest evaluation, and gaining `5 pp` less on the real GH200 (`+27 pp`, `-39%` lat) than tuning in our **calibrated** simulator (`+32 pp`, `-43%` lat).
- Across `12` eviction GPU runs, calibrated AISim predicts real GH200 Goodput within **`1.8 pp` MAE** (`0.5 pp` hit-rate MAE).
- **Bottom chart (single deployed policies on GPU-sized trace slices):**
  - `T#2 Team` (`+28` sim vs. `+32` GPU), `T#2 Evict` (`+18` vs. `+19`), `Bailian` (`+12` vs. `+14`), and `T#1` (`+12` vs. `+12`) transfer **zero-change** to real vLLM on GH200.
  - **Honest boundary case (`T#3*`):** Mean latency still transfers (`-14%` sim vs. `-13%` GPU, `+5.2 pp` cache hits), while Goodput gain drops (`+17` vs. `+2 pp`) because GH200 LRU is at `23 s` TTFT—far past the binary `2 s` Goodput cutoff.

---

## Slide 7 — Result 3 (Gap 2): Guarded Objective Stops Tail Starvation (~50 s)
- Next, **Gap 2: Stopping reward hacking and tail starvation.**
- **Top-left (`0/1 Goodput Cliff`):** Optimizing Goodput directly gives zero penalty signal once a request passes `2 s` TTFT—whether it waits `3 s` or `400 s` costs the same! Agents exploit this by permanently parking long requests (`19×–27×` p99 blowups on `T#3`).
- **Top-right & Table (`Glia` Mean E2E Only, `12` runs across `4` traces):** Switching to smooth mean E2E latency fixes the flat cliff, **but still starves slow prompts in `7 / 12` runs** (`1.71×` avg p99, `4.61×` worst p99) to shave a few extra points off the mean.
- **Ours (`Mean E2E + 1.1× p99 Gate`):** Keeps almost the entire latency speedup (`-17%` vs. `-21%`) while keeping tail p99 safe (**Avg `0.90×` vs. `1.71×`, Worst `1.19×` vs. `4.61×`**).

---

## Slide 8 — Result 4 (Gap 3): Clean Hook Matches Full-Engine Rewrites (~45 s)
- **Gap 3: Does restricting the agent to one Python file hurt performance compared to VibeServe-style full-engine rewrites?**
- We gave the exact same Claude Opus model, budget (`30` submissions, `1 h`), and guarded objective write access to **`68` Rust engine files (`52K LOC`)** on `T#1`, `T#2`, and `T#3` (`n=3` each).
- **Top table:** Our narrow Python hook **matches or beats** Full-Engine Rust edits on latency across all 3 traces (`-34%` vs. `-32%`, `-27%` vs. `-25%`, `-12%` vs. `-11%`). Full-engine agents burn budget on compile/audit failures and a massive search space, while our hook focuses search directly on the bottleneck.
- **Bottom cards:** Instead of `~237` added lines of raw pointer/struct mutations scattered across `4` Rust files (trapped in sim), our **Ablator** prunes `policy.py` by **`60%`** (from `~149` down to `~60–65` lines) that runs directly in vLLM on GPU.

---

## Slide 9 — Why Joint Scope: Eviction & Queue Order Together (~35 s)
- Why does that single hook expose **both** eviction and queue ordering?
  - **Prefix-bound (`T#1`):** Eviction carries most of the win (`+8.6 pp`), Joint reaches `+10.9 pp`.
  - **Contended (`T#2`):** Scheduling-only (`+18.6*`) **breaks the p99 tail limit (`1.14×`)** because reordering without cache coordination thrashes prefixes; Joint (`+19.4 pp`) stays safe.
  - **Synergy (`Bailian`, `FreeInf`):** Neither lever alone comes close to Joint (`+17.9 pp` and `+12.3 pp`).
- Overall, Joint wins mean latency on **`7 / 9` traces**.

---

## Slide 10 — Result 5 (Gap 4): Safe Multi-Day Online Adaptation (~55 s)
- Finally, **Gap 4: Multi-day online serving under workload drift.**
- **Top chart (`90h` continuous 3-regime stream, `1.29M` requests):** `30h` Chat (`T#1`) → `30h` Coding (`Bailian`) → `30h` Reasoning (`T#3`).
  - **Single-Window (red):** tuned once before hour `0`. Strong in Chat (`77%`), then stales and **collapses below default LRU** in Reasoning (`33.3%` vs. `41.0%`).
  - **Heuristic Grid (blue):** sweeps `18` fixed eviction × scheduling pairs every hour. Reaches `58.0%` avg, but incurs **`21 / 90` hours of p99 tail violations**.
  - **Ours (green, `n=3`):** rolling `6h` drift checks trigger two `1h` background re-tunes (yellow bands at `h36`, `h64`). Shadow replay on unseen live logs blocks risky swaps, reaching **`62.2%` avg Goodput** (`+4.2 pp` over Grid, `+10.5 pp` over LRU) with only `4 / 90` transition violation hours.
- And on a separate **`112h` Chutes single-service production trace** (table col 2; full plot in Appendix Slide 13), an early re-tune boosts unseen Day-2 surge Goodput from `27.3%` (LRU) / `29.5%` (Grid) to **`40.6%` (`+11.1 pp` over Grid)**.

---

## Slide 11 — Conclusions & Limitations (~45 s)
- **Right waterfall** recaps how each design choice solves a concrete failure mode:
  1. Untuned sim + raw Goodput → `+23.5 pp` sim gap & `27×` p99 blowup.
  2. `+ Offline GH200 calibration` → fixes sim gap (`-0.7 pp`), still `19–27×` p99 under raw Goodput.
  3. `+ Tail-guarded latency objective` → safe `1.0×` p99, but `~149 LOC` unpruned static policy.
  4. `+ 3-role team, Ablator & online gate` → `+32 pp` on GH200, `60 LOC` (`-60%`), and `+4.2 pp` / `+11.1 pp` over online heuristic grids.
- **Limitations & Future Work:** Confirming drift over a `6h` window + `1h` search lags sub-hour flash bursts, and our current hook targets single-node vLLM—extending to fast-grid fallback + multi-node disaggregated KV pools is our next step.

---

## Fast Q&A Backup Cheat Sheet
1. **"Why did `Ours` have `1 / 12` runs > `1.1×` p99 on Slide 7 (`1.19×` worst) if the gate rejects `> 1.1×`?"**
   - The `1.10×` gate is enforced strictly on the **Tune** window; `1.19×` is the slight Tune-to-Held-Out generalization gap on one `T#3` run (vs. `4.61×` without the gate).
2. **"Why `4 / 90h` p99 violations on Slide 10, and does shadow gating hurt live requests?"**
   - Zero live impact: gating replays recent **logged** traffic offline in calibrated AISim (`~20 s`). The `4` violation hours happen *during the regime transition* before the `6h` detector confirms drift and finishes the `1h` re-tune.
3. **"Why did Slide 5 show `T#2 +19 pp` while Slide 6 showed `+28 / +32 pp`?"**
   - Slide 5 averages all `n=3` independent runs across full held-out traces (`80.6% - 61.7% = +18.9 pp`); Slide 6 replays single deployed policies (`T#2 Team r3`, `48 LOC`) head-to-head on physical GH200 GPU-sized windows (`420 s`).
4. **"What happens on `T#3` in Slide 9 (lever ablation) and Slide 8 (Full-Engine Goodput)?"**
   - `T#3` is extreme long-output decode near overload: scheduling-only (`+29.7 pp`) and Full-Engine (`+25.2 pp`, via prefill token caps / skipping output-block caching) lift raw Goodput higher than Joint hook (`+14.2–15.3 pp`), while all three achieve virtually identical mean latency (`-11%` to `-13%`), which is the actual guarded optimization objective.
