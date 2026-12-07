Edit surface: the whole-engine agent may change 68 Rust files with 52,251 lines (`src/engine/` minus the two timing files); the policy agents write one Python file against a five-method interface.

| Agent | n | Held-out goodput gain over LRU | Mean latency change | p99 first-token time against LRU's | Submissions used | Builds failed | Rejected by a check | Files in the edit | Lines added | Lines removed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Whole engine, t3-engine-r1 (submission 19) | 1 | +28.9 pp | -13% | 0.91x | 21 | 2 | 0 | 4 | 260 | 1 |
| Whole engine, t3-engine-r2 (submission 22) | 1 | +27.7 pp | -10% | 0.93x | 27 | 0 | 3 | 3 | 264 | 4 |
| Whole engine, t3-engine-r3 (submission 17) | 1 | +19.0 pp | -11% | 0.87x | 19 | 2 | 0 | 4 | 217 | 1 |
| **Whole engine, mean ± SD** | 3 | +25.2 ± 5.4 pp | -11 ± 2% | 0.90 ± 0.03x | 22.3 ± 4.2 | 1.3 ± 1.2 | 1.0 ± 1.7 | 3.7 ± 0.6 | 247 ± 26 | 2 ± 2 |
| Policy interface, team (researcher, supervisor, ablator) | 3 | +14.2 ± 10.3 pp | -12 ± 3% | 1.00 ± 0.17x | 28.7 ± 0.6 | 0 | | 1 (policy.py: 128, 60, 44 lines) | | |
| Policy interface, single agent | 6 | +15.3 ± 7.2 pp | -12 ± 2% | 1.00 ± 0.17x | 24.5 ± 2.9 | 0 | | 1 (policy.py: 141, 160, 150, 181, 144, 164 lines) | | |
