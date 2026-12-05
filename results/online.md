# Online serving on eight continuous hours of FreeInference (simulator), 2.9x, 13,000 blocks

A policy tuned on hour w is active two hours later; hours 48 and 49 run the default in every arm. Agents edit
eviction and scheduling, are scored on mean latency, and have 21 minutes (one hour of server time). Serving rate
is the same in every hour. "Knee load": the lowest rate on a fixed grid at which LRU goodput on that hour, replayed
alone, is under 80% (hours 48 to 53: 14x, 4.5x, 3.5x, 3.0x, 5.5x, 7x); only the tuning replay uses it.
Cells: goodput in that hour, mean ± sample SD over repeats (one continuous replay per repeat).

| Arm | n | Hour 50 | Hour 51 | Hour 52 | Hour 53 | Hour 54 | Hour 55 | Goodput, hours 50 to 55 | Mean latency, hours 50 to 55 | Requests waiting over 30 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default throughout (LRU, first come first served) | 1 | 8.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.9% | 122.1 s | 91.1% |
| Tuned once on hour 48 at the serving rate, kept for hours 50 to 55 | 3 | 8.2 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 1.9 ± 0.0% | 122.1 ± 0.0 s | 91.1 ± 0.0% |
| Re-tuned every hour at the serving rate, from the default | 3 | 8.2 ± 0.0% | 0.0 ± 0.0% | 1.9 ± 2.8% | 0.0 ± 0.0% | 6.5 ± 11.2% | 6.8 ± 11.7% | 4.3 ± 3.5% | 129.9 ± 14.6 s | 75.5 ± 16.9% |
| Re-tuned every hour at that hour's knee load, from the default | 3 | 66.1 ± 42.4% | 63.5 ± 55.0% | 66.1 ± 57.2% | 65.7 ± 56.9% | 66.0 ± 57.1% | 66.2 ± 57.3% | 65.5 ± 53.9% | 41.0 ± 62.9 s | 29.6 ± 51.2% |
| Re-tuned every hour at that hour's knee load, from the previous policy and notes | 3 | 90.3 ± 0.4% | 94.8 ± 0.8% | 99.0 ± 0.1% | 98.5 ± 0.0% | 99.0 ± 0.0% | 99.3 ± 0.0% | 96.4 ± 0.1% | 4.7 ± 0.0 s | 0.0 ± 0.0% |
| Reference, not online: tuned once on hour 50 at its knee load, active from hour 50 | 3 | 66.6 ± 41.9% | 63.3 ± 54.8% | 66.0 ± 57.2% | 65.7 ± 56.9% | 66.0 ± 57.1% | 66.2 ± 57.3% | 65.5 ± 53.7% | 41.5 ± 63.7 s | 29.3 ± 50.8% |
