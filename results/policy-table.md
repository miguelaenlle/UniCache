| Policy | T#2 held-out, 8,000 blocks, 1.0x | T#2 tune, 8,000 blocks, 0.9x | T#1 held-out, 13,000 blocks, 0.6x | T#1 tune, 13,000 blocks, 0.5x | T#3 held-out, 13,000 blocks, 1.365x | T#3 tune, 13,000 blocks, 1.365x |
|---|---:|---:|---:|---:|---:|---:|
| LRU | 61.7% | 90.0% | 55.1% | 54.3% | 33.9% | 63.7% |
| FIFO | 57.3% | 76.1% | 44.1% | 44.4% | 32.8% | 59.3% |
| LeCaR | 67.5% | 91.8% | 56.6% | 52.6% | 34.2% | 63.7% |
| LFU | 73.2% | 95.9% | 44.2% | 45.3% | 34.5% | 63.6% |
| Output first | 69.2% | 92.0% | 57.5% | 57.1% | 37.0% | 68.7% |
| Task-aware (uses task labels) | 72.3% | 95.5% | 59.6% | 57.9% | 37.2% | 69.6% |
| Agent single, round a | 76.4% | 96.2% | 64.8% | 64.7% | 37.0% | 68.7% |
| Agent multi, round a | 79.3% | 97.1% | 58.6% | 62.9% | 37.0% | 68.7% |
| Agent single, round b | 77.8% | 96.6% | 65.2% | 68.2% | 35.6% | 70.0% |
| Agent multi, round b | 77.3% | 96.7% | 61.7% | 64.1% | — | — |
| OPT (offline, maximizes hits) | 89.7% | 98.2% | 92.4% | 94.2% | 49.0% | 74.5% |
| **Headroom: OPT − LRU** | +28.0 pp | +8.2 pp | +37.3 pp | +39.9 pp | +15.1 pp | +10.8 pp |
| Best hand-written − LRU | +11.5 pp (LFU) | +5.9 pp (LFU) | +4.4 pp (Task-aware) | +3.5 pp (Task-aware) | +3.3 pp (Task-aware) | +5.9 pp (Task-aware) |
| Best agent − LRU | +17.6 pp | +7.0 pp | +10.1 pp | +13.9 pp | +3.1 pp | +6.3 pp |
| **Best agent − best hand-written** | **+6.1 pp** | **+1.2 pp** | **+5.6 pp** | **+10.4 pp** | **-0.2 pp** | **+0.3 pp** |
| Best agent − best hand-written that uses no task labels | +6.1 pp (LFU) | +1.2 pp (LFU) | +7.7 pp (Output first) | +11.1 pp (Output first) | +0.0 pp (Output first) | +1.3 pp (Output first) |
| Best policy that is not OPT | Agent multi, round a | Agent multi, round a | Agent single, round b | Agent single, round b | Task-aware | Agent single, round b |
| Share of headroom, best hand-written | 41% | 72% | 12% | 9% | 22% | 55% |
| Share of headroom, best agent | 63% | 86% | 27% | 35% | 20% | 58% |
