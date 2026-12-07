# What the joint agents used: knock-outs of each selected policy (simulator, held-out)

Cell: eviction and scheduling, mean latency with the p99 limit. Each selected policy is replayed three times:
as selected; with its queue order forced to first come first served ("its eviction alone"); and with its
eviction forced to LRU ("its queue order alone"). Cells: goodput gain over LRU with first come first served,
mean latency change, p99 first-token time against LRU's; mean ± sample SD over the n policies. A part counts
as used if knocking it out costs at least 1 pp of goodput or 2% of mean latency. "Reorders": share of
scheduling passes in which the full policy's order differed from first come first served.

| Trace, load | Agents | n | Full policy | Its eviction alone | Its queue order alone | Used both | Eviction only | Queue order only | Neither | Reorders | Policies that hold requests back |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| T#2, 1.0x | single agent | 6 | +19.4 ± 4.9 pp, -25 ± 4%, 0.85 ± 0.37x | +15.6 ± 0.7 pp, -26 ± 1%, 0.57 ± 0.01x | +5.9 ± 7.9 pp, -3 ± 6%, 1.19 ± 0.37x | 4 | 2 | 0 | 0 | 12% | 0 of 6 |
| T#2, 1.0x | team | 3 | +18.9 ± 6.3 pp, -27 ± 3%, 0.75 ± 0.25x | +14.9 ± 1.4 pp, -25 ± 1%, 0.59 ± 0.02x | +5.2 ± 9.0 pp, -5 ± 8%, 1.13 ± 0.23x | 1 | 2 | 0 | 0 | 2% | 0 of 3 |
| T#1, 0.6x | single agent | 6 | +10.9 ± 5.5 pp, -34 ± 7%, 0.52 ± 0.12x | +8.1 ± 3.1 pp, -28 ± 7%, 0.61 ± 0.16x | +2.1 ± 6.2 pp, -9 ± 18%, 0.97 ± 0.20x | 3 | 3 | 0 | 0 | 29% | 2 of 6 |
| T#1, 0.6x | team | 3 | +10.3 ± 0.9 pp, -34 ± 2%, 0.51 ± 0.05x | +9.7 ± 1.6 pp, -32 ± 3%, 0.52 ± 0.04x | +2.9 ± 4.2 pp, -12 ± 10%, 0.95 ± 0.05x | 2 | 1 | 0 | 0 | 33% | 1 of 3 |
| T#3, 1.365x | single agent | 6 | +15.3 ± 7.2 pp, -12 ± 2%, 1.01 ± 0.18x | +3.3 ± 0.5 pp, -8 ± 0%, 0.90 ± 0.01x | +9.5 ± 6.5 pp, -3 ± 2%, 1.10 ± 0.17x | 6 | 0 | 0 | 0 | 11% | 0 of 6 |
| T#3, 1.365x | team | 3 | +14.2 ± 10.3 pp, -12 ± 3%, 1.00 ± 0.17x | +3.0 ± 0.1 pp, -8 ± 0%, 0.90 ± 0.00x | +9.7 ± 9.0 pp, -4 ± 4%, 1.06 ± 0.18x | 2 | 1 | 0 | 0 | 7% | 0 of 3 |
| T#7 (multi-turn only), 0.6x | single agent | 6 | +4.8 ± 5.7 pp, -23 ± 6%, 0.46 ± 0.10x | +3.7 ± 2.0 pp, -19 ± 4%, 0.43 ± 0.04x | +1.3 ± 3.4 pp, -11 ± 6%, 0.81 ± 0.36x | 4 | 2 | 0 | 0 | 26% | 2 of 6 |
| T#7 (multi-turn only), 0.6x | team | 3 | +1.1 ± 1.8 pp, -18 ± 4%, 0.50 ± 0.17x | +0.3 ± 2.5 pp, -5 ± 11%, 0.81 ± 0.29x | +0.0 ± 1.2 pp, -14 ± 4%, 0.56 ± 0.21x | 2 | 0 | 1 | 0 | 25% | 1 of 3 |
| FreeInference (coding agents), 3.0x | single agent | 6 | +12.3 ± 13.4 pp, -23 ± 21%, 0.82 ± 0.30x | +1.7 ± 0.6 pp, -5 ± 2%, 0.99 ± 0.01x | +12.2 ± 14.2 pp, -22 ± 22%, 0.88 ± 0.33x | 2 | 0 | 4 | 0 | 34% | 2 of 6 |
| FreeInference (coding agents), 3.0x | team | 3 | +7.2 ± 2.6 pp, -15 ± 6%, 0.99 ± 0.03x | +1.3 ± 0.4 pp, -4 ± 2%, 0.98 ± 0.01x | +7.6 ± 3.8 pp, -17 ± 7%, 0.96 ± 0.01x | 0 | 0 | 3 | 0 | 7% | 0 of 3 |
| Chutes (chat), 11.0x | single agent | 6 | +8.8 ± 3.8 pp, -8 ± 2%, 0.68 ± 0.03x | +3.5 ± 0.5 pp, -4 ± 1%, 1.05 ± 0.05x | +8.6 ± 2.8 pp, -4 ± 1%, 0.73 ± 0.11x | 6 | 0 | 0 | 0 | 26% | 1 of 6 |
| Chutes (chat), 11.0x | team | 3 | +6.1 ± 0.9 pp, -5 ± 2%, 0.70 ± 0.05x | +3.5 ± 1.4 pp, -3 ± 2%, 1.08 ± 0.08x | +7.4 ± 0.5 pp, -4 ± 0%, 0.68 ± 0.04x | 1 | 0 | 2 | 0 | 17% | 0 of 3 |
| Bailian coder, 0.13x | single agent | 6 | +17.9 ± 4.1 pp, -13 ± 3%, 0.90 ± 0.04x | +6.2 ± 0.5 pp, -7 ± 1%, 0.93 ± 0.02x | +10.9 ± 5.9 pp, -4 ± 4%, 1.00 ± 0.03x | 6 | 0 | 0 | 0 | 49% | 3 of 6 |
| Bailian coder, 0.13x | team | 3 | +16.4 ± 3.8 pp, -12 ± 2%, 0.86 ± 0.02x | +6.5 ± 0.2 pp, -8 ± 1%, 0.89 ± 0.04x | +11.1 ± 2.5 pp, -5 ± 1%, 0.97 ± 0.02x | 3 | 0 | 0 | 0 | 6% | 1 of 3 |
| Bailian thinking, 0.16x | single agent | 6 | +11.3 ± 5.2 pp, -14 ± 5%, 1.63 ± 0.22x | +1.7 ± 0.6 pp, -3 ± 1%, 0.96 ± 0.01x | +9.9 ± 5.4 pp, -13 ± 5%, 1.61 ± 0.21x | 3 | 0 | 3 | 0 | 15% | 1 of 6 |
| Bailian thinking, 0.16x | team | 3 | +7.1 ± 6.0 pp, -3 ± 12%, 2.03 ± 0.72x | +0.5 ± 0.4 pp, -1 ± 1%, 0.99 ± 0.01x | +6.6 ± 7.1 pp, -1 ± 17%, 1.84 ± 0.65x | 1 | 0 | 2 | 0 | 2% | 0 of 3 |
| Mooncake toolagent, 0.22x | single agent | 6 | +5.5 ± 2.0 pp, -12 ± 4%, 0.74 ± 0.21x | +0.8 ± 0.5 pp, -4 ± 2%, 0.92 ± 0.05x | +3.6 ± 2.0 pp, -8 ± 4%, 0.81 ± 0.19x | 6 | 0 | 0 | 0 | 8% | 0 of 6 |
| Mooncake toolagent, 0.22x | team | 3 | +4.6 ± 0.2 pp, -11 ± 1%, 0.84 ± 0.07x | +0.6 ± 0.1 pp, -4 ± 0%, 0.95 ± 0.01x | +3.3 ± 0.4 pp, -6 ± 1%, 0.94 ± 0.09x | 3 | 0 | 0 | 0 | 12% | 0 of 3 |

## Per policy

| Policy | Full: goodput gain, latency | Eviction alone | Queue order alone | Uses | Passes reordered | Requests held (count of pass-holds) |
|---|---|---|---|---|---:|---:|
| t2-both-latency_guard-r1 | +17.3 pp, -27% | +16.3 pp, -27% | -0.2 pp, +1% | both | 6% | 0 |
| t2-both-latency_guard-r2 | +20.8 pp, -25% | +14.4 pp, -25% | +4.5 pp, +2% | both | 15% | 0 |
| t2-both-latency_guard-r3 | +28.5 pp, -32% | +15.5 pp, -26% | +16.9 pp, -14% | both | 11% | 0 |
| t2-both-latency_guard-r4 | +16.0 pp, -26% | +15.5 pp, -26% | -0.2 pp, -1% | eviction | 16% | 0 |
| t2-both-latency_guard-r5 | +18.8 pp, -19% | +15.5 pp, -26% | +14.5 pp, -6% | both | 15% | 0 |
| t2-both-latency_guard-r6 | +14.8 pp, -24% | +16.3 pp, -26% | -0.2 pp, -0% | eviction | 12% | 0 |
| t2-both-latency_guard-glia-r1 | +16.5 pp, -26% | +16.5 pp, -26% | +0.0 pp, +0% | eviction | 0% | 0 |
| t2-both-latency_guard-glia-r2 | +14.2 pp, -24% | +14.2 pp, -24% | +0.0 pp, +0% | eviction | 0% | 0 |
| t2-both-latency_guard-glia-r3 | +26.1 pp, -31% | +14.1 pp, -25% | +15.6 pp, -14% | both | 7% | 0 |
| t1-both-latency_guard-r1 | +10.3 pp, -33% | +11.1 pp, -34% | -1.7 pp, +5% | eviction | 14% | 0 |
| t1-both-latency_guard-r2 | +7.4 pp, -30% | +8.1 pp, -29% | +1.9 pp, -18% | both | 45% | 42,247 |
| t1-both-latency_guard-r3 | +6.7 pp, -28% | +6.7 pp, -28% | +0.0 pp, +0% | eviction | 0% | 0 |
| t1-both-latency_guard-r4 | +20.9 pp, -48% | +5.5 pp, -25% | +13.7 pp, -35% | both | 73% | 104,765 |
| t1-both-latency_guard-r5 | +6.6 pp, -30% | +4.8 pp, -15% | +2.5 pp, -20% | both | 23% | 0 |
| t1-both-latency_guard-r6 | +13.2 pp, -36% | +12.6 pp, -35% | -4.0 pp, +13% | eviction | 18% | 0 |
| t1-both-latency_guard-glia-r1 | +9.3 pp, -35% | +11.6 pp, -34% | +0.6 pp, -10% | eviction | 25% | 0 |
| t1-both-latency_guard-glia-r2 | +11.1 pp, -32% | +9.3 pp, -29% | +7.7 pp, -22% | both | 23% | 0 |
| t1-both-latency_guard-glia-r3 | +10.5 pp, -34% | +8.4 pp, -31% | +0.4 pp, -3% | both | 50% | 109,692 |
| t3-both-latency_guard-r1 | +5.5 pp, -11% | +3.2 pp, -8% | +0.1 pp, -1% | both | 1% | 0 |
| t3-both-latency_guard-r2 | +14.9 pp, -13% | +3.8 pp, -9% | +7.8 pp, -3% | both | 11% | 0 |
| t3-both-latency_guard-r3 | +8.4 pp, -8% | +2.4 pp, -8% | +4.9 pp, +0% | both | 14% | 0 |
| t3-both-latency_guard-r4 | +20.7 pp, -12% | +3.5 pp, -9% | +13.5 pp, -3% | both | 13% | 0 |
| t3-both-latency_guard-r5 | +24.3 pp, -14% | +3.5 pp, -9% | +18.1 pp, -5% | both | 16% | 0 |
| t3-both-latency_guard-r6 | +18.2 pp, -12% | +3.6 pp, -9% | +12.7 pp, -4% | both | 16% | 0 |
| t3-both-latency_guard-glia-r1 | +16.2 pp, -14% | +3.1 pp, -8% | +11.5 pp, -6% | both | 10% | 0 |
| t3-both-latency_guard-glia-r2 | +23.3 pp, -14% | +3.1 pp, -8% | +17.7 pp, -7% | both | 10% | 0 |
| t3-both-latency_guard-glia-r3 | +3.0 pp, -8% | +3.0 pp, -8% | +0.0 pp, +0% | eviction | 0% | 0 |
| t7-both-latency_guard-r1 | +0.0 pp, -17% | +0.2 pp, -12% | +0.7 pp, -14% | both | 17% | 0 |
| t7-both-latency_guard-r2 | +15.9 pp, -34% | +4.4 pp, -22% | +7.9 pp, -7% | both | 65% | 62,628 |
| t7-both-latency_guard-r3 | +1.7 pp, -22% | +3.5 pp, -18% | -1.6 pp, -15% | both | 26% | 6,042 |
| t7-both-latency_guard-r4 | +4.3 pp, -23% | +6.3 pp, -24% | +1.5 pp, -17% | eviction | 16% | 0 |
| t7-both-latency_guard-r5 | +2.1 pp, -19% | +3.6 pp, -18% | -0.5 pp, -14% | eviction | 17% | 0 |
| t7-both-latency_guard-r6 | +4.7 pp, -21% | +4.2 pp, -20% | -0.4 pp, -2% | both | 14% | 0 |
| t7-both-latency_guard-glia-r1 | -0.0 pp, -15% | -1.2 pp, +1% | +0.1 pp, -16% | queue order | 17% | 0 |
| t7-both-latency_guard-glia-r2 | +3.2 pp, -22% | +3.2 pp, -18% | +1.1 pp, -16% | both | 41% | 7,000 |
| t7-both-latency_guard-glia-r3 | +0.3 pp, -16% | -1.2 pp, +1% | -1.2 pp, -9% | both | 17% | 0 |
| fi-both-latency_guard-r1 | +5.8 pp, -14% | +2.5 pp, -7% | +6.5 pp, -13% | queue order | 6% | 0 |
| fi-both-latency_guard-r2 | +4.2 pp, -11% | +2.4 pp, -8% | +5.2 pp, -12% | queue order | 7% | 0 |
| fi-both-latency_guard-r3 | +3.4 pp, -8% | +1.1 pp, -5% | +0.5 pp, -3% | both | 92% | 224,722 |
| fi-both-latency_guard-r4 | +9.5 pp, -23% | +1.4 pp, -2% | +9.4 pp, -20% | both | 6% | 0 |
| fi-both-latency_guard-r5 | +12.0 pp, -17% | +1.2 pp, -3% | +11.3 pp, -16% | queue order | 6% | 0 |
| fi-both-latency_guard-r6 | +38.9 pp, -65% | +1.7 pp, -6% | +40.2 pp, -65% | queue order | 84% | 22,247 |
| fi-both-latency_guard-glia-r1 | +10.2 pp, -22% | +0.9 pp, -3% | +12.0 pp, -25% | queue order | 7% | 0 |
| fi-both-latency_guard-glia-r2 | +5.9 pp, -10% | +1.4 pp, -2% | +5.1 pp, -13% | queue order | 8% | 0 |
| fi-both-latency_guard-glia-r3 | +5.6 pp, -15% | +1.7 pp, -6% | +5.8 pp, -14% | queue order | 6% | 0 |
| ch-both-latency_guard-r1 | +7.1 pp, -6% | +3.0 pp, -3% | +7.8 pp, -3% | both | 17% | 0 |
| ch-both-latency_guard-r2 | +7.3 pp, -6% | +3.3 pp, -3% | +7.9 pp, -4% | both | 17% | 0 |
| ch-both-latency_guard-r3 | +6.9 pp, -8% | +3.0 pp, -3% | +6.8 pp, -4% | both | 20% | 0 |
| ch-both-latency_guard-r4 | +16.6 pp, -11% | +3.9 pp, -3% | +14.3 pp, -6% | both | 67% | 2,930 |
| ch-both-latency_guard-r5 | +7.9 pp, -7% | +4.0 pp, -4% | +7.3 pp, -4% | both | 20% | 0 |
| ch-both-latency_guard-r6 | +6.9 pp, -8% | +4.1 pp, -5% | +7.7 pp, -4% | both | 17% | 0 |
| ch-both-latency_guard-glia-r1 | +6.1 pp, -5% | +4.3 pp, -2% | +6.8 pp, -4% | queue order | 20% | 0 |
| ch-both-latency_guard-glia-r2 | +5.2 pp, -3% | +1.9 pp, -1% | +7.7 pp, -4% | queue order | 16% | 0 |
| ch-both-latency_guard-glia-r3 | +6.9 pp, -6% | +4.4 pp, -5% | +7.7 pp, -4% | both | 16% | 0 |
| bc-both-latency_guard-r1 | +20.3 pp, -13% | +6.3 pp, -7% | +16.4 pp, -8% | both | 4% | 0 |
| bc-both-latency_guard-r2 | +11.3 pp, -11% | +6.6 pp, -6% | +0.4 pp, +3% | both | 96% | 929,010 |
| bc-both-latency_guard-r3 | +22.5 pp, -18% | +6.2 pp, -6% | +9.4 pp, -5% | both | 96% | 1,245,375 |
| bc-both-latency_guard-r4 | +18.8 pp, -13% | +5.3 pp, -6% | +13.5 pp, -6% | both | 3% | 0 |
| bc-both-latency_guard-r5 | +14.8 pp, -9% | +5.8 pp, -6% | +9.7 pp, -2% | both | 90% | 1,543,905 |
| bc-both-latency_guard-r6 | +19.9 pp, -13% | +6.8 pp, -8% | +15.8 pp, -8% | both | 3% | 0 |
| bc-both-latency_guard-glia-r1 | +12.9 pp, -11% | +6.7 pp, -9% | +8.5 pp, -4% | both | 2% | 0 |
| bc-both-latency_guard-glia-r2 | +20.5 pp, -14% | +6.5 pp, -8% | +13.5 pp, -6% | both | 3% | 0 |
| bc-both-latency_guard-glia-r3 | +15.6 pp, -11% | +6.4 pp, -6% | +11.3 pp, -6% | both | 13% | 433,169 |
| bt-both-latency_guard-r1 | +16.7 pp, -16% | +2.0 pp, -3% | +15.8 pp, -17% | queue order | 1% | 0 |
| bt-both-latency_guard-r2 | +6.0 pp, -7% | +2.0 pp, -4% | +5.4 pp, -7% | queue order | 7% | 0 |
| bt-both-latency_guard-r3 | +14.9 pp, -18% | +2.0 pp, -3% | +14.4 pp, -18% | queue order | 1% | 0 |
| bt-both-latency_guard-r4 | +4.6 pp, -13% | +0.7 pp, -2% | +3.0 pp, -12% | both | 80% | 2,631,927 |
| bt-both-latency_guard-r5 | +9.6 pp, -13% | +2.1 pp, -3% | +7.1 pp, -9% | both | 1% | 0 |
| bt-both-latency_guard-r6 | +15.6 pp, -19% | +1.4 pp, -2% | +13.7 pp, -18% | both | 1% | 0 |
| bt-both-latency_guard-glia-r1 | +2.7 pp, +8% | +0.7 pp, -2% | +0.6 pp, +17% | both | 4% | 0 |
| bt-both-latency_guard-glia-r2 | +14.0 pp, -16% | +0.7 pp, -2% | +14.5 pp, -18% | queue order | 1% | 0 |
| bt-both-latency_guard-glia-r3 | +4.7 pp, -2% | +0.0 pp, +0% | +4.7 pp, -2% | queue order | 2% | 0 |
| mt-both-latency_guard-r1 | +6.9 pp, -15% | +0.7 pp, -4% | +4.8 pp, -11% | both | 8% | 0 |
| mt-both-latency_guard-r2 | +5.5 pp, -13% | +1.5 pp, -5% | +4.4 pp, -9% | both | 8% | 0 |
| mt-both-latency_guard-r3 | +6.5 pp, -14% | +0.5 pp, -3% | +4.0 pp, -9% | both | 8% | 0 |
| mt-both-latency_guard-r4 | +1.9 pp, -4% | +0.1 pp, -2% | -0.2 pp, -1% | both | 9% | 0 |
| mt-both-latency_guard-r5 | +4.9 pp, -12% | +0.7 pp, -4% | +3.1 pp, -6% | both | 8% | 0 |
| mt-both-latency_guard-r6 | +7.4 pp, -15% | +1.2 pp, -6% | +5.2 pp, -11% | both | 8% | 0 |
| mt-both-latency_guard-glia-r1 | +4.8 pp, -10% | +0.5 pp, -4% | +3.0 pp, -5% | both | 19% | 0 |
| mt-both-latency_guard-glia-r2 | +4.6 pp, -11% | +0.6 pp, -4% | +3.1 pp, -6% | both | 8% | 0 |
| mt-both-latency_guard-glia-r3 | +4.5 pp, -11% | +0.8 pp, -4% | +3.8 pp, -7% | both | 8% | 0 |
