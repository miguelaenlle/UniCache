| Policy | T#2 held-out, 8,000 blocks, 1.0x | T#2 tune, 8,000 blocks, 0.9x | T#1 held-out, 13,000 blocks, 0.6x | T#1 tune, 13,000 blocks, 0.5x | T#3 held-out, 13,000 blocks, 1.365x | T#3 tune, 13,000 blocks, 1.365x |
|---|---:|---:|---:|---:|---:|---:|
| LRU | 5,347 ms | 3,519 ms | 3,674 ms | 3,391 ms | 10,102 ms | 7,814 ms |
| FIFO | 6,016 ms | 4,245 ms | 4,975 ms | 4,940 ms | 10,389 ms | 8,057 ms |
| LeCaR | 4,647 ms | 3,342 ms | 3,428 ms | 3,684 ms | 10,075 ms | 7,777 ms |
| LFU | 4,245 ms | 3,126 ms | 5,553 ms | 5,501 ms | 9,994 ms | 7,627 ms |
| Output first | 4,609 ms | 3,290 ms | 3,506 ms | 2,991 ms | 9,249 ms | 7,334 ms |
| Task-aware (uses task labels) | 4,253 ms | 3,080 ms | 3,086 ms | 3,544 ms | 9,242 ms | 7,279 ms |
| Agent single, round a | 4,115 ms | 2,986 ms | 2,680 ms | 2,818 ms | 9,249 ms | 7,334 ms |
| Agent multi, round a | 3,860 ms | 2,909 ms | 2,788 ms | 2,710 ms | 9,249 ms | 7,334 ms |
| Agent single, round b | 3,946 ms | 2,920 ms | 2,512 ms | 2,518 ms | 9,540 ms | 7,250 ms |
| Agent multi, round b | 3,924 ms | 2,916 ms | 2,736 ms | 2,673 ms | — | — |
| OPT (offline, maximizes hits) | 3,287 ms | 2,727 ms | 1,475 ms | 1,277 ms | 7,724 ms | 6,220 ms |
