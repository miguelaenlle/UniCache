"""LeCaR (Vietri et al., HotStorage 2018): learn online whether to evict by
recency or by frequency.

Each eviction picks LRU or LFU at random with the current weights and
remembers the victim's prefix hash in that expert's history. When a block has
to be recomputed and its hash is in a history, the expert that evicted it is
penalized. Written from the paper's description for this interface.
"""
import heapq
import math
import random

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, learning_rate=0.45, seed=0, **params):
        super().__init__(capacity_blocks, block_size)
        self.rng = random.Random(seed)
        self.lr = learning_rate
        self.discount = 0.005 ** (1.0 / capacity_blocks)
        self.w_lru = 0.5
        self.idle = {}        # id -> stamp, insertion-ordered (recency order)
        self.freq_heap = []   # (hits, seq, id, stamp)
        self.seq = 0
        self.history = ({}, {})  # hash -> eviction counter, for (LRU, LFU)
        self.clock = 0
        self.last_choice = {}    # id -> expert index, until on_evicted
        self.regrets = [0, 0]

    def on_cached(self, block, now):
        if block.is_output:
            return
        for expert, hist in enumerate(self.history):
            at = hist.pop(block.hash, None)
            if at is not None:
                self.regrets[expert] += 1
                reward = self.discount ** (self.clock - at)
                w = [self.w_lru, 1.0 - self.w_lru]
                w[1 - expert] *= math.exp(self.lr * reward)
                self.w_lru = w[0] / (w[0] + w[1])

    def on_idle(self, block, now):
        self.seq += 1
        self.idle.pop(block.id, None)
        self.idle[block.id] = block.stamp
        heapq.heappush(self.freq_heap, (block.hits, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        expert = self.last_choice.pop(block.id, None)
        if expert is None or block.is_output:
            return
        hist = self.history[expert]
        hist[block.hash] = self.clock
        self.clock += 1
        if len(hist) > self.capacity_blocks:
            del hist[next(iter(hist))]

    def select_victims(self, n, now):
        victims, chosen = [], set()
        lru_iter = iter(list(self.idle))
        while len(victims) < n:
            expert = 0 if self.rng.random() < self.w_lru else 1
            bid = None
            if expert == 1:
                while self.freq_heap:
                    _, _, cand, stamp = heapq.heappop(self.freq_heap)
                    if self.idle.get(cand) == stamp and cand not in chosen:
                        bid = cand
                        break
            if bid is None:
                expert = 0
                for cand in lru_iter:
                    if cand not in chosen:
                        bid = cand
                        break
            if bid is None:
                break
            chosen.add(bid)
            victims.append(bid)
            self.last_choice[bid] = expert
        return victims

    def stats(self):
        return {"w_lru": round(self.w_lru, 4), "regret_lru": self.regrets[0], "regret_lfu": self.regrets[1]}
