"""Joint policy: eviction + admission order."""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # generated-token blocks: never reused, evict first
        self.idle_short = {}  # never-hit blocks of short prompts: these are not reused
        self.cold_bonus = 30000.0  # ms
        self.heap = []
        self.seq = 0
        self.idle = {}  # id -> stamp of the live heap entry
        self.reuse = Counter()
        self.out_blocks = Counter()
        self.running_hist = Counter()
        self.max_slots = 32
        self.max_hold = 1e12  # ms a long prompt may be held back
        self.reserve = 18  # slots long prompts may not take
        self.evict_age = Counter()
        self.req_depth = {}  # request -> deepest prompt block it cached
        self.short_blocks = 128  # prompts under 2k tokens
        self.seen = {}
        self.plen = Counter()
        self.sess = Counter()
        self.hits_depth = Counter()
        self.hit_blocks = 0
        self.hit_same_sess = 0
        self.qlen = Counter()
        self.floor = 2048  # prompts shorter than this rank as equals (FCFS)
        self.mid_lo = 512  # 512-2k prompts go ahead of short ones
        self.mid_base = 0
        self.preempted = 0
        self.age = 0.4  # prompt tokens forgiven per ms waited

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks[block.request] += 1
        else:
            r = block.request
            if block.depth >= self.req_depth.get(r, -1):
                self.req_depth[r] = block.depth

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        elif block.hits == 0 and self.req_depth.get(block.request, 0) < self.short_blocks:
            self.idle_short[block.id] = None
        else:
            # LRU, but a block nobody has reused yet counts as idle `cold_bonus` ms longer
            k = now - (self.cold_bonus if block.hits == 0 else 0)
            self.seq += 1
            self.idle[block.id] = block.stamp
            heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp, now))

    def _drop(self, bid):
        self.idle.pop(bid, None)
        self.idle_short.pop(bid, None)
        self.idle_out.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self.hit_blocks += 1
        if was_idle and not block.is_output and block.idle_since is not None:
            self.reuse[min(int(now - block.idle_since) // 10000, 30)] += 1
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        out = []
        for d in (self.idle_out, self.idle_short):
            for bid in d:
                if len(out) >= n:
                    return out
                out.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(out) < n:
            _, _, bid, stamp, t = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                out.append(bid)
                self.evict_age[min(int(now - t) // 10000, 30)] += 1
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        self.qlen[min(len(waiting) // 5, 20)] += 1
        for w in waiting:
            if w.request not in self.seen:
                p = w.prompt_tokens
                b = 0 if p < 128 else 1 if p < 256 else 2 if p < 512 else 3 if p < 2048 else 4 if p < 4096 else 5 if p < 8192 else 6
                self.seen[w.request] = b
                self.plen[b] += 1
                self.sess[w.session] += 1
            if w.preempted:
                self.preempted += 1
        a, floor = self.age, self.floor

        def key(i):
            w = waiting[i]
            p = w.prompt_tokens
            base = self.mid_base if self.mid_lo <= p < floor else max(p, floor)
            if self.sess[w.session] > 1:  # a follow-up turn: its prefix is cached, it is cheap
                base = -floor
            return (not w.preempted, base - a * (now - w.first_seen))
        self.running_hist[running] += 1
        idx = sorted(range(len(waiting)), key=key)
        if running >= self.max_slots - self.reserve:
            # keep the last slots for short prompts: long ones decode for tens of seconds
            idx = [i for i in idx if waiting[i].prompt_tokens < floor or waiting[i].preempted
                   or self.sess[waiting[i].session] > 1
                   or now - waiting[i].first_seen > self.max_hold]
        return idx

    def stats(self):
        ob = {}
        for r, b in self.seen.items():
            o = self.out_blocks.get(r, 0)
            s = ob.setdefault(b, [0, 0, 0, Counter()])
            s[0] += 1
            s[1] += o
            s[2] += o * o
            s[3][min(o // 4, 15)] += 1
        ob = {b: [s[0], round(s[1] / s[0], 2), round((s[2] / s[0] - (s[1] / s[0]) ** 2) ** 0.5, 2),
                  dict(sorted(s[3].items()))] for b, s in ob.items()}
        return {
            "out_blocks_by_plen": ob,
            "running_hist": dict(sorted(self.running_hist.items())),
            "plen": dict(self.plen),
            "seen": len(self.seen),
            "preempted_seen": self.preempted,
            "sessions": len(self.sess),
            "multi_sess": sum(1 for v in self.sess.values() if v > 1),
            "hit_blocks": self.hit_blocks,
            "reuse_10s": dict(sorted(self.reuse.items())),
            "evict_age_10s": dict(sorted(self.evict_age.items())),
        }
