"""Joint policy: frequency- and session-aware eviction, shortest-uncached-work-first admission.

Eviction: generated-token blocks go first (never reused here), then prompt blocks
by hits (shared prefixes) plus a bonus for sessions that have already sent two or
more requests (they return ~80% of the time, single-request sessions ~14%); ties
go to the block idle longest, which keeps a request's tail leaving before its head.

Admission: shortest job first on the prompt tokens a request still has to compute,
discounting the prefix its session is estimated to have in cache. Mild aging and a
hard cap on waiting stop long prompts from starving.
"""
import heapq

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 0.04    # 40 tokens of credit per second waited
VALUE_MS = 30000.0     # eviction key = time idle + VALUE_MS * value; large -> LFU, 0 -> LRU
SESSION_BONUS = 1.0       # value per earlier request, for blocks of sessions that sent 2+
HIT_CAP = 4               # hits beyond this add no value
SESSION_CAP = 1           # at most this many earlier requests count
SPARE_QUEUED = True       # keep idle blocks of sessions with a queued request
OUT_BLOCK_TOKENS = 0.0  # admission cost of one predicted output block, in prompt tokens
STARVE_MS = 20000.0     # past this wait, go ahead of everything, oldest first


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}          # id -> stamp of the live heap entry
        self.seq = 0
        self.waiting_sess = set()   # sessions with a request in the queue at the last order()
        self.n_spared_lost = 0
        self.sess_last = {}     # session -> last request id seen
        self.sess_reqs = {}     # session -> number of requests seen
        self.sess_contig = {}   # session -> contiguous prompt blocks cached from depth 0
        self.n_starved = 0
        self.req_out = {}       # request -> output blocks cached (measurement only)
        self.req_base = {}      # request -> depth of its first output block
        self.req_sess = {}

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output:
            r = block.request
            if r not in self.req_out:
                self.req_out[r] = 0
                self.req_base[r] = block.depth
                self.req_sess[r] = s
            self.req_out[r] += 1
            return
        if s is None:
            return
        if self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1
        c = self.sess_contig.get(s, 0)
        if block.depth == c:
            self.sess_contig[s] = c + 1

    def on_idle(self, block, now):
        if block.is_output:
            c, k = 0, 0.0
        else:
            v = 1 + min(block.hits, HIT_CAP)
            r = self.sess_reqs.get(block.session, 0)
            if r >= 2:
                v += SESSION_BONUS * min(r - 1, SESSION_CAP)
            c, k = 1, now + VALUE_MS * v
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (c, k, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            c = self.sess_contig.get(s)
            if c is not None and block.depth < c:
                self.sess_contig[s] = block.depth

    def select_victims(self, n, now):
        victims, heap, idle, waiting = [], self.heap, self.idle, self.waiting_sess
        spared = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[3]
            if idle.get(bid) == e[4]:
                if e[0] and e[5] in waiting:
                    spared.append(e)    # a queued request of this session will reuse it
                    continue
                del idle[bid]
                victims.append(bid)
        for e in spared:
            if len(victims) < n:        # nothing else left: give up spared blocks, cheapest first
                del idle[e[3]]
                victims.append(e[3])
                self.n_spared_lost += 1
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        contig = self.sess_contig
        if SPARE_QUEUED:
            self.waiting_sess = {w.session for w in waiting if w.session is not None}
        keys = []
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if waited > STARVE_MS:
                keys.append((0, w.first_seen, i))
                self.n_starved += 1
                continue
            work = w.prompt_tokens - w.computed_tokens
            s = w.session
            if s is not None and not w.preempted:
                work -= min(contig.get(s, 0) * bs, w.prompt_tokens - 1)
            last = self.sess_last.get(s) if s is not None else None
            if last is not None and last != w.request:
                out = self.req_out.get(last, 0)
            else:
                p = w.prompt_tokens
                out = 8.5 if p < 512 else 7.0 if p < 2048 else 1.4 if p < 4096 else 0.9
            keys.append((1, max(work, 0) + OUT_BLOCK_TOKENS * out - AGE_TOKENS_PER_MS * waited, i))
        keys.sort()
        return [k[2] for k in keys]

    def stats(self):
        outs = list(self.req_out.values())
        g = sum(outs) / max(len(outs), 1)
        prev, d_sess, d_glob, n = {}, 0.0, 0.0, 0
        bins = {}
        for r, o in self.req_out.items():
            s = self.req_sess[r]
            if s is not None and s in prev:
                d_sess += abs(o - prev[s])
                d_glob += abs(o - g)
                n += 1
            prev[s] = o
            b = self.req_base[r]
            key = "<32" if b < 32 else "<128" if b < 128 else "<256" if b < 256 else ">=256"
            t = bins.setdefault(key, [0, 0, 0])
            t[0] += 1
            t[1] += o
            t[2] += o * o
        return {"out_reqs": len(outs), "out_mean_blocks": g,
                "out_p50": sorted(outs)[len(outs) // 2] if outs else 0,
                "out_p90": sorted(outs)[len(outs) * 9 // 10] if outs else 0,
                "followups": n, "mae_prev_session": d_sess / max(n, 1),
                "mae_global_on_followups": d_glob / max(n, 1),
                "by_prompt_blocks": {k: [v[0], v[1] / v[0], (v[2] / v[0] - (v[1] / v[0]) ** 2) ** 0.5] for k, v in bins.items()},
                "spared_blocks_lost": self.n_spared_lost,
                "sessions_seen": len(self.sess_reqs),
                "multi_request_sessions": sum(1 for v in self.sess_reqs.values() if v >= 2),
                "starved_admission_entries": self.n_starved}
