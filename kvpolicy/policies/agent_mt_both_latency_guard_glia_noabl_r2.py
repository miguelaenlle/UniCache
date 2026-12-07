"""Eviction: segmented LRU in three tiers, each oldest idle first: never-reused blocks, then
prompt blocks reused once or twice, then prompt blocks reused three times or more.
Admission: preempted requests and those that waited longer than the age cap first (arrival
order), then shortest
uncomputed prompt first."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}  # idle blocks never reused (probation), oldest first
        self.prot = {}  # idle prompt blocks reused at least once (protected), oldest first
        self.age_cap = params.get("age_cap_ms", 12000.0)
        self.ghost = {}  # hashes of evicted prompt blocks, oldest first (bounded)
        self.ghost_cap = params.get("ghost_blocks", 2 * capacity_blocks)
        self.reborn = set()  # resident blocks whose hash was evicted before: protect on idle
        self.n_reborn = 0
        # measurement: queue wait to the last pass a request was seen waiting
        self.seen = {}  # request -> [first_seen, last_seen, promoted]
        self.waits = []  # (wait_ms, promoted)
        self.prev = set()
        self.pref = {}  # promoted request -> [first_seen, first block, last prompt block, plen]

    # ---- cache ----
    def on_cached(self, block, now):
        if block.hash in self.ghost:  # recomputed after we evicted it: it is reused
            self.reborn.add(block.id)
            self.n_reborn += 1
        p = self.pref.get(block.request)
        if p is not None and not block.is_output:
            if p[1] is None:
                p[1] = now
            p[2] = now

    def on_idle(self, block, now):
        if block.is_output or not (block.hits or block.id in self.reborn):
            self.idle[block.id] = None
        else:
            self.prot[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.prot.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.prot.pop(block.id, None)
        self.reborn.discard(block.id)
        if not block.is_output:
            ghost = self.ghost
            ghost.pop(block.hash, None)
            ghost[block.hash] = None
            if len(ghost) > self.ghost_cap:
                del ghost[next(iter(ghost))]

    def select_victims(self, n, now):
        v = list(islice(self.idle, n))
        if len(v) < n:
            v.extend(islice(self.prot, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        age_cap = self.age_cap
        seen, ids = self.seen, set()
        urgent, rest = [], []
        for i, w in enumerate(waiting):
            r = w.request
            ids.add(r)
            old = w.preempted or now - w.first_seen > age_cap
            e = seen.get(r)
            if e is None:
                e = seen[r] = [w.first_seen, now, False]
            e[1] = now
            e[2] = e[2] or old
            if old:
                urgent.append(i)
                if r not in self.pref:
                    self.pref[r] = [w.first_seen, None, None, w.prompt_tokens]
            else:
                rest.append((w.prompt_tokens - w.computed_tokens, i))
        for r in self.prev - ids:
            e = seen.pop(r)
            self.waits.append((e[1] - e[0], e[2]))
        self.prev = ids
        rest.sort()
        return urgent + [i for _, i in rest]

    def stats(self):
        prom = [w for w, p in self.waits if p]
        nonp = [w for w, p in self.waits if not p]
        ws = sorted(w for w, _ in self.waits)
        return {
            "reborn_blocks": self.n_reborn, "admissions": len(ws),"promoted": len(prom),
            "promoted_wait_mean": round(sum(prom) / len(prom)) if prom else 0,
            "nonpromoted_wait_mean": round(sum(nonp) / len(nonp)) if nonp else 0,
            "wait_p99": round(ws[len(ws) * 99 // 100]) if ws else 0,
            "wait_max": round(ws[-1]) if ws else 0,
            # top promoted by first-seen -> last prompt block: total/wait/prefill/plen
            "prom_total_wait_prefill_plen": [
                "%d/%d/%d/%d" % (c - a, b - a, c - b, n) for a, b, c, n in sorted(
                    (p for p in self.pref.values() if p[2] is not None),
                    key=lambda p: p[0] - p[2])[:6]],
        }
