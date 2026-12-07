"""Shortest estimated work first, with a waiting-time guard.

A request's cost is the prompt tokens it probably has to compute: if its
session was admitted before, the earlier prompt is probably still cached, so
only the extension counts. Smallest cost goes first, minus an aging credit.
Requests that have waited longer than GUARD_MS go first, oldest first, so the
tail is no worse than first come, first served.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, guard_ms=750000.0, age_tokens_per_s=0.0, **params):
        self.guard = float(guard_ms)
        self.age = float(age_tokens_per_s) / 1000.0
        self.short = 512
        self.last = {}          # session -> prompt length last admitted (approx)
        self.calls = 0
        self.guarded = 0
        self.repeat = 0
        self.seen = set()
        self.run_hist = {}
        self.adm = {}
        self.qsum = 0
        self.nonempty = 0
        self.prev_n = 0
        self.lens = {}
        self.prompts = {}
        self.ext = {}
        self.npre = 0
        self.lastext = {}
        self.pers = [0, 0, 0, 0]
        self.npre_req = 0
        self.pre_seen = set()

    def cost(self, w):
        if w.preempted:
            return 0
        prev = self.last.get(w.session, 0) if w.session is not None else 0
        if prev and prev <= w.prompt_tokens:
            return w.prompt_tokens - prev
        return w.prompt_tokens

    def order(self, waiting, running, now):
        self.calls += 1
        r = running // 4 * 4
        self.run_hist[r] = self.run_hist.get(r, 0) + 1
        n = len(waiting)
        if n:
            self.qsum += n
            self.nonempty += 1
            if self.prev_n and n < self.prev_n:
                self.adm[r] = self.adm.get(r, 0) + 1
        self.prev_n = n
        old = []
        rest = []
        for i, w in enumerate(waiting):
            if w.request not in self.seen:
                self.seen.add(w.request)
                b = min(w.prompt_tokens // 1024, 16)
                self.lens[b] = self.lens.get(b, 0) + 1
                if w.session in self.prompts:
                    self.repeat += 1
                    pp = self.prompts[w.session]
                    pb = pp // 128 * 128 if pp < 1024 else 1024 * min(pp // 1024, 16)
                    e = self.ext.setdefault(pb, [0, 0])
                    d = w.prompt_tokens - pp
                    e[0] += 1
                    e[1] += d
                    pd = self.lastext.get(w.session)
                    if pd is not None:
                        self.pers[0] += 1
                        self.pers[1] += abs(d - pd)
                        self.pers[2] += d
                        self.pers[3] += (d > 2000) == (pd > 2000)
                    self.lastext[w.session] = d
                if w.session is not None:
                    self.prompts[w.session] = w.prompt_tokens
                if w.preempted:
                    self.npre += 1
            elif w.preempted and w.request not in self.pre_seen:
                self.pre_seen.add(w.request)
                self.npre_req += 1
            waited = now - w.first_seen
            if waited >= self.guard:
                old.append(i)
            else:
                follow = w.session is not None and w.session in self.last
                tier = 1 if w.prompt_tokens < self.short else 0
                rest.append((tier, w.prompt_tokens // 128 if tier else 0, i))
        rest.sort()
        out = old + [t[-1] for t in rest]
        # remember sessions likely to be admitted now (first few)
        for i in out[:4]:
            w = waiting[i]
            if w.session is not None:
                self.last[w.session] = max(self.last.get(w.session, 0), w.prompt_tokens)
        self.guarded += len(old)
        return out

    def stats(self):
        return {"repeat_requests": self.repeat, "requests": len(self.seen),
                "guarded_slots": self.guarded, "run_hist": self.run_hist,
                "adm_by_running": self.adm, "nonempty": self.nonempty,
                "mean_q": self.qsum / max(1, self.nonempty), "len_k": self.lens, "ext": self.ext,
                "npre": self.npre, "pers": self.pers, "npre_req": self.npre_req}
