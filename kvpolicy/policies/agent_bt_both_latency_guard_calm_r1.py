"""Joint policy.

Eviction, in class order, least recently idle first within a class:
generated-token blocks (never reused), unshared prompt blocks of sessions
seen once, unshared prompt blocks of multi-request sessions, then prompt
blocks another request has reused (shared prefixes such as system prompts).

Admission: shortest expected job first. Decode dominates a request's time and
output length depends strongly on the prompt: short prompts generate ~8k
tokens, long ones ~1.7k, and many prompts come from templates with an exact
length. Follow-up turns generate less than first turns. The expected output is
learned online from finished requests, at three levels shrunk toward each
other: a prior by prompt-length range, a log-length bucket, and the exact
length to 16 tokens, each split by first turn / follow-up. Requests waiting
longer than STARVE_MS go first in arrival order to protect the tail.
"""
import bisect
import collections
import math

from kvpolicy.api import Policy as Base

EDGES = [256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 16384]
PRIOR = [8000, 8000, 3500, 3000, 2000, 2000, 1700, 1700, 1700, 1700]
K_COARSE = 20.0       # prior weight for a log-length bucket, in requests
K_FINE = 8.0          # coarse weight for an exact-length group, in requests
FOLLOWUP = 0.5        # prior factor for follow-up turns
K_PREV = 2.0          # model weight against the session's last output
AGE_TOK_PER_MS = 0.0  # expected output tokens forgiven per ms waited
STARVE_MS = 450000.0
GONE_MAX = 200000     # evicted prompt-block hashes remembered  # waited longer than this: served first, FCFS


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}     # idle output blocks, oldest first
        self.idle = {}    # idle unshared prompt blocks of one-request sessions
        self.multi = {}   # idle unshared prompt blocks of multi-request sessions
        self.shared = {}  # idle prompt blocks that some other request reused
        self.sess_reqs = {}   # session -> requests seen
        self.info = {}        # request -> (prompt tokens, coarse key, fine key, prediction)
        self.coarse = collections.defaultdict(lambda: [0.0, 0])
        self.fine = collections.defaultdict(lambda: [0.0, 0])
        self.gone = {}        # hashes of evicted prompt blocks, oldest first
        self.last_out = {}   # session -> output tokens of its last finished request
        self.learned = 0
        self.starved = 0

    # ---- output-length model ----
    def predict(self, p, follow):
        ck = (int(4 * math.log2(p + 1)), follow)
        fk = (p >> 4, follow)
        prior = PRIOR[bisect.bisect_right(EDGES, p)] * (FOLLOWUP if follow else 1.0)
        cs, cn = self.coarse[ck]
        cm = (cs + K_COARSE * prior) / (cn + K_COARSE)
        fs, fn = self.fine[fk]
        return ck, fk, (fs + K_FINE * cm) / (fn + K_FINE)

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            # blocks turn idle tail first: the first output block seen is the last
            inf = self.info.pop(block.request, None)
            if inf is not None:
                o = max(0, (block.depth + 1) * self.block_size - inf[0])
                c = self.coarse[inf[1]]
                c[0] += o
                c[1] += 1
                f = self.fine[inf[2]]
                f[0] += o
                f[1] += 1
                self.learned += 1
                self.last_out[block.session] = o
        elif block.hits or block.hash in self.gone:
            self.shared[block.id] = None
        elif self.sess_reqs.get(block.session, 0) > 1:
            self.multi[block.id] = None
        else:
            self.idle[block.id] = None

    def on_evicted(self, block, now):
        if not block.is_output:
            self.gone[block.hash] = None
            if len(self.gone) > GONE_MAX:
                del self.gone[next(iter(self.gone))]
        self.on_hit(block, now, True)

    def on_hit(self, block, now, was_idle):
        bid = block.id
        self.out.pop(bid, None)
        self.idle.pop(bid, None)
        self.multi.pop(bid, None)
        self.shared.pop(bid, None)

    def select_victims(self, n, now):
        v = []
        for d in (self.out, self.idle, self.multi, self.shared):
            for bid in d:
                if len(v) >= n:
                    return v
                v.append(bid)
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        if not waiting:
            return []
        info, sess = self.info, self.sess_reqs
        keys = []
        for i, w in enumerate(waiting):
            inf = info.get(w.request)
            if inf is None:
                n = sess.get(w.session, 0) + 1
                sess[w.session] = n
                ck, fk, pred = self.predict(w.prompt_tokens, n > 1)
                prev = self.last_out.get(w.session)
                if prev is not None:
                    pred = (K_PREV * pred + prev) / (K_PREV + 1)
                inf = info[w.request] = (w.prompt_tokens, ck, fk, pred)
            age = now - w.first_seen
            if w.preempted:
                k = (0, 0.0)
            elif age > STARVE_MS:
                k = (1, w.first_seen)
                self.starved += 1
            else:
                k = (2, inf[3] - AGE_TOK_PER_MS * age)
            keys.append((k, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"learned": self.learned, "starved_passes": self.starved,
                "idle_classes": [len(self.out), len(self.idle), len(self.multi), len(self.shared)]}
