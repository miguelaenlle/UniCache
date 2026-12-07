"""Eviction: generated-token blocks first (never reused), then prompt blocks of
single-request sessions by idle time, then those of multi-request sessions,
ordered by idle time minus the session's mean gap between requests
(slow-returning sessions go first). Admission: highest response ratio next."""
import heapq
from itertools import islice

from kvpolicy.api import Policy as Base

TIER = 1e12  # multi-request sessions form a strict tier above the rest


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # insertion-ordered: oldest idle first
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.sess_req = {}  # session -> [last request, requests]
        self.sess_arr = {}  # session -> [first arrival, last arrival, requests]
        self.sess_svc = {}  # session -> [sum of service ms (admit to end), requests]
        self.svc_all = [0.0, 0]
        self.req = {}  # request -> [admit, end]

    # ---- cache ----
    def on_cached(self, block, now):
        r = self.req.get(block.request)
        if r is not None and r[0] is None:
            r[0] = now  # first block computed: admitted by now
        sess = block.session
        if sess is not None:
            s = self.sess_req.get(sess)
            if s is None:
                self.sess_req[sess] = [block.request, 1]
            elif s[0] != block.request:
                s[0], s[1] = block.request, s[1] + 1

    def on_idle(self, block, now):
        r = self.req.get(block.request)
        if r is not None and r[1] is None:
            r[1] = now  # first block going idle: the request has ended
            if r[0] is not None:
                svc = now - r[0]
                self.svc_all[0] += svc
                self.svc_all[1] += 1
                if block.session is not None:
                    v = self.sess_svc.setdefault(block.session, [0.0, 0])
                    v[0] += svc
                    v[1] += 1
        if block.is_output:
            self.idle_out[block.id] = None
            return
        s = self.sess_req.get(block.session)
        multi = s is not None and s[1] > 1
        key = now + (TIER if multi else 0.0)
        a = self.sess_arr.get(block.session)
        if multi and a is not None and a[2] > 1:
            # count slow-returning sessions as idle for one extra mean gap
            # between request arrivals (excludes queueing)
            key -= (a[1] - a[0]) / (a[2] - 1)
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims = list(islice(self.idle_out, n))
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) != e[3]:
                continue
            del idle[bid]
            victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        req = self.req
        for w in waiting:
            if w.request not in req:
                if w.session is not None:
                    a = self.sess_arr.get(w.session)
                    if a is None:
                        self.sess_arr[w.session] = [w.first_seen, w.first_seen, 1]
                    else:
                        a[1], a[2] = w.first_seen, a[2] + 1
                req[w.request] = [None, None]
        nw = len(waiting)
        if nw < 2:
            return list(range(nw))
        # highest response ratio next: (wait + predicted service) / predicted
        # service, where a request is predicted to take as long as its
        # session's past requests (else the mean of all requests)
        sa, ss = self.svc_all, self.sess_svc
        dflt = sa[0] / sa[1] if sa[1] else 1.0

        def key(i):
            w = waiting[i]
            v = ss.get(w.session)
            pred = max(1.0, v[0] / v[1] if v else dflt)
            return -(now - w.first_seen + pred) / pred

        return sorted(range(nw), key=key)
