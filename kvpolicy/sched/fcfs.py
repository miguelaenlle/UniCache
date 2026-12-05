"""First come, first served: vLLM's default. Leaves the queue as it is."""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def order(self, waiting, running, now):
        return list(range(len(waiting)))
