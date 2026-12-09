"""Alternative queueing rules for the runtime's Batcher, as subclasses (their code is not copied).

The runtime orders waiting tenants by `(served count, tenant id)`. Two effects follow:
- Ties go to the lowest tenant id. A tenant that starts queueing copies the lowest waiting
  count and a tenant's count is deleted when its queue empties, so tenants that each keep one
  request in flight all sit at the same count, and the batch goes to the lowest ids every time.
- A tenant's second queued request waits until fewer than a batch of tenants sit below it.

Rules here, chosen with ROUTER_SCHEDULER (test only):
- "age_tie": the runtime's order, but ties go to the tenant whose oldest request has waited
  longest instead of the lowest id. The upstream form is a one-line change to the sort key.
- "sfq": start-time fair queueing in the style of Goyal, Vin and Cheng (1996). A virtual time
  that only moves forward (the start count of the last job served), and a tenant that starts
  queueing again begins at max(lowest waiting count, virtual time, its own last finish), so a
  short idle gap does not erase what it was just served. Only served jobs are charged. It keeps
  the runtime's "lowest waiting count" floor, so a light tenant still goes ahead of a flood.
"""


class _OldestFirst(str):
    """A tenant id that, when two tenants tie on served count, sorts by its oldest waiting
    request instead of by its text. Equality and hashing stay those of the plain id."""

    def __new__(cls, name, queues):
        tenant = super().__new__(cls, name)
        tenant.queues = queues
        return tenant

    def __lt__(self, other):
        return self.queues[self][0].enqueued < self.queues[other][0].enqueued


def age_tie_batcher_class(service):
    class AgeTieBatcher(service.Batcher):
        def submit(self, tenant, ids, admitted=False, head=None, key=None):
            return super().submit(_OldestFirst(tenant, self.queues), ids, admitted, head, key)

    return AgeTieBatcher


def sfq_batcher_class(service):
    class FairBatcher(service.Batcher):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.virtual = 0  # start count of the last job served; never decreases
            self.finished = {}  # tenant -> count its last served job finished at
            self.expiring = False

        def submit(self, tenant, ids, admitted=False, head=None, key=None):
            with self.cond:  # a reentrant lock: the parent's submit takes it again
                fresh = tenant not in self.queues
                future = super().submit(tenant, ids, admitted, head, key)
                if fresh and tenant in self.served:
                    self.served[tenant] = max(self.served[tenant], self.virtual, self.finished.get(tenant, 0))
            return future

        def _pop(self, tenant):
            start = self.served[tenant]
            job = super()._pop(tenant)
            if not self.expiring and not job.future.cancelled():  # charge served jobs only
                self.virtual = max(self.virtual, start)
                self.finished[tenant] = start + len(job.ids)
            if len(self.finished) > 4096:  # counts below the virtual time no longer matter
                self.finished = {t: c for t, c in self.finished.items() if c > self.virtual}
            return job

        def _expire(self):
            self.expiring = True
            try:
                super()._expire()
            finally:
                self.expiring = False

    return FairBatcher


def batcher_class(service, policy):
    if policy == "age_tie":
        return age_tie_batcher_class(service)
    if policy == "sfq":
        return sfq_batcher_class(service)
    raise ValueError(f"unknown ROUTER_SCHEDULER {policy!r}")


def install(service, policy):
    """Make the runtime build this Batcher (its Engine looks the class up at construction)."""
    service.Batcher = batcher_class(service, policy)
