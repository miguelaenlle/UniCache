"""State shared by the eviction and scheduling bridges within one replay.

When one policy object decides both eviction and queue order ("joint" runs), the
eviction bridge puts it here and the scheduling bridge picks it up.
"""
evict_policy = None
