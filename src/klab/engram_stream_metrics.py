"""Names and export bounds for opt-in token Engram stream diagnostics."""

import re

MAX_STREAMS_PER_SITE = 8
MAX_STREAMS_PER_MODEL = 16

STREAM_METRICS = {
    "lookup_count": ("lookup_count", "Lookups"),
    "unique_addresses": ("unique_addresses", "Distinct rows"),
    "collision_count": ("collision_count", "Repeated reads"),
    "bucket_reuse_rate": ("bucket_reuse_rate", "Reuse"),
    "table_utilization": ("table_utilization", "Utilization"),
    "maximum_address_fraction": ("maximum_address_fraction", "Busiest row share"),
    "retrieved_value_norm": ("value_norm", "Retrieved row norm (L2)"),
}


STREAM_KEY = re.compile(
    r"engram/(?:port/(?P<port>[0-9]+)/)?stream/"
    r"order_(?P<order>[0-9]+)/head_(?P<head>[0-9]+)/(?P<metric>[a-z_]+)"
)


def stream_prefix(site: str, order: int, head: int) -> str:
    """Identify an observed stream by its logical site, n-gram order and hash head."""
    return f"{site}stream/order_{order}/head_{head}/"
