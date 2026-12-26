"""D2 P2P prototype subpackage (env-gated, default off)."""
from sglang.srt.layers.wz_peer.peer_allreduce import enabled, peer_allreduce_2rank

__all__ = ["enabled", "peer_allreduce_2rank"]
