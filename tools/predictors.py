"""Next-block predictors for COMA-KV's skid buffer (research only; coma-kv is not changed).

The shipped policy stages similarity-neighbours of the first 2 selected block ids, in the
same step, right before they are read, so it rarely guesses next step's blocks (probe:
~10% of cold wakeups avoided). The margin predictor instead stages, after this step's
gather, the best-scoring blocks that just missed this step's top-k and are not yet
resident: decode queries drift slowly, so those are the likeliest new entrants next step.
Staging runs on the arena's async path (CPU executor / CUDA prefetch stream), so it
overlaps the rest of the step.

Self-test: python tools/predictors.py --coma-kv "e:/coma kv/coma-kv"
"""
import torch
import torch.nn.functional as F


def make_margin_cache(TieredComaCache):
    class MarginPrefetchCache(TieredComaCache):
        def __init__(self, *args, margin=4, **kw):
            super().__init__(*args, **kw)
            if not 1 <= margin <= self.skid_capacity:
                raise ValueError("margin must be in 1..skid_capacity")
            self.margin = margin
            self._pred = {}

        def _build_arena_for_prefill(self, layer_idx, k, v):
            super()._build_arena_for_prefill(layer_idx, k, v)
            # Same tier layout as the base cache; only the base prefetch rule is switched off.
            if layer_idx in self._skid_buffers:
                self._skid_buffers[layer_idx].adjacency = {}

        def _select_active_blocks(self, layer_idx, probe_k):
            centroids = self.centroids_k.get(layer_idx)
            if self._explicit_block_hint is not None or centroids is None or self._arena is None:
                return super()._select_active_blocks(layer_idx, probe_k)
            n = centroids.shape[0]
            k = self._n_selected_blocks()
            q = F.normalize(probe_k[:, :, -1, :].float().reshape(1, -1), dim=-1)
            c = F.normalize(centroids.reshape(n, -1), dim=-1)
            scores = torch.matmul(q, c.t()).squeeze(0)
            ranked = torch.topk(scores, k=min(n, k + 4 * self.margin)).indices.tolist()
            hot = self._arena.hot_resident_blocks[layer_idx]
            skid = self._arena.skid_resident[layer_idx]
            self._pred[layer_idx] = [b for b in ranked[k:] if b not in hot and b not in skid][: self.margin]
            return sorted(ranked[:k])

        def _update_tiered(self, key_states, value_states, layer_idx):
            out = super()._update_tiered(key_states, value_states, layer_idx)
            pred = self._pred.pop(layer_idx, None)
            if pred and self.use_skid_buffer:
                self._arena.stage_warm_blocks_async(layer_idx, pred)  # for the next step
            return out

    return MarginPrefetchCache


def _self_test(coma_kv):
    """Tiny synthetic run (seconds): the query drifts slowly through block-structured keys.
    Checks that the margin predictor gets skid hits and fewer cold wakeups than skid OFF."""
    import sys
    sys.path.insert(0, coma_kv)
    from coma_kv import TieredComaCache
    torch.manual_seed(0)
    L, H, D, bs, nb, steps = 2, 2, 16, 16, 64, 48
    base = torch.randn(nb, H, 1, D)
    keys = (base + 0.05 * torch.randn(nb, H, bs, D)).reshape(1, H, nb * bs, D)  # [1,H,T,D]
    keys = torch.cat([torch.randn(1, H, 16, D), keys], dim=2)                  # sink
    vals = torch.randn_like(keys)
    # query walks from block 0 to block nb-1, so the relevant set shifts by ~1 block per step
    probes = [torch.lerp(base[int(i * (nb - 1) / steps)], base[min(nb - 1, int(i * (nb - 1) / steps) + 1)], 0.5)
              .reshape(1, H, 1, D) for i in range(steps)]

    def run(cls, skid, **kw):
        c = cls(num_layers=L, num_kv_heads=H, head_dim=D, sink_size=16, block_size=bs,
                max_seq_len=keys.shape[2] + steps + 16, salience_ratio=0.1, enable_tiered_arena=True,
                use_skid_buffer=skid, prefetch_blocks=2, skid_capacity=8, max_active_blocks=16,
                full_materialization=False, **kw)
        for l in range(L):
            c.update(keys, vals, l)
        cold = hits = 0
        for p in probes:
            for l in range(L):
                c.update(p, torch.randn_like(p), l)
            c._arena.flush_prefetch()
            cold += c.last_cold_blocks_resuscitated
            hits += c.last_skid_hits
        c.close()
        return cold, hits

    off = run(TieredComaCache, False)
    base_on = run(TieredComaCache, True)
    margin = run(make_margin_cache(TieredComaCache), True, margin=4)
    print(f"cold wakeups / skid hits  off={off}  base_on={base_on}  margin={margin}")
    assert margin[1] > 0, "margin predictor produced no skid hits"
    assert margin[0] < off[0], "margin predictor did not reduce cold wakeups"
    print("self-test OK")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--coma-kv", default="e:/coma kv/coma-kv")
    _self_test(ap.parse_args().coma_kv)
