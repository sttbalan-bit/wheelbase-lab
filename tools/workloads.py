"""Decode workloads for wheelbase A/B runs.

build_scaling_workload: like coma-kv's build_multihop_workload (same return shape),
but the number of multi-hop jumps H scales with context:
    H = max(1, round(hops_per_1k_tokens * ctx_tokens / 1024))
Jumps are spread evenly over the post-warmup steps (fixed num_steps, so eta stays
comparable across contexts) and each lands on a distinct archived anchor.

Validity check for a run: wheelbase OFF should show ~2H resuscitation events
(anchor + links wake cold), ON ~H (links pre-staged).
"""
from typing import Dict, List


def build_scaling_workload(
    total_blocks: int,
    num_hot: int = 16,
    num_steps: int = 128,
    prefetch_blocks: int = 2,
    use_skid_buffer: bool = True,
    hops_per_1k_tokens: float = 0.5,
    block_size: int = 16,
    warmup_steps: int = 20,
):
    hot_ids = list(range(total_blocks - num_hot, total_blocks))
    archived = total_blocks - num_hot           # blocks [0, archived) start COLD
    ctx_tokens = total_blocks * block_size

    want = max(1, round(hops_per_1k_tokens * ctx_tokens / 1024))
    avail = num_steps - warmup_steps
    max_hops = avail // 2                        # each hop needs an anchor step + a link step
    hops = min(want, max_hops)

    # distinct anchors spread over the archived range, leaving room for 2 link blocks
    stride = max(3, (archived - 3) // hops)
    anchors = [min(i * stride + stride // 2, archived - 3) for i in range(hops)]
    anchors = sorted(set(anchors))
    hops = len(anchors)

    adjacency: Dict[int, List[int]] = {
        a: [a + 1, a + 2][:prefetch_blocks] for a in anchors
    }
    links = sorted({b for a in anchors for b in adjacency[a]})
    warm_ids = links if use_skid_buffer else []

    gap = avail // hops
    hop_steps = {warmup_steps + i * gap: a for i, a in enumerate(anchors)}

    step_schedule: List[List[int]] = []
    anchor_schedule: Dict[int, List[int]] = {}
    for step in range(num_steps):
        if step in hop_steps:
            a = hop_steps[step]
            step_schedule.append(hot_ids + [a])
            anchor_schedule[step] = [a]
        elif step - 1 in hop_steps:
            a = hop_steps[step - 1]
            step_schedule.append(hot_ids + [a] + adjacency[a])
        else:
            step_schedule.append(hot_ids)

    meta = {"hops_wanted": want, "hops": hops, "capped": hops < want, "gap_steps": gap}
    return hot_ids, warm_ids, adjacency, step_schedule, anchor_schedule, anchors, meta


def _self_check():
    for ctx, expect in ((8192, 4), (16384, 8), (32768, 16)):
        tb = ctx // 16
        hot, warm, adj, sched, anch, anchors, meta = build_scaling_workload(
            total_blocks=tb, num_steps=128, hops_per_1k_tokens=0.5)
        assert meta["hops"] == expect, (ctx, meta)
        assert len(sched) == 128
        assert len(set(anchors)) == len(anchors)                  # distinct targets
        assert all(b < tb - 16 for a in anchors for b in adj[a])  # links stay archived
        assert len(anch) == expect
        print(f"ctx={ctx}: hops={meta['hops']} gap={meta['gap_steps']} anchors={anchors[:3]}...")
    # density cap: too many hops for the step budget gets capped, not overflowed
    *_, meta = build_scaling_workload(total_blocks=2048, num_steps=64, hops_per_1k_tokens=8)
    assert meta["capped"] and meta["hops"] <= (64 - 20) // 2, meta
    print("self-check ok")


if __name__ == "__main__":
    _self_check()
