"""Noise functions for denoising action-ID pretraining."""

import random

import torch


MASK_ID = 256


def span_mask_triplets(records, mask_ratio=0.35, span_mean=8.0, rng=None,
                       part_probability=0.5):
    """Pad records and mask a continuous span independently per part.

    A span is sampled on the time axis first. Within that same interval,
    left hand, right hand, and body are independently selected with
    ``part_probability`` and then masked for the whole interval.

    Args:
        records: list of integer tensors shaped ``[T, 3]``.
        mask_ratio: fraction of valid time steps to mask.
        span_mean: mean length of the geometric span-length distribution.
        rng: optional ``random.Random`` instance.
        part_probability: probability of masking each part in the span.

    Returns:
        ``input_ids, targets, valid, masked``. ``masked`` is shaped ``[B,T,3]``.
    """
    if not records:
        raise ValueError("records must not be empty")
    if not 0 < mask_ratio < 1:
        raise ValueError("mask_ratio must be in (0,1)")
    if span_mean < 1:
        raise ValueError("span_mean must be at least 1")
    if not 0 < part_probability <= 1:
        raise ValueError("part_probability must be in (0,1]")
    rng = rng or random.Random()
    batch = len(records)
    steps = max(len(ids) for ids in records)
    targets = torch.zeros(batch, steps, 3, dtype=torch.long)
    valid = torch.zeros(batch, steps, dtype=torch.bool)
    masked = torch.zeros(batch, steps, 3, dtype=torch.bool)
    for b, ids in enumerate(records):
        if ids.ndim != 2 or ids.shape[1] != 3:
            raise ValueError("each record must have shape [T,3]")
        n = len(ids)
        targets[b, :n] = ids
        valid[b, :n] = True
        target_count = max(1, round(n * mask_ratio))
        time_mask = torch.zeros(n, dtype=torch.bool)
        while int(time_mask.sum()) < target_count:
            start = rng.randrange(n)
            # SpanBERT-style geometric lengths, with mean span_mean.
            probability = 1.0 / span_mean
            length = 1
            while rng.random() >= probability:
                length += 1
            time_mask[start:min(n, start + length)] = True
        for part in range(3):
            if rng.random() < part_probability:
                masked[b, :n, part] = time_mask
        # Keep every selected span useful even if all three Bernoulli draws
        # miss; choose one part for that span in that rare case.
        if not masked[b, :n].any():
            part = rng.randrange(3)
            masked[b, :n, part] = time_mask
    input_ids = targets.clone()
    input_ids[masked] = MASK_ID
    return input_ids, targets, valid, masked

