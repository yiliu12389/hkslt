from __future__ import annotations

import random
import math
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Sampler

from label_norm import normalize_gloss_label
from label_norm import row_text

SELECTED_HARD_TOKENS = (
    "香港", "▁我們", "政府", "港", "可以", "發展", "他們",
    "國家", "▁香港", "一個", "▁因為", "包括", "工作", "沒有",
    "▁所以", "希望", "市民", "星期", "經濟", "中國",
)


def load_hard_neighbor_cache(path, rows, allowed_indices):
    """Load cached video-retrieval neighbors and map filenames to row indices."""
    cache_path = Path(path)
    if cache_path.suffix == ".jsonl":
        by_file = {}
        with cache_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    item = json.loads(line)
                    if item.get("video_filename") and item.get("hard_neighbor_video_filenames"):
                        by_file[item["video_filename"]] = item["hard_neighbor_video_filenames"]
        info = {"format": "video_retrieval_hard_detection_jsonl", "cached": len(by_file)}
    else:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        by_file = payload["neighbors_by_video_filename"]
        info = payload
    index_by_file = {row["video_filename"]: i for i, row in enumerate(rows)}
    allowed = set(allowed_indices)
    neighbors = {}
    for index in allowed_indices:
        values = [index_by_file[name] for name in by_file.get(rows[index]["video_filename"], ())
                  if name in index_by_file and index_by_file[name] in allowed
                  and index_by_file[name] != index]
        if values:
            neighbors[index] = values
    return neighbors, info


class HardNegativeBatchSampler(Sampler):
    """Build global batches containing different-label hard negatives."""

    def __init__(self, rows, per_rank_batch,
                 world_size=1, rank=0, seed=42):
        self.per_rank_batch = int(per_rank_batch)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.global_batch = self.per_rank_batch * self.world_size
        self.seed = int(seed)
        self.epoch = 0
        if self.global_batch < 2:
            raise ValueError("hard-negative training needs a global batch size of at least 2")
        self.labels = []
        self.sources = []
        for index, row in enumerate(rows):
            label = normalize_gloss_label(str(row.get("gloss") or row.get("text") or ""))
            self.labels.append(label)
            self.sources.append(self._row_source(row))
        self.neighbors = {}
        by_source_label = {}
        for index, (source, label) in enumerate(zip(self.sources, self.labels)):
            by_source_label.setdefault(source, {}).setdefault(label, []).append(index)
        rng = random.Random(self.seed)
        for index, (source, label) in enumerate(zip(self.sources, self.labels)):
            if self.neighbors.get(index):
                continue
            other_labels = [candidate_label for candidate_label in by_source_label[source]
                            if candidate_label != label]
            sampled_labels = rng.sample(other_labels, min(32, len(other_labels)))
            self.neighbors[index] = [
                rng.choice(by_source_label[source][candidate_label])
                for candidate_label in sampled_labels
            ]

    @staticmethod
    def _row_source(row):
        explicit = row.get("source") or row.get("dataset")
        if explicit:
            return str(explicit)
        path = str(row.get("video_filename", "")).replace("\\", "/")
        parts = [part for part in path.split("/") if part]
        known = ("qilong", "HKSD", "hksl_browser_videos")
        for name in known:
            if name.casefold() in {part.casefold() for part in parts}:
                return name
        return parts[-2] if len(parts) > 1 else "unknown"

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    @torch.no_grad()
    def refresh_neighbors(self, video_features, text_features, feature_valid,
                           top_k=32, block_size=256):
        video_features = F.normalize(video_features.float(), dim=-1)
        text_features = F.normalize(text_features.float(), dim=-1)
        feature_valid = feature_valid.bool()
        labels = np.asarray(self.labels, dtype=object)
        sources = np.asarray(self.sources, dtype=object)
        refreshed = 0
        n = len(self.labels)
        for begin in range(0, n, block_size):
            end = min(begin + block_size, n)
            row_valid = feature_valid[begin:end]
            if not row_valid.any():
                continue
            scores = 0.5 * (
                video_features[begin:end] @ text_features.T
                + text_features[begin:end] @ video_features.T
            )
            excluded = ((labels[begin:end, None] == labels[None, :])
                        | (sources[begin:end, None] != sources[None, :]))
            scores.masked_fill_(torch.as_tensor(excluded, device=scores.device), -float("inf"))
            scores.masked_fill_(~feature_valid[None, :], -float("inf"))
            for local_pos in range(end - begin):
                if not row_valid[local_pos]:
                    continue
                index = begin + local_pos
                scores[local_pos, index] = -float("inf")
                values, indices = torch.topk(scores[local_pos], k=min(top_k, n))
                self.neighbors[index] = indices[torch.isfinite(values)].cpu().tolist()
                refreshed += 1
        return refreshed, int(feature_valid.sum().item())

    def _global_batches(self):
        rng = random.Random(self.seed + self.epoch)
        batches = []
        remaining = set(range(len(self.labels)))
        while len(remaining) >= self.global_batch:
            anchor = rng.choice(tuple(remaining))
            remaining.remove(anchor)
            batch = [anchor]
            batch_labels = {self.labels[anchor]}
            for candidate in self.neighbors[anchor]:
                candidate_label = self.labels[candidate]
                if candidate in remaining and candidate_label not in batch_labels:
                    batch.append(candidate)
                    remaining.remove(candidate)
                    batch_labels.add(candidate_label)
                    if len(batch) == self.global_batch:
                        break
            if len(batch) < self.global_batch:
                fallback_by_label = {}
                for index in remaining:
                    label = self.labels[index]
                    if label not in batch_labels:
                        fallback_by_label.setdefault(label, index)
                fallback = list(fallback_by_label.values())
                rng.shuffle(fallback)
                added = fallback[: self.global_batch - len(batch)]
                batch.extend(added)
                remaining.difference_update(added)
            if len(batch) == self.global_batch:
                batches.append(batch)
        return batches

    def __len__(self):
        return len(self._global_batches())

    def __iter__(self):
        begin = self.rank * self.per_rank_batch
        end = begin + self.per_rank_batch
        for batch in self._global_batches():
            yield batch[begin:end]


class SimilarSentenceBatchSampler(Sampler):
    """Mix ordinary batches with length-matched, retrieved sentence batches."""

    def __init__(self, rows, lengths, selected_indices, per_rank_batch,
                 world_size=1, rank=0, seed=42, length_ratio=0.2):
        self.rows = rows
        self.lengths = list(lengths)
        self.selected_indices = list(selected_indices)
        self.selected_set = set(self.selected_indices)
        self.normal_indices = [i for i in range(len(rows)) if i not in self.selected_set]
        self.per_rank_batch = int(per_rank_batch)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.global_batch = self.per_rank_batch * self.world_size
        self.seed = int(seed)
        self.epoch = 0
        self.length_ratio = float(length_ratio)
        self.labels = [row_text(row) for row in rows]
        label_ids = {label: i for i, label in enumerate(dict.fromkeys(self.labels))}
        self.label_ids = [label_ids[label] for label in self.labels]
        self.neighbors = {}
        self._batches = None
        if self.global_batch < 2:
            raise ValueError("similar-sentence batches need at least two global samples")
        if len(self.lengths) != len(rows):
            raise ValueError("sentence lengths must match rows")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self._batches = None

    def _within_length(self, anchor, candidate):
        length = self.lengths[anchor]
        tolerance = max(4, math.ceil(self.length_ratio * length))
        return abs(self.lengths[candidate] - length) <= tolerance

    def _global_batches(self):
        if self._batches is not None:
            return self._batches
        rng = random.Random(self.seed + self.epoch)
        selected_order = self.selected_indices.copy()
        rng.shuffle(selected_order)
        available = set(self.selected_indices)
        by_length = defaultdict(dict)
        for index in selected_order:
            by_length[self.lengths[index]][index] = None
        hard_batches = []
        for anchor in selected_order:
            if anchor not in available:
                continue
            batch = [anchor]
            used_labels = {self.label_ids[anchor]}
            available.remove(anchor)
            by_length[self.lengths[anchor]].pop(anchor)
            for candidate in self.neighbors.get(anchor, ()):
                if (candidate in available and self._within_length(anchor, candidate)
                        and self.label_ids[candidate] not in used_labels):
                    batch.append(candidate)
                    used_labels.add(self.label_ids[candidate])
                    available.remove(candidate)
                    by_length[self.lengths[candidate]].pop(candidate)
                    if len(batch) == self.global_batch:
                        break
            if len(batch) < self.global_batch:
                tolerance = max(4, math.ceil(self.length_ratio * self.lengths[anchor]))
                options = range(max(1, self.lengths[anchor] - tolerance),
                                self.lengths[anchor] + tolerance + 1)
                for length in sorted(options, key=lambda value: abs(value - self.lengths[anchor])):
                    for candidate in list(by_length.get(length, ())):
                        if self.label_ids[candidate] in used_labels:
                            continue
                        batch.append(candidate)
                        used_labels.add(self.label_ids[candidate])
                        available.remove(candidate)
                        by_length[length].pop(candidate)
                        if len(batch) == self.global_batch:
                            break
                    if len(batch) == self.global_batch:
                        break
            if len(batch) == self.global_batch:
                hard_batches.append(batch)
            elif batch:
                # Do not discard anchors that cannot form a full hard batch.
                hard_batches.append(batch)
        normal_order = self.normal_indices.copy()
        rng.shuffle(normal_order)
        # Shuffle windows each epoch, then locally sort by text length so
        # ordinary batches also contain similarly sized subtitles.
        window = max(self.global_batch, self.global_batch * 32)
        length_order = []
        for start in range(0, len(normal_order), window):
            chunk = normal_order[start:start + window]
            chunk.sort(key=lambda index: (self.lengths[index], index))
            length_order.extend(chunk)
        batches = []
        for start in range(0, len(length_order) - self.global_batch + 1,
                           self.global_batch):
            batches.append(length_order[start:start + self.global_batch])
        # Keep a final partial batch so every valid row is seen once per
        # epoch; this is especially important for the unified hard sampler.
        remainder = length_order[len(batches) * self.global_batch:]
        if remainder:
            batches.append(remainder)
        batches.extend(hard_batches)
        self._batches = batches
        return batches

    def __len__(self):
        return len(self._global_batches())

    def __iter__(self):
        begin = self.rank * self.per_rank_batch
        end = begin + self.per_rank_batch
        for batch in self._global_batches():
            yield batch[begin:end]

    @torch.no_grad()
    def refresh_neighbors(self, text_features, feature_valid, top_k=32,
                          block_size=256):
        """Retrieve neighbors from features ordered like ``selected_indices``."""
        device = text_features.device
        if len(text_features) != len(self.selected_indices):
            raise ValueError("text features must match selected sentence count")
        features = F.normalize(text_features.float(), dim=-1)
        valid = feature_valid.bool()
        order = sorted(range(len(self.selected_indices)),
                       key=lambda i: self.lengths[self.selected_indices[i]])
        length_all = torch.tensor([self.lengths[i] for i in self.selected_indices], device=device)
        label_all = torch.tensor([self.label_ids[i] for i in self.selected_indices], device=device)
        index_all = torch.tensor(order, device=device)
        ordered_lengths = length_all[index_all]
        neighbors = {}
        for start in range(0, len(order), block_size):
            query_ids = index_all[start:start + block_size]
            query_lengths = length_all[query_ids]
            tolerance = torch.maximum(torch.full_like(query_lengths, 4),
                                      torch.ceil(query_lengths * self.length_ratio).long())
            lower = int(torch.searchsorted(ordered_lengths,
                                          (query_lengths - tolerance).min()).item())
            upper = int(torch.searchsorted(ordered_lengths,
                                          (query_lengths + tolerance).max(), right=True).item())
            candidate_ids = index_all[lower:upper]
            if len(candidate_ids) == 0:
                continue
            scores = features[query_ids] @ features[candidate_ids].T
            allowed = (torch.abs(query_lengths[:, None] - length_all[candidate_ids][None, :])
                       <= tolerance[:, None])
            allowed &= label_all[query_ids][:, None] != label_all[candidate_ids][None, :]
            allowed &= valid[query_ids][:, None] & valid[candidate_ids][None, :]
            scores.masked_fill_(~allowed, -float("inf"))
            values, positions = torch.topk(scores, k=min(top_k, scores.shape[1]), dim=1)
            for row, query_index in enumerate(query_ids.tolist()):
                neighbors[self.selected_indices[query_index]] = [
                    self.selected_indices[i]
                    for i in candidate_ids[positions[row][torch.isfinite(values[row])]].tolist()
                ]
        self.neighbors = neighbors
        self._batches = None
        return len(neighbors), int(valid[index_all].sum().item())


class HardNeighborBatchSampler(SimilarSentenceBatchSampler):
    """One-pool sampler: every row is an anchor or an unused hard neighbor.

    There is no ordinary/high-frequency split.  Cached video-retrieval
    neighbors are consumed by the inherited batch builder, which removes every
    chosen row from ``available`` before selecting the next anchor.
    """

    def __init__(self, rows, lengths, per_rank_batch, world_size=1, rank=0,
                 seed=42, length_ratio=0.2):
        super().__init__(rows, lengths, list(range(len(rows))), per_rank_batch,
                         world_size=world_size, rank=rank, seed=seed,
                         length_ratio=length_ratio)


class LengthBatchSampler(Sampler):
    """Single-pool sampler with shuffled, mBART-length-bucketed batches."""
    def __init__(self, lengths, per_rank_batch, world_size=1,
                 rank=0, seed=42, window=2048):
        self.lengths = list(lengths)
        self.per_rank_batch = int(per_rank_batch); self.world_size = int(world_size)
        self.global_batch = self.per_rank_batch * self.world_size
        self.rank = int(rank); self.seed = int(seed); self.epoch = 0; self.window = int(window)
    def set_epoch(self, epoch): self.epoch = int(epoch)
    def _global_batches(self):
        indices = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch); rng.shuffle(indices); out=[]
        for start in range(0, len(indices), self.window):
            chunk = indices[start:start + self.window]
            chunk.sort(key=lambda i: (self.lengths[i], i)); out.extend(chunk)
        end = len(out) if self.world_size == 1 else len(out) - len(out) % self.global_batch
        return [out[i:i+self.global_batch] for i in range(0, end, self.global_batch)]
    def __len__(self): return len(self._global_batches())
    def __iter__(self):
        a=self.rank*self.per_rank_batch; b=a+self.per_rank_batch
        for batch in self._global_batches(): yield batch[a:b]


class SemanticLengthBatchSampler(LengthBatchSampler):
    """One-pass sampler: approximate semantic buckets, then nearby lengths.

    ``semantic_codes`` are compact LSH codes from subtitle embeddings.  A row
    occurs in exactly one semantic bucket; leftovers are length-bucketed
    together so every usable row is considered once before the distributed
    tail is removed.
    """
    def __init__(self, lengths, semantic_codes, per_rank_batch, world_size=1,
                 rank=0, seed=42, window=2048):
        super().__init__(lengths, per_rank_batch, world_size=world_size, rank=rank,
                         seed=seed, window=window)
        if len(semantic_codes) != len(self.lengths):
            raise ValueError("semantic_codes must match subtitle lengths")
        self.semantic_codes = list(semantic_codes)

    def _length_order(self, indices, rng):
        indices = list(indices); rng.shuffle(indices); ordered = []
        for start in range(0, len(indices), self.window):
            chunk = indices[start:start + self.window]
            chunk.sort(key=lambda i: (self.lengths[i], i)); ordered.extend(chunk)
        return ordered

    def _global_batches(self):
        rng = random.Random(self.seed + self.epoch)
        by_code = defaultdict(list)
        for index, code in enumerate(self.semantic_codes):
            by_code[code].append(index)
        codes = list(by_code); rng.shuffle(codes)
        batches, leftovers = [], []
        for code in codes:
            ordered = self._length_order(by_code[code], rng)
            full = len(ordered) - len(ordered) % self.global_batch
            batches.extend(ordered[start:start + self.global_batch]
                           for start in range(0, full, self.global_batch))
            leftovers.extend(ordered[full:])
        fallback = self._length_order(leftovers, rng)
        full = len(fallback) - len(fallback) % self.global_batch
        batches.extend(fallback[start:start + self.global_batch]
                       for start in range(0, full, self.global_batch))
        if self.world_size == 1 and full < len(fallback):
            batches.append(fallback[full:])
        return batches
