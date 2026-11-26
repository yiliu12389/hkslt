"""Masked modeling of left-hand, right-hand, body KMeans-ID triplets.

Each frame has three graph nodes. All three parts connect within a frame;
the same part connects across adjacent frames. Three graph layers feed a
three-layer mBART encoder and a three-layer mBART decoder.
"""

import argparse
import csv
from functools import partial
import json
import math
import multiprocessing as mp
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import MBartConfig
from transformers.models.mbart.modeling_mbart import MBartEncoder, MBartDecoder
from mask_noise import span_mask_triplets


PARTS = ("left_id", "right_id", "body_id")
VOCAB_SIZE = 256
MASK_ID = VOCAB_SIZE
PROJECT_ROOT = Path(__file__).resolve().parents[1]

_TOKEN_WORKER = {}


def read_record(ids_path, frame_stride):
    with ids_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty ID file: {ids_path}")
    frames = [int(row["frame"]) for row in rows]
    if frames[0] != 0 or any(b - a != frame_stride
                             for a, b in zip(frames, frames[1:])):
        raise ValueError(f"Expected frames 0,{frame_stride},... in {ids_path}")
    ids = torch.tensor([[int(row[key]) for key in PARTS] for row in rows],
                       dtype=torch.long)
    if ((ids < 0) | (ids >= VOCAB_SIZE)).any():
        raise ValueError(f"IDs must be in [0,255]: {ids_path}")
    return ids


def _init_token_worker(skeleton_dir, frame_stride, max_steps,
                       hand_codebook, body_codebook):
    global _TOKEN_WORKER
    from fit_hand32 import build_hand_geometry32
    from fit_body_k256 import body_features
    with Path(hand_codebook).open("rb") as handle:
        hand_pack = pickle.load(handle)
    with Path(body_codebook).open("rb") as handle:
        body_pack = pickle.load(handle)
    _TOKEN_WORKER = {
        "skeleton_dir": Path(skeleton_dir), "frame_stride": frame_stride,
        "max_steps": max_steps, "hand_pack": hand_pack,
        "body_pack": body_pack,
        "hand_features": partial(build_hand_geometry32,
                                 palm_start=hand_pack.get("palm_start", 2)),
        "body_features": body_features,
    }


def _tokenize_skeleton(name):
    """Quantize one normal-skeleton sequence into [T, left, right, body] IDs."""
    cfg = _TOKEN_WORKER
    try:
        path = cfg["skeleton_dir"] / Path(name).name
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.ndim != 4 or array.shape[1:] != (1, 128, 2):
            return None
        xy = np.asarray(array[::cfg["frame_stride"], 0], dtype=np.float32)
        if not len(xy) or not np.isfinite(xy).all():
            return None
        xy = xy[:cfg["max_steps"]]
        hand_pack, body_pack = cfg["hand_pack"], cfg["body_pack"]
        hand_ids, accepted = [], np.ones(len(xy), dtype=bool)
        for side, part in enumerate((slice(86, 107), slice(107, 128))):
            features = cfg["hand_features"](xy[:, part])
            z = (features - hand_pack["mean"][side]) / hand_pack["std"][side]
            model = hand_pack["models"][side]
            labels = model.predict(z)
            distances = np.linalg.norm(z - model.cluster_centers_[labels], axis=1)
            accepted &= distances <= hand_pack["distance_thresholds"][side]
            hand_ids.append(labels)
        shoulder = np.linalg.norm(xy[:, 2] - xy[:, 5], axis=-1)
        accepted &= shoulder > 0.05
        body_values = cfg["body_features"](xy)
        body_z = (body_values - body_pack["mean"]) / body_pack["std"]
        body_ids = body_pack["model"].predict(body_z)
        triplets = np.stack((hand_ids[0], hand_ids[1], body_ids), axis=1)
        triplets = triplets[accepted]
        return np.ascontiguousarray(triplets, dtype=np.uint8) if len(triplets) else None
    except Exception:
        return None


def prepare_all_skeleton_cache(normal_skeleton, skeleton_dir, hand_codebook,
                               body_codebook, cache_prefix, frame_stride,
                               max_steps, workers, rebuild=False):
    """Build a packed, memory-mappable cache for every valid skeleton file."""
    cache_prefix = Path(cache_prefix)
    if not cache_prefix.is_absolute():
        cache_prefix = PROJECT_ROOT / cache_prefix
    binary_path = cache_prefix.with_suffix(".tokens.bin")
    metadata_path = cache_prefix.with_suffix(".meta.npz")
    if binary_path.exists() and metadata_path.exists() and not rebuild:
        print(f"token_cache_exists={binary_path}", flush=True)
        return binary_path, metadata_path
    with Path(normal_skeleton).open(encoding="utf-8") as handle:
        names = json.load(handle)["normal_files"]
    binary_path.parent.mkdir(parents=True, exist_ok=True)
    binary_tmp = binary_path.with_name(binary_path.name + f".tmp.{os.getpid()}")
    metadata_tmp = metadata_path.with_name(metadata_path.name + f".tmp.{os.getpid()}")
    offsets = [0]
    kept = 0
    initargs = (str(skeleton_dir), frame_stride, max_steps,
                str(hand_codebook), str(body_codebook))
    with mp.Pool(max(1, workers), initializer=_init_token_worker,
                 initargs=initargs) as pool, binary_tmp.open("wb") as output:
        for index, tokens in enumerate(pool.imap_unordered(
                _tokenize_skeleton, names, chunksize=8), 1):
            if tokens is not None:
                output.write(tokens.tobytes())
                offsets.append(offsets[-1] + len(tokens))
                kept += 1
            else:
                offsets.append(offsets[-1])
            if index % 1000 == 0 or index == len(names):
                print(f"tokenize={index}/{len(names)} kept={kept}", flush=True)
    with metadata_tmp.open("wb") as handle:
        np.savez(handle, offsets=np.asarray(offsets, dtype=np.uint64),
                 source_count=np.asarray([len(names)], dtype=np.int64),
                 frame_stride=np.asarray([frame_stride], dtype=np.int64),
                 max_steps=np.asarray([max_steps], dtype=np.int64))
    os.replace(binary_tmp, binary_path)
    os.replace(metadata_tmp, metadata_path)
    print(f"token_cache_saved={binary_path} sequences={kept}/{len(names)} "
          f"tokens={offsets[-1]}", flush=True)
    return binary_path, metadata_path


def load_token_cache(cache_prefix):
    cache_prefix = Path(cache_prefix)
    if not cache_prefix.is_absolute():
        cache_prefix = PROJECT_ROOT / cache_prefix
    binary_path = cache_prefix.with_suffix(".tokens.bin")
    metadata_path = cache_prefix.with_suffix(".meta.npz")
    with np.load(metadata_path) as metadata:
        offsets = metadata["offsets"]
    lengths = np.diff(offsets).astype(np.int32)
    valid_indices = np.flatnonzero(lengths > 0)
    tokens = np.memmap(binary_path, mode="r", dtype=np.uint8,
                       shape=(int(offsets[-1]), 3))
    return tokens, offsets, lengths, valid_indices


@torch.no_grad()
def evaluate_subset(model, get_sequence, sample_pool, args, device, rank, world):
    """Evaluate a fixed, reproducible subset; report token-weighted losses."""
    count = min(args.eval_samples, len(sample_pool))
    # Generate the same subset independently on every rank. Broadcasting a
    # Python object here can desynchronize NCCL collectives (the eval all_reduce
    # on rank 0 then mismatches the still-running object broadcast elsewhere).
    eval_indices = random.Random(args.eval_seed).sample(sample_pool, count)
    local_indices = eval_indices[rank::world]
    module = model.module if world > 1 else model
    module.eval()
    # CE sums/counts, masked top-1/top-5 hits, then per-part top-1 hits/counts.
    totals = torch.zeros(12, dtype=torch.float64, device=device)
    eval_rng = random.Random(args.eval_seed + rank * 1000003)
    for start in range(0, len(local_indices), args.batch_size):
        chosen = [get_sequence(index)
                  for index in local_indices[start:start + args.batch_size]]
        input_ids, targets, valid, masked = make_batch(
            chosen, args.mask_ratio, args.span_mean, eval_rng)
        input_ids, targets = input_ids.to(device), targets.to(device)
        valid, masked = valid.to(device), masked.to(device)
        logits = module(input_ids, valid, targets)
        full = valid[:, :, None].expand_as(masked)
        totals[0] += F.cross_entropy(
            logits[full].reshape(-1, VOCAB_SIZE),
            targets[full].reshape(-1), reduction="sum")
        totals[1] += full.sum()
        totals[2] += F.cross_entropy(
            logits[masked].reshape(-1, VOCAB_SIZE),
            targets[masked].reshape(-1), reduction="sum")
        totals[3] += masked.sum()
        top5 = logits.topk(5, dim=-1).indices
        correct = top5.eq(targets.unsqueeze(-1))
        totals[4] += (correct[..., 0] & masked).sum()
        totals[5] += (correct.any(dim=-1) & masked).sum()
        for part in range(3):
            totals[6 + part] += (correct[:, :, part, 0] & masked[:, :, part]).sum()
            totals[9 + part] += masked[:, :, part].sum()
    if world > 1:
        dist.all_reduce(totals)
    module.train()
    return {
        "eval_samples": count,
        "eval_generation_loss": (totals[0] / totals[1].clamp_min(1)).item(),
        "eval_masked_loss": (totals[2] / totals[3].clamp_min(1)).item(),
        "eval_masked_top1": (totals[4] / totals[3].clamp_min(1)).item(),
        "eval_masked_top5": (totals[5] / totals[3].clamp_min(1)).item(),
        "eval_masked_top1_parts": [
            (totals[6 + part] / totals[9 + part].clamp_min(1)).item()
            for part in range(3)
        ],
    }


def make_batch(records, mask_ratio, span_mean, rng):
    return span_mask_triplets(records, mask_ratio, span_mean, rng)


class SpatialTemporalGraphLayer(nn.Module):
    """Separate maps for self, spatial, past, and future messages."""

    def __init__(self, dim):
        super().__init__()
        adjacency = torch.tensor([[0, 0.5, 0.5],
                                  [0.5, 0, 0.5],
                                  [0.5, 0.5, 0]],
                                 dtype=torch.float32)
        self.register_buffer("adjacency", adjacency)
        self.self_map = nn.Linear(dim, dim)
        self.spatial_map = nn.Linear(dim, dim)
        self.past_map = nn.Linear(dim, dim, bias=False)
        self.future_map = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, valid):
        spatial = torch.einsum("ij,btjd->btid", self.adjacency, x)
        past = torch.zeros_like(x)
        future = torch.zeros_like(x)
        past[:, 1:] = x[:, :-1]
        future[:, :-1] = x[:, 1:]
        update = (self.self_map(x) + self.spatial_map(spatial)
                  + self.past_map(past) + self.future_map(future))
        output = self.norm(x + F.gelu(update))
        return output * valid[:, :, None, None]


class MaskedGraphModel(nn.Module):
    def __init__(self, dim=1024, heads=8, graph_layers=3,
                 encoder_layers=3, decoder_layers=3, max_steps=512):
        super().__init__()
        self.max_steps = max_steps
        self.part_inputs = nn.ModuleList(
            [nn.Embedding(VOCAB_SIZE + 1, dim) for _ in PARTS])
        self.graph = nn.ModuleList(
            [SpatialTemporalGraphLayer(dim) for _ in range(graph_layers)])
        self.part_position = nn.Embedding(3, dim)
        config = MBartConfig(
            vocab_size=VOCAB_SIZE + 1, d_model=dim,
            encoder_layers=encoder_layers, decoder_layers=decoder_layers,
            encoder_attention_heads=heads, decoder_attention_heads=heads,
            encoder_ffn_dim=dim * 4, decoder_ffn_dim=dim * 4,
            max_position_embeddings=max_steps * 3,
            activation_function="gelu", dropout=0.1,
            attention_dropout=0.0, activation_dropout=0.0,
            use_cache=False,
        )
        self.encoder = MBartEncoder(config)
        self.decoder = MBartDecoder(config)
        self.decoder_bos = nn.Parameter(torch.zeros(1, 1, dim))
        self.output_norm = nn.LayerNorm(dim)
        self.heads = nn.ModuleList(
            [nn.Linear(dim, VOCAB_SIZE) for _ in PARTS])

    def forward(self, input_ids, valid, decoder_targets=None):
        batch, steps = valid.shape
        if steps > self.max_steps:
            raise ValueError(f"{steps} steps exceeds max_steps={self.max_steps}")
        input_nodes = torch.stack(
            [encoder(input_ids[:, :, i])
             for i, encoder in enumerate(self.part_inputs)], dim=2)
        input_nodes = input_nodes * valid[:, :, None, None]
        nodes = input_nodes
        for layer in self.graph:
            nodes = layer(nodes, valid)
        part_positions = self.part_position(
            torch.arange(3, device=valid.device))[None, None, :, :]
        encoder_inputs = (nodes + part_positions).reshape(batch, steps * 3, -1)
        if decoder_targets is None:
            # Inference fallback: use corrupted inputs as the initial prefix.
            decoder_inputs = input_nodes.clone()
        else:
            # Teacher forcing: position (t, part) receives the previous
            # flattened target token. Position zero receives a learned BOS.
            decoder_inputs = torch.zeros_like(input_nodes)
            decoder_inputs[:, 0, 0] = self.decoder_bos[0, 0]
            for t in range(steps):
                for part in range(3):
                    if t == 0 and part == 0:
                        continue
                    previous_part = (part - 1) % 3
                    previous_time = t if part > 0 else t - 1
                    decoder_inputs[:, t, part] = self.part_inputs[previous_part](
                        decoder_targets[:, previous_time, previous_part])
        decoder_inputs = (decoder_inputs + part_positions).reshape(batch, steps * 3, -1)
        attention_mask = valid.repeat_interleave(3, dim=1).long()
        memory = self.encoder(inputs_embeds=encoder_inputs,
                              attention_mask=attention_mask).last_hidden_state
        decoded = self.decoder(
            inputs_embeds=decoder_inputs, attention_mask=attention_mask,
            encoder_hidden_states=memory,
            encoder_attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state
        nodes = self.output_norm(decoded.reshape(batch, steps, 3, -1))
        return torch.stack(
            [head(nodes[:, :, i]) for i, head in enumerate(self.heads)], dim=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", type=Path,
                        help="CSV triplet-ID sequences for a small run")
    parser.add_argument("--token-cache-prefix", type=Path,
                        help="prefix of a packed cache created by --prepare-all-skeletons")
    parser.add_argument("--prepare-all-skeletons", action="store_true",
                        help="quantize every normal_skeleton entry and write a packed cache")
    parser.add_argument("--normal-skeleton", type=Path,
                        default=PROJECT_ROOT / "normal_skeleton.json")
    parser.add_argument("--skeleton-dir", type=Path,
                        default=PROJECT_ROOT.parent / "preprocessed_bc" / "sign_skeleton")
    parser.add_argument("--hand-codebook", type=Path,
                        default=PROJECT_ROOT / "checkpoints" / "hand_lr32_k256.pkl")
    parser.add_argument("--body-codebook", type=Path,
                        default=PROJECT_ROOT / "checkpoints" / "body_turn_sincos_length12_k256_s3.pkl")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--frame-stride", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=0,
                        help="full shuffled passes over every valid sequence; overrides --steps")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--span-mean", type=float, default=8.0,
                        help="mean geometric span length (SpanBERT-style)")
    parser.add_argument("--mask-ratio", type=float, default=0.35)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--graph-layers", type=int, default=3)
    parser.add_argument("--encoder-layers", type=int, default=3)
    parser.add_argument("--decoder-layers", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=2048,
                        help="maximum sampled frames per video; longer sequences are truncated")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--cosine-start-step", type=int, default=0,
                        help="global step at which cosine decay starts")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--unmasked-loss-weight", type=float, default=0.1,
                        help="weight on visible-token CE; masked-token CE has weight 1")
    parser.add_argument("--reset-optimizer", action="store_true",
                        help="load model weights and step from --resume, but start a fresh optimizer")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=0,
                        help="save last checkpoint every N optimizer steps; 0 saves only at end")
    parser.add_argument("--eval-samples", type=int, default=1000,
                        help="fixed subset size evaluated before each periodic save")
    parser.add_argument("--eval-seed", type=int, default=20261120)
    parser.add_argument("--val-ratio", type=float, default=0.05,
                        help="fraction of sequences held out from training for evaluation")
    parser.add_argument("--resume", type=Path,
                        help="resume model and optimizer from a graph checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save", type=Path,
                        default=Path("sign_align/checkpoints/masked_graph_demo/last.pt"))
    args = parser.parse_args()
    if args.prepare_all_skeletons:
        prepare_all_skeleton_cache(
            args.normal_skeleton, args.skeleton_dir, args.hand_codebook,
            args.body_codebook, args.token_cache_prefix or Path("checkpoints/masked_graph_all_2048/token_ids"),
            args.frame_stride, args.max_steps, args.workers, args.rebuild_cache,
        )
        return
    if bool(args.ids) == bool(args.token_cache_prefix):
        parser.error("provide exactly one of --ids or --token-cache-prefix")
    if min(args.steps, args.batch_size, args.frame_stride,
           args.graph_layers, args.encoder_layers, args.decoder_layers) < 1:
        parser.error("steps, batch-size, frame-stride, and layer counts must be positive")
    if (args.epochs < 0 or args.workers < 1 or args.log_every < 1
            or args.save_every < 0 or args.eval_samples < 1):
        parser.error("epochs/workers/save-every must be nonnegative; log/eval sizes positive")
    if not 0 < args.val_ratio < 1:
        parser.error("val-ratio must be in (0,1)")
    if args.unmasked_loss_weight < 0:
        parser.error("unmasked-loss-weight must be nonnegative")
    if args.cosine_start_step < 0 or not 0 <= args.min_lr <= args.lr:
        parser.error("cosine-start-step/min-lr is outside the valid range")
    if args.span_mean < 1:
        parser.error("span-mean must be at least 1")
    if not 0 < args.mask_ratio < 1 or args.dim % 4:
        parser.error("mask-ratio must be in (0,1) and dim must be divisible by 4")
    rank = int(os.environ.get("RANK", "0"))
    rng = random.Random(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if args.token_cache_prefix:
        token_map, offsets, lengths, sample_indices = load_token_cache(args.token_cache_prefix)
        records = None
        n_sequences = len(sample_indices)
        sample_lengths = lengths[sample_indices]
        if not n_sequences:
            parser.error("token cache contains no valid sequences")
    else:
        records = [read_record(ids_path, args.frame_stride) for ids_path in args.ids]
        if max(map(len, records)) > args.max_steps:
            parser.error("a sampled sequence exceeds --max-steps")
        token_map = offsets = lengths = None
        sample_indices = np.arange(len(records), dtype=np.int64)
        n_sequences = len(records)
        sample_lengths = np.asarray([len(record) for record in records])

    # Hold out a deterministic tail of the epoch-0 permutation. This preserves
    # the exact training order through step 5,000 for compatible checkpoints.
    split_order = sample_indices.tolist()
    random.Random(args.seed).shuffle(split_order)
    n_eval_sequences = max(1, round(n_sequences * args.val_ratio))
    if n_eval_sequences >= n_sequences:
        parser.error("validation split leaves no training sequences")
    eval_pool = split_order[-n_eval_sequences:]
    train_order_epoch0 = split_order[:-n_eval_sequences]
    train_pool = np.asarray(train_order_epoch0, dtype=np.int64)
    n_train_sequences = len(train_pool)

    def get_sequence(index):
        if records is not None:
            return records[int(index)]
        start, end = int(offsets[index]), int(offsets[index + 1])
        return torch.from_numpy(np.asarray(token_map[start:end], dtype=np.int64))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world > 1
    if distributed:
        dist.init_process_group("nccl")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device(args.device)
    model = MaskedGraphModel(dim=args.dim, graph_layers=args.graph_layers,
                             encoder_layers=args.encoder_layers,
                             decoder_layers=args.decoder_layers,
                             max_steps=args.max_steps).to(device)
    if distributed:
        # MBartEncoder/Decoder receive inputs_embeds, so their token embedding
        # tables are intentionally unused; tell DDP to account for them.
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    resume_step = resume_epoch = resume_step_in_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        module = model.module if distributed else model
        module.load_state_dict(checkpoint["model"])
        if not args.reset_optimizer:
            optimizer.load_state_dict(checkpoint["optimizer"])
        resume_step = int(checkpoint.get("step", 0))
        resume_epoch = int(checkpoint.get("epoch", 1)) - 1
        resume_step_in_epoch = int(checkpoint.get(
            "step_in_epoch", resume_step))
        if rank == 0:
            print(f"resumed={args.resume} epoch={resume_epoch + 1} "
                  f"step={resume_step} step_in_epoch={resume_step_in_epoch}", flush=True)
    if rank == 0:
        print(f"train_videos={n_train_sequences} eval_videos={n_eval_sequences} "
              f"sampled_steps_min={int(sample_lengths.min())} "
              f"sampled_steps_median={int(np.median(sample_lengths))} "
              f"sampled_steps_max={int(sample_lengths.max())} "
              f"world={world} graph_layers={args.graph_layers} "
              f"encoder_layers={args.encoder_layers} decoder_layers={args.decoder_layers} "
              f"parameters={sum(p.numel() for p in model.parameters())}", flush=True)
    model.train()
    steps_per_epoch = math.ceil(n_train_sequences / (args.batch_size * world))
    total_steps = steps_per_epoch * args.epochs if args.epochs else args.steps
    if args.lr_schedule == "cosine" and args.cosine_start_step >= total_steps:
        parser.error("cosine-start-step must be less than total training steps")
    global_step = resume_step
    epochs = args.epochs if args.epochs else 1
    sample_pool = train_pool.tolist()
    start_epoch = resume_epoch if args.resume else 0
    if args.resume and resume_step_in_epoch >= steps_per_epoch:
        start_epoch += 1
        resume_step_in_epoch = 0
    for epoch_index in range(start_epoch, epochs):
        if args.epochs:
            if epoch_index == 0:
                order = train_order_epoch0.copy()
            else:
                order = sample_pool.copy()
                random.Random(args.seed + epoch_index).shuffle(order)
            padded_count = steps_per_epoch * args.batch_size * world
            if len(order) < padded_count:
                order.extend(order[:padded_count - len(order)])
            local_order = order[rank:padded_count:world]
        first_step = resume_step_in_epoch if epoch_index == start_epoch else 0
        epoch_steps = steps_per_epoch if args.epochs else args.steps
        for step_in_epoch in range(first_step, epoch_steps):
            if args.lr_schedule == "cosine":
                progress = max(0.0, min(1.0, (global_step - args.cosine_start_step)
                                       / (total_steps - args.cosine_start_step)))
                current_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
            if args.epochs:
                start = step_in_epoch * args.batch_size
                chosen_indices = local_order[start:start + args.batch_size]
            else:
                chosen_indices = rng.choices(sample_pool, k=args.batch_size)
            chosen = [get_sequence(index) for index in chosen_indices]
            input_ids, targets, valid, masked = make_batch(
                chosen, args.mask_ratio, args.span_mean,
                random.Random(args.seed + rank * 1000003 + global_step))
            input_ids = input_ids.to(device)
            targets, valid, masked = targets.to(device), valid.to(device), masked.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids, valid, targets)
            full = valid[:, :, None].expand_as(masked)
            visible = full & ~masked
            masked_loss = F.cross_entropy(logits[masked].reshape(-1, VOCAB_SIZE),
                                          targets[masked].reshape(-1))
            visible_loss = F.cross_entropy(logits[visible].reshape(-1, VOCAB_SIZE),
                                           targets[visible].reshape(-1)) if visible.any() else logits.sum() * 0
            loss = masked_loss + args.unmasked_loss_weight * visible_loss
            loss.backward()
            optimizer.step()
            global_step += 1
            if rank == 0 and (global_step % args.log_every == 0 or global_step == 1):
                print(f"epoch={epoch_index + 1}/{epochs} step={global_step}/{total_steps} "
                      f"masked={int(masked.sum())} objective_loss={loss.item():.4f} "
                      f"masked_loss={masked_loss.item():.4f} "
                      f"visible_loss={visible_loss.item():.4f} "
                      f"lr={optimizer.param_groups[0]['lr']:.8g}", flush=True)
            if args.save_every and global_step % args.save_every == 0:
                evaluation = evaluate_subset(
                    model, get_sequence, eval_pool, args, device, rank, world)
                if rank == 0:
                    args.save.parent.mkdir(parents=True, exist_ok=True)
                    module = model.module if distributed else model
                    temporary = args.save.with_name(args.save.name + f".tmp.{os.getpid()}")
                    checkpoint = {
                        "model": module.state_dict(), "optimizer": optimizer.state_dict(),
                        "config": vars(args), "step": global_step,
                        "epoch": epoch_index + 1,
                        "step_in_epoch": step_in_epoch + 1,
                        "train_sequences": n_train_sequences,
                        "eval_sequences": n_eval_sequences,
                        **evaluation,
                    }
                    torch.save(checkpoint, temporary)
                    os.replace(temporary, args.save)
                    print(f"eval step={global_step} "
                          f"generation_loss={evaluation['eval_generation_loss']:.4f} "
                          f"masked_loss={evaluation['eval_masked_loss']:.4f} "
                          f"masked_top1={evaluation['eval_masked_top1']:.4f} "
                          f"masked_top5={evaluation['eval_masked_top5']:.4f} "
                          f"masked_top1_parts={evaluation['eval_masked_top1_parts']} "
                          f"samples={evaluation['eval_samples']} saved={args.save}",
                          flush=True)
                if distributed:
                    dist.barrier()
    final_evaluation = evaluate_subset(
        model, get_sequence, eval_pool, args, device, rank, world)
    if rank == 0:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        module = model.module if distributed else model
        torch.save({"model": module.state_dict(), "optimizer": optimizer.state_dict(),
                    "config": vars(args), "step": global_step,
                    "epoch": epochs,
                    "step_in_epoch": steps_per_epoch,
                    "train_sequences": n_train_sequences,
                    "eval_sequences": n_eval_sequences,
                    **final_evaluation}, args.save)
        print(f"eval step={global_step} "
              f"generation_loss={final_evaluation['eval_generation_loss']:.4f} "
              f"masked_loss={final_evaluation['eval_masked_loss']:.4f} "
              f"masked_top1={final_evaluation['eval_masked_top1']:.4f} "
              f"masked_top5={final_evaluation['eval_masked_top5']:.4f} "
              f"masked_top1_parts={final_evaluation['eval_masked_top1_parts']} "
              f"samples={final_evaluation['eval_samples']} saved={args.save}",
              flush=True)
    if distributed:
        dist.barrier()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
