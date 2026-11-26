
from __future__ import annotations
import argparse, json, os, random, sys
import math
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.nn.functional import all_gather as diff_gather
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset as data_mod
from dataset import (VideoTextDataset, collate_video_text,
                     load_valid_sentence_rows, sentence_token_metadata,
                     split_sentence_rows, text_inputs)
from label_norm import row_text
from text_encoder import MBartTextTower, load_mbart_encoder
from video_encoder import VideoEncoder
from hard_negative_sampler import (HardNeighborBatchSampler,
                                   SemanticLengthBatchSampler)

LOG_HANDLE = None


def log(message=""):
    if LOG_HANDLE is not None:
        LOG_HANDLE.write(str(message) + "\n")
        LOG_HANDLE.flush()
    else:
        print(message, flush=True)

class Clip(nn.Module):
    def __init__(self, video_encoder, text_tower, temperature=.07):
        super().__init__(); self.video_encoder, self.text_tower = video_encoder, text_tower
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(1. / temperature))))
    def forward(self, frames, lengths, ids, mask, return_features=False):
        video_output = self.video_encoder(
            frames, lengths,
        )
        video_embedding = video_output[0]
        video = F.normalize(video_embedding.float(), dim=-1)
        sentence_text, _ = self.text_tower.forward_with_tokens(ids, mask)
        text = F.normalize(sentence_text.float(), dim=-1)
        if dist.is_available() and dist.is_initialized():
            all_video, all_text, rank = torch.cat(diff_gather(video)), torch.cat(diff_gather(text)), dist.get_rank()
        else: all_video, all_text, rank = video, text, 0
        scale = self.logit_scale.exp()
        result = (scale * video @ all_text.T, scale * text @ all_video.T, rank)
        if return_features:
            return (*result, video, text)
        return result


def save_checkpoint(path, state):
    """Atomically save a checkpoint, recreating its parent if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def row_source(row):
   
    explicit = row.get("source") or row.get("dataset")
    if explicit:
        return str(explicit)
    path = str(row["video_filename"]).replace("\\", "/")
    parts = [part for part in path.split("/") if part]
    known = ("qilong", "HKSD", "hksl_browser_videos")
    for name in known:
        if name.casefold() in {part.casefold() for part in parts}:
            return name
    if "sign_window" in parts:
        return "preprocessed_bc/sign_window"
    return parts[-2] if len(parts) > 1 else "unknown"


def setup():
    world, rank, local = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    if world > 1: dist.init_process_group("nccl")
    torch.cuda.set_device(local)
    return world, rank, local, torch.device(f"cuda:{local}")


def all_valid(valid, device, world):
    ok = torch.tensor(int(bool(valid.all())), device=device)
    if world > 1: dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    return bool(ok.item())


@torch.no_grad()
def build_hard_neighbors(video_features, text_features, indices, n_rows,
                         device, top_k=32, block_size=1024):
    """Mine unrestricted neighbors on a local GPU; keep only indices on CPU."""
    device = torch.device(device)
    video_features = F.normalize(video_features.float(), dim=-1)
    text_features = F.normalize(text_features.float(), dim=-1)
    video_all = video_features.to(device)
    text_all = text_features.to(device)
    order = torch.as_tensor(indices, dtype=torch.long)
    neighbors = {i: [] for i in range(n_rows)}
    for begin in range(0, len(order), block_size):
        end = min(begin + block_size, len(order))
        video_block = video_all[begin:end]
        text_block = text_all[begin:end]
        scores = 0.5 * (video_block @ text_all.T
                         + text_block @ video_all.T)
        for local in range(end - begin):
            anchor = int(order[begin + local])
            scores[local, begin + local] = -float("inf")
            k = min(top_k, max(0, len(order) - 1))
            if k:
                positions = torch.topk(scores[local], k=k).indices.cpu().tolist()
                neighbors[anchor] = [int(order[pos]) for pos in positions
                                     if torch.isfinite(scores[local, pos])]
    return neighbors


@torch.no_grad()
def subtitle_semantic_codes(text_tower, tokenizer, rows, cfg, device,
                            bits=10, seed=42):
    """Create deterministic compact LSH codes from mBART subtitle embeddings."""
    generator = torch.Generator(device=device); generator.manual_seed(seed)
    projection = F.normalize(torch.randn(cfg.embed_dim, bits, device=device,
                                         generator=generator), dim=0)
    codes = []
    was_training = text_tower.training; text_tower.eval()
    for start in range(0, len(rows), 256):
        ids, mask = text_inputs(tokenizer, rows, range(start, min(start + 256, len(rows))),
                                device, cfg.max_text_length)
        features = F.normalize(text_tower.forward_with_tokens(ids, mask)[0].float(), dim=-1)
        signs = features @ projection > 0
        weights = (1 << torch.arange(bits, device=device, dtype=torch.long))
        codes.extend((signs.long() * weights).sum(dim=1).cpu().tolist())
        if start and start % 25600 == 0:
            log(f"subtitle_semantic_index={start}/{len(rows)}")
    text_tower.train(was_training)
    return codes


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default=None,
                   help="optional JSONL override; default uses all sentence mappings filtered by normal_skeleton.json")
    p.add_argument("--sentence-mappings", default=str(ROOT.parent / "preprocessed_bc"),
                   help="directory containing all segment_mapping_*.json files")
    p.add_argument("--normal-skeleton", default=str(ROOT / "normal_skeleton.json"))
    p.add_argument("--video-root", default=str(ROOT.parent))
    p.add_argument("--out", required=True); p.add_argument("--mbart", required=True); p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4); p.add_argument("--workers", type=int, default=4); p.add_argument("--max-frames", type=int, default=256)
    p.add_argument("--max-text-length", type=int, default=512)
    p.add_argument("--val-ratio", type=float, default=.05,
                   help="fraction of complete sentence videos held out for validation")
    p.add_argument("--lr-video", type=float, default=1e-4); p.add_argument("--lr-text", type=float, default=1e-5)
    p.add_argument("--warmup-epochs", type=float, default=6.0)
    p.add_argument("--embed-dim", type=int, default=1024); p.add_argument("--head-type", choices=("identity", "linear"), default="linear")
    p.add_argument("--temporal-module", choices=("conv",), default="conv"); p.add_argument("--temperature", type=float, default=.07)
    p.add_argument("--weight-decay", type=float, default=.01); p.add_argument("--amp-bf16", action="store_true")
    p.add_argument("--no-train-augment", action="store_false", dest="train_augment"); p.set_defaults(train_augment=True)
    p.add_argument("--resume"); p.add_argument("--resume-training", action="store_true"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-file", default=None,
                   help="append logs here; defaults to <out>/train.log")
    p.add_argument("--semantic-bits", type=int, default=10,
                   help="LSH bits for subtitle-semantic batch buckets")
    p.add_argument("--eval-only", action="store_true",
                   help="load --resume and evaluate validation retrieval without updating weights")
    p.add_argument("--val-candidates", type=int, default=1000,
                   help="random validation candidate subset size per epoch")
    p.add_argument("--log-every", type=int, default=1000); p.add_argument("--eval-every-steps", type=int, default=2000)
    p.add_argument("--gpus", type=int, default=1)
    return p.parse_args()


def cosine_lr_factor(step, warmup_steps, total_steps):
    if warmup_steps > 0 and step <= warmup_steps:
        return step / warmup_steps
    progress = min(1.0, max(0.0, (step - warmup_steps) /
                            max(1, total_steps - warmup_steps)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def epoch(model, loader, rows, tokenizer, optimizer, cfg, device, rank, world, train,
          step_callback=None, skip_steps=0, schedule_step_offset=0,
          schedule_total_steps=0, warmup_steps=0, cache_indices=None):
    model.train(train); total = count = 0.
    gathered_features = []
    online_indices, online_video, online_text = [], [], []
    with torch.set_grad_enabled(train):
        for step, (frames, lengths, indices, valid) in enumerate(loader, 1):
            if step <= skip_steps:
                continue
            if not all_valid(valid, device, world): continue
            frames, lengths = frames.to(device), lengths.to(device)
            ids, mask = text_inputs(tokenizer, rows, indices, device, cfg.max_text_length)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp_bf16):
                if train:
                    vi, tv, owner, video_features, text_features = model(
                        frames, lengths, ids, mask, return_features=True
                    )
                    if cache_indices is None:
                        online_indices.extend(indices)
                        online_video.append(video_features.detach().float().cpu())
                        online_text.append(text_features.detach().float().cpu())
                    else:
                        chosen = [i for i, index in enumerate(indices)
                                  if index in cache_indices]
                        if chosen:
                            online_indices.extend(indices[i] for i in chosen)
                            online_text.append(text_features[chosen].detach().float().cpu())
                else:
                    vi, tv, owner, video_features, text_features = model(
                        frames, lengths, ids, mask, return_features=True
                    )
                target = owner * len(indices) + torch.arange(len(indices), device=device)
                loss = .5 * (F.cross_entropy(vi, target) + F.cross_entropy(tv, target))
            if train:
                factor = cosine_lr_factor(schedule_step_offset + step,
                                          warmup_steps, schedule_total_steps)
                for group, base_lr in zip(optimizer.param_groups,
                                          (cfg.lr_video, cfg.lr_text, cfg.lr_video)):
                    group["lr"] = base_lr * factor
                optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            total += float(loss.detach()) * len(indices)
            count += len(indices)
            if not train:
                gathered_features.append((
                    list(indices), video_features.detach().float().cpu(),
                    text_features.detach().float().cpu(),
                ))
            if train and rank == 0 and step % cfg.log_every == 0:
                log(f"step={step}/{len(loader)} loss={total/count:.4f}")
            if train and step_callback is not None:
                step_callback(step, total / count)
    stats = torch.tensor([total, count], dtype=torch.float64, device=device)
    if world > 1: dist.all_reduce(stats)
    batch_loss = (stats[0] / stats[1].clamp_min(1)).item()
    if train:
        local_cache = (
            online_indices,
            torch.cat(online_video, dim=0) if online_video else torch.empty(0, cfg.embed_dim),
            torch.cat(online_text, dim=0) if online_text else torch.empty(0, cfg.embed_dim),
        )
        return batch_loss, local_cache

    if world > 1:
        per_rank = [None for _ in range(world)]
        dist.all_gather_object(per_rank, gathered_features)
    else:
        per_rank = [gathered_features]
    full_metrics = torch.zeros(4, dtype=torch.float64, device=device)
    if rank == 0:
        by_index = {}
        for rank_batches in per_rank:
            for indices, videos, texts in rank_batches:
                for pos, index in enumerate(indices):
                    by_index.setdefault(index, (videos[pos], texts[pos]))
        ordered = [by_index[index] for index in sorted(by_index)]
        videos = torch.stack([item[0] for item in ordered]).to(device)
        texts = torch.stack([item[1] for item in ordered]).to(device)
        scale = (model.module if world > 1 else model).logit_scale.detach().float().exp()
        logits = scale * (videos @ texts.T)
        target = torch.arange(len(ordered), device=device)
        full_metrics[:] = torch.tensor([
            .5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)).item(),
            logits.argmax(dim=1).eq(target).float().mean().item(),
            logits.T.argmax(dim=1).eq(target).float().mean().item(),
            len(ordered),
        ], dtype=torch.float64, device=device)
    if world > 1:
        dist.broadcast(full_metrics, src=0)
    return batch_loss, *(x.item() for x in full_metrics)


def main():
    global LOG_HANDLE
    cfg = parse_args(); world, rank, local, device = setup(); random.seed(cfg.seed + rank); np.random.seed(cfg.seed + rank); torch.manual_seed(cfg.seed + rank)
    if cfg.resume is None and not cfg.eval_only:
        candidate = Path(cfg.out) / "last.pt"
        if candidate.exists():
            cfg.resume = str(candidate)
    if cfg.resume is not None and not cfg.eval_only:
        cfg.resume_training = True
    if rank == 0:
        log_path = Path(cfg.log_file) if cfg.log_file else Path(cfg.out) / "train.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        LOG_HANDLE = log_path.open("a", encoding="utf-8")
    data_mod.VIDEO_DIR = cfg.video_root
    if cfg.manifest:
        all_rows = [json.loads(line) for line in open(cfg.manifest, encoding="utf-8") if line.strip()]
        for manifest_index, row in enumerate(all_rows):
            row["_manifest_index"] = manifest_index
        rows = [row for row in all_rows
                if row.get("subtitle") or row.get("gloss") or row.get("text")]
        excluded_sentences = len(all_rows) - len(rows)
        mapping_counts = None
        data_source = "jsonl_manifest"
    else:
        rows, mapping_counts = load_valid_sentence_rows(
            cfg.sentence_mappings, cfg.normal_skeleton
        )
        excluded_sentences = 0
        data_source = "all_normal_skeleton_sentences"
    train_rows, val_rows = split_sentence_rows(rows, cfg.val_ratio, cfg.seed)
    val_pool_rows = list(val_rows)
    val_rows_full = len(val_rows)
    if cfg.val_candidates:
        if cfg.val_candidates < 1:
            raise ValueError("--val-candidates must be nonnegative")
        if len(val_rows) > cfg.val_candidates:
            val_rng = random.Random(cfg.seed + 1)
            selected_val = sorted(val_rng.sample(range(len(val_rows)), cfg.val_candidates))
            val_rows = [val_rows[i] for i in selected_val]
    val_sources = {}
    for row in val_rows:
        source = row_source(row)
        val_sources[source] = val_sources.get(source, 0) + 1
    tokenizer, encoder, dim = load_mbart_encoder(cfg.mbart, lora_r=0, trainable=True)
    payload = [None]
    if rank == 0:
        payload[0] = sentence_token_metadata(train_rows, tokenizer)[0]
    if world > 1:
        dist.broadcast_object_list(payload, src=0)
    lengths = payload[0]
    for index, length in enumerate(lengths):
        train_rows[index]["_text_length"] = length
    video = VideoEncoder(out_dim=cfg.embed_dim, head_type=cfg.head_type,
                         temporal_module=cfg.temporal_module, conv_type=2,
                         global_layers=3, visual_encoder=cfg.mbart)
    text = MBartTextTower(encoder, d_in=dim, embed_dim=cfg.embed_dim, head_type=cfg.head_type)
    model = Clip(video, text, cfg.temperature).to(device); checkpoint = torch.load(cfg.resume, map_location="cpu", weights_only=False) if cfg.resume else None
    if checkpoint:
        video.load_state_dict(checkpoint["video_encoder"], strict=True)
        text.load_state_dict(checkpoint["text_tower"]); model.logit_scale.data.copy_(checkpoint["logit_scale"].to(device))
    if world > 1: model = nn.parallel.DistributedDataParallel(model, device_ids=[local])
    module = model.module if world > 1 else model
    optimizer = torch.optim.AdamW([{"params": module.video_encoder.parameters(), "lr": cfg.lr_video}, {"params": module.text_tower.parameters(), "lr": cfg.lr_text}, {"params": [module.logit_scale], "lr": cfg.lr_video}], weight_decay=cfg.weight_decay)
    start, best, resume_step = 0, float("inf"), 0
    if cfg.resume_training:
        if checkpoint is None: raise ValueError("--resume-training requires --resume")
        optimizer.load_state_dict(checkpoint["optimizer"])
        resume_step = 0
        start = checkpoint["epoch"] + 1
       
        best = checkpoint.get("best_val_loss") if "val_full_loss" in checkpoint else float("inf")
    semantic_payload = [None]
    if rank == 0:
        semantic_payload[0] = subtitle_semantic_codes(
            module.text_tower, tokenizer, train_rows, cfg, device,
            bits=cfg.semantic_bits, seed=cfg.seed,
        )
    if world > 1:
        dist.broadcast_object_list(semantic_payload, src=0)
    semantic_codes = semantic_payload[0]
    train_ds = VideoTextDataset(train_rows, cfg.max_frames, cfg.train_augment)
    val_ds = VideoTextDataset(val_rows, cfg.max_frames)
    if cfg.eval_only:
        tr_sampler = None
    else:
        tr_sampler = SemanticLengthBatchSampler(
            lengths, semantic_codes, per_rank_batch=cfg.batch_size,
            world_size=world, rank=rank, seed=cfg.seed,
        )
    va_sampler = DistributedSampler(val_ds, world, rank, shuffle=False) if world > 1 else None
    if cfg.eval_only:
        tr = None
    else:
        tr = DataLoader(train_ds, batch_sampler=tr_sampler,
                        num_workers=cfg.workers, collate_fn=collate_video_text)
    va = DataLoader(val_ds, batch_size=cfg.batch_size, sampler=va_sampler, num_workers=cfg.workers, collate_fn=collate_video_text)
    out = Path(cfg.out); out.mkdir(parents=True, exist_ok=True)
    if rank == 0 and cfg.resume_training and checkpoint is not None:
        initial_best_path = out / "best.pt"
        if not initial_best_path.exists():
            save_checkpoint(initial_best_path, checkpoint)
    if rank == 0:
        src_counts = {}
        for row in train_rows:
            source = row_source(row)
            src_counts[source] = src_counts.get(source, 0) + 1
        log(
              f"train={len(train_rows)} "
              f"train_steps_per_epoch={len(tr) if tr is not None else 0} "
              f"val={len(va)} "
              f"total_train_steps={cfg.epochs * len(tr) if tr is not None else 0} "
              f"sampler={type(tr_sampler).__name__} ")
        log(f"length_bucket_prepare samples={len(train_rows)} "
            f"single_pool=True semantic_buckets={1 << cfg.semantic_bits} "
            f"batches={len(tr_sampler) if tr_sampler is not None else 0} "
            f"no_repeat=True")
    if cfg.eval_only:
        vbl, vl, vr1, vt1, vcount = epoch(
            model, va, val_rows, tokenizer, optimizer, cfg, device, rank, world, False
        )
        if rank == 0:
            log(f"eval_only val_batch_loss={vbl:.4f} val_full_loss={vl:.4f} "
                  f"val_R@1={vr1:.4f} val_text_R@1={vt1:.4f} "
                  f"val_candidates={int(vcount)}")
        if world > 1:
            dist.destroy_process_group()
        return
    if cfg.eval_every_steps < 1:
        raise ValueError("--eval-every-steps must be at least 1")
    if cfg.warmup_epochs < 0 or cfg.warmup_epochs >= cfg.epochs:
        raise ValueError("--warmup-epochs must be nonnegative and less than --epochs")
    schedule_total_steps = cfg.epochs * len(tr)
    warmup_steps = round(cfg.warmup_epochs * len(tr))
    global_step = (int(checkpoint.get("global_step", start * len(tr)))
                   if cfg.resume_training and checkpoint else 0)
    for e in range(start, cfg.epochs):
        if cfg.val_candidates and len(val_pool_rows) > cfg.val_candidates:
            val_rng = random.Random(cfg.seed + 1000 + e)
            selected_val = sorted(val_rng.sample(
                range(len(val_pool_rows)), cfg.val_candidates))
            val_rows = [val_pool_rows[i] for i in selected_val]
            val_ds = VideoTextDataset(val_rows, cfg.max_frames)
            va_sampler = (DistributedSampler(
                val_ds, world, rank, shuffle=False
            ) if world > 1 else None)
            va = DataLoader(
                val_ds, batch_size=cfg.batch_size, sampler=va_sampler,
                shuffle=False, num_workers=cfg.workers, collate_fn=collate_video_text,
            )
            if rank == 0:
                log(f"val_epoch={e} val_candidates={len(val_rows)} "
                      f"val_seed={cfg.seed + 1000 + e}")
        if hasattr(tr_sampler, "set_epoch"):
            tr_sampler.set_epoch(e)
        skip_steps = resume_step if e == start else 0
        epoch_step_offset = global_step - skip_steps

        def evaluate_on_step(local_step, running_train_loss):
            nonlocal best
            step_number = epoch_step_offset + local_step
            if step_number % cfg.eval_every_steps != 0 or local_step == len(tr):
                return
            vbl, vl, vr1, vt1, vcount = epoch(
                model, va, val_rows, tokenizer, optimizer, cfg, device,
                rank, world, False,
            )
            if rank == 0:
                improved = vl < best
                best = min(best, vl)
                state = {"video_encoder": module.video_encoder.state_dict(),
                         "text_tower": module.text_tower.state_dict(),
                         "logit_scale": module.logit_scale.detach().cpu(),
                         "optimizer": optimizer.state_dict(), "epoch": e,
                         "step_in_epoch": local_step, "global_step": step_number,
                         "val_loss": vl, "val_full_loss": vl, "val_batch_loss": vbl,
                         "val_R@1": vr1, "val_text_R@1": vt1,
                         "val_R@1_candidates": int(vcount),
                         "best_val_loss": best, "args": vars(cfg),
                         "train_loss": running_train_loss}
                save_checkpoint(out / "last.pt", state)
                if improved:
                    save_checkpoint(out / "best.pt", state)
                log(f"step={step_number} train_loss={running_train_loss:.4f} "
                      f"val_batch_loss={vbl:.4f} val_full_loss={vl:.4f} "
                      f"val_R@1={vr1:.4f} val_text_R@1={vt1:.4f} "
                      f"val_R@1_candidates={int(vcount)} saved={'best' if improved else 'last'}")
            else:
                best = min(best, vl)
            model.train(True)

        tl, local_cache = epoch(
            model, tr, train_rows, tokenizer, optimizer, cfg, device, rank, world,
            True, step_callback=evaluate_on_step, skip_steps=skip_steps,
            schedule_step_offset=epoch_step_offset,
            schedule_total_steps=schedule_total_steps, warmup_steps=warmup_steps,
            cache_indices=[],
        )
        global_step = epoch_step_offset + len(tr)
        resume_step = 0
        vbl, vl, vr1, vt1, vcount = epoch(model, va, val_rows, tokenizer, optimizer, cfg, device, rank, world, False)
        if rank == 0:
            state = {"video_encoder": module.video_encoder.state_dict(), "text_tower": module.text_tower.state_dict(), "logit_scale": module.logit_scale.detach().cpu(), "optimizer": optimizer.state_dict(), "epoch": e, "step_in_epoch": 0, "global_step": global_step, "val_loss": vl, "val_full_loss": vl, "val_batch_loss": vbl, "val_R@1": vr1, "val_text_R@1": vt1, "val_R@1_candidates": int(vcount), "best_val_loss": min(best, vl), "args": vars(cfg), "train_loss": tl}
            save_checkpoint(out / "last.pt", state); log(f"epoch={e} train_loss={tl:.4f} val_batch_loss={vbl:.4f} val_full_loss={vl:.4f} val_R@1={vr1:.4f} val_text_R@1={vt1:.4f} val_R@1_candidates={int(vcount)}")
            if vl < best: best = vl; save_checkpoint(out / "best.pt", state); log("saved best")
    if world > 1: dist.destroy_process_group()


if __name__ == "__main__": main()
