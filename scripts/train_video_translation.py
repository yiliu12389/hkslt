
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataset as data_mod  # noqa: E402
from label_norm import row_text  # noqa: E402
from label_norm import normalize_gloss_label  # noqa: E402
from train_clip import VideoTextDataset, collate, text_inputs  # noqa: E402
from decoder import TextDecoder  # noqa: E402
from video_encoder import VideoEncoder  # noqa: E402


class VideoTranslationModel(torch.nn.Module):
    def __init__(self, video_encoder, decoder):
        super().__init__()
        self.video_encoder = video_encoder
        self.decoder = decoder

    def visual_memory(self, frames, lengths):
        # The decoder consumes the Global Transformer sequence, not the CLIP
        # CLS vector and not the pre-global Conv/source sequence.
        _, _, token_lengths, tokens = self.video_encoder(
            frames, lengths, return_tokens=True)
        positions = torch.arange(tokens.shape[1], device=tokens.device)[None, :]
        mask = positions < token_lengths[:, None]
        return tokens, mask

    def forward(self, frames, lengths, input_ids, attention_mask, labels):
        memory, mask = self.visual_memory(frames, lengths)
        return self.decoder(input_ids, attention_mask, memory, mask.long(), labels,
                            detach_memory=False, label_smoothing=0.0)


@torch.no_grad()
def generate_beam(decoder, memory, memory_mask, start_id, eos_id, num_beams, max_new_tokens):
    """Direct beam search over video memory; no mBART text encoder is involved."""
    sequences = []
    for sample_memory, sample_mask in zip(memory, memory_mask):
        beams = [([start_id], 0.0, False)]
        for _ in range(max_new_tokens):
            candidates = []
            for tokens, score, ended in beams:
                if ended:
                    candidates.append((tokens, score, True))
                    continue
                ids = torch.tensor([tokens], device=memory.device, dtype=torch.long)
                output = decoder.text_decoder(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    encoder_hidden_states=sample_memory[None],
                    encoder_attention_mask=sample_mask[None].long(),
                    use_cache=False,
                    return_dict=True,
                )
                logits = decoder.lm_head(output.last_hidden_state[:, -1]) + decoder.final_logits_bias
                values, indices = torch.topk(torch.log_softmax(logits[0], dim=-1), num_beams)
                for value, index in zip(values.tolist(), indices.tolist()):
                    candidates.append((tokens + [index], score + value, index == eos_id))
            # length penalty 1: compare average log probability per generated token.
            beams = sorted(candidates, key=lambda item: item[1] / max(len(item[0]) - 1, 1),
                           reverse=True)[:num_beams]
            if all(ended for _, _, ended in beams):
                break
        completed = [beam for beam in beams if beam[2]]
        sequences.append(max(completed or beams,
                             key=lambda item: item[1] / max(len(item[0]) - 1, 1))[0])
    max_len = max(map(len, sequences))
    result = torch.full((len(sequences), max_len), decoder.config.pad_token_id,
                        dtype=torch.long, device=memory.device)
    for index, tokens in enumerate(sequences):
        result[index, :len(tokens)] = torch.tensor(tokens, device=memory.device)
    return result


@torch.no_grad()
def generate_greedy(decoder, memory, memory_mask, start_id, eos_id, max_new_tokens):
    """Batched free decoding for the exact-label metric."""
    ids = torch.full((memory.shape[0], 1), start_id, dtype=torch.long,
                     device=memory.device)
    ended = torch.zeros(memory.shape[0], dtype=torch.bool, device=memory.device)
    for _ in range(max_new_tokens):
        out = decoder.text_decoder(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            encoder_hidden_states=memory, encoder_attention_mask=memory_mask.long(),
            use_cache=False, return_dict=True,
        )
        logits = decoder.lm_head(out.last_hidden_state[:, -1]) + decoder.final_logits_bias
        nxt = logits.argmax(dim=-1)
        nxt = torch.where(ended, torch.full_like(nxt, decoder.config.pad_token_id), nxt)
        ids = torch.cat([ids, nxt[:, None]], dim=1)
        ended |= nxt.eq(eos_id)
        if bool(ended.all()):
            break
    return ids


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(ROOT / "video_translation_manifest.jsonl"))
    parser.add_argument("--video-root", default=str(ROOT.parent))
    parser.add_argument("--init-from", required=True,
                        help="Checkpoint used to initialize the video encoder.")
    parser.add_argument("--mbart", default=str(ROOT / "models/mbart_small_text"),
                        help="Matching 15,484-token Chinese tokenizer")
    parser.add_argument("--decoder-model", default=str(ROOT / "models/mbart_small_text"),
                        help="Full pretrained mBART model used to initialize the decoder.")
    parser.add_argument("--decoder-init", choices=("pretrained", "embeddings", "random"),
                        default="pretrained",
                        help="Use all decoder weights, only the pretrained lexical table, or no pretrained decoder weights.")
    parser.add_argument("--decoder-layers", type=int, default=12,
                        help="Number of decoder layers; use 12 for the pretrained mBART adaptor setup.")
    parser.add_argument("--out", default=str(ROOT / "checkpoints/video_translation"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=256)
    parser.add_argument("--max-text-length", type=int, default=512)
    parser.add_argument("--lr-video", type=float, default=1e-4)
    parser.add_argument("--lr-decoder", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--amp-bf16", action="store_true")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--generation-samples", type=int, default=8,
                        help="Generate this many validation examples per epoch; 0 disables")
    parser.add_argument("--max-generation-length", type=int, default=150)
    parser.add_argument("--save-every", type=int, default=500,
                        help="Save resumable progress.pt every this many global batches; zero disables")
    parser.add_argument("--resume", default=None,
                        help="Resume this script's checkpoint, including optimizer")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--isolated-gloss-cross-source", action="store_true",
                        help="Use only isolated gloss clips; hold out one recording source per label.")
    parser.add_argument("--isolated-gloss-holdout-video", action="store_true",
                        help="Use all isolated gloss clips for training, but hold out one video from "
                             "each label that has at least two videos for validation.")
    parser.add_argument("--no-exact-match", action="store_false", dest="exact_match",
                        help="Skip free-generation exact-match validation.")
    parser.add_argument("--exact-match-max-items", type=int, default=256,
                        help="Maximum held-out videos freely decoded per validation epoch; 0 means all.")
    parser.set_defaults(exact_match=True)
    return parser.parse_args()


def cross_source_gloss_split(rows, seed):
    """Per gloss, hold out one complete recording source for unseen-source eval."""
    valid_sources = {"qilong", "HKSD", "hksl_browser_videos"}
    groups = {}
    for row in rows:
        if row.get("source") not in valid_sources:
            continue
        label = normalize_gloss_label(row.get("gloss", ""))
        if not label:
            continue
        groups.setdefault(label, []).append(row)
    train, val = [], []
    for label, members in groups.items():
        sources = sorted({row["source"] for row in members})
        if len(sources) < 2:
            continue
        digest = int(hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()[:8], 16)
        held_source = sources[digest % len(sources)]
        for row in members:
            # The normalized dictionary label is the exact decoder target.
            item = dict(row)
            item["gloss"] = label
            item["subtitle"] = label
            (val if row["source"] == held_source else train).append(item)
    if not train or not val:
        raise ValueError("cross-source gloss split produced an empty side")
    return train, val


def repeated_label_video_split(rows, seed):
    """Keep every isolated clip, holding out one clip only for repeated labels.

    Labels represented by one video have no valid unseen-video test item, so they
    remain training-only.  For a repeated label, the held-out file is stable for
    a seed and all remaining recordings of that same normalized label train.
    """
    valid_sources = {"qilong", "HKSD", "hksl_browser_videos"}
    groups = {}
    for row in rows:
        if row.get("source") not in valid_sources:
            continue
        label = normalize_gloss_label(row.get("gloss", ""))
        if label:
            groups.setdefault(label, []).append(row)
    train, val = [], []
    for label, members in groups.items():
        members = sorted(members, key=lambda item: item["video_filename"])
        held_index = None
        if len(members) >= 2:
            digest = int(hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()[:8], 16)
            held_index = digest % len(members)
        for index, row in enumerate(members):
            item = dict(row)
            item["gloss"] = label
            item["subtitle"] = label
            (val if index == held_index else train).append(item)
    if not train or not val:
        raise ValueError("repeated-label video split produced an empty side")
    return train, val


def init_distributed():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return world > 1, world, rank, local_rank, device


def unwrap(model):
    return model.module if isinstance(model, DDP) else model


def checkpoint_state(model, optimizer, epoch, batch_in_epoch, best_val, args,
                     val_loss=None, val_exact_match=None, epoch_complete=False):
    return {
        "model": unwrap(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "epoch_complete": epoch_complete,
        "val_loss": val_loss,
        "val_exact_match": val_exact_match,
        "best_val": best_val,
        "args": vars(args),
    }


def save_checkpoint(state, path: Path):
    """Avoid leaving an unreadable checkpoint if a job is interrupted mid-save."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def initialize_model(args, device, tokenizer, init_checkpoint):
    saved_args = init_checkpoint.get("args", {})
    embed_dim = int(saved_args.get("embed_dim", 1024))
    video = VideoEncoder(
        out_dim=embed_dim,
        head_type=saved_args.get("head_type", "linear"),
        temporal_module="conv",
        conv_type=2,
        global_layers=3,
        visual_encoder=saved_args.get("mbart", "facebook/mbart-large-cc25"),
    )
    video.load_state_dict(init_checkpoint["video_encoder"], strict=True)

    decoder = TextDecoder(args.decoder_model, init_mode=args.decoder_init,
                          decoder_layers=args.decoder_layers)
    if len(tokenizer) != decoder.config.vocab_size:
        raise ValueError(
            f"tokenizer vocab ({len(tokenizer)}) != decoder vocab ({decoder.config.vocab_size})")
    if decoder.config.d_model != embed_dim:
        raise ValueError(
            f"video token width ({embed_dim}) != decoder d_model ({decoder.config.d_model})")

    # Decoder deliberately comes from --decoder-model, rather than the old
    # training checkpoint.  This makes the experiment test video-memory
    # grounding with a full, 12-layer pretrained language decoder.
    return VideoTranslationModel(video, decoder).to(device)


def main():
    args = parse_args()
    distributed, world, rank, _, device = init_distributed()
    random.seed(args.seed)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    data_mod.VIDEO_DIR = args.video_root

    with open(args.manifest, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if args.isolated_gloss_holdout_video:
        train_rows, val_rows = repeated_label_video_split(rows, args.seed)
    elif args.isolated_gloss_cross_source:
        train_rows, val_rows = cross_source_gloss_split(rows, args.seed)
    else:
        if not all(row.get("split") in {"train", "val"} for row in rows):
            raise ValueError("Manifest must define an explicit train/val split on every row")
        train_rows = [row for row in rows if row["split"] == "train"]
        val_rows = [row for row in rows if row["split"] == "val"]
    if not train_rows or not val_rows:
        raise ValueError("Manifest has an empty train or validation split")

    tokenizer = AutoTokenizer.from_pretrained(
        args.mbart, src_lang="zh_CN", tgt_lang="zh_CN", local_files_only=True)
    init_checkpoint = torch.load(args.init_from, map_location="cpu",
                                 weights_only=False, mmap=True)
    model = initialize_model(args, device, tokenizer, init_checkpoint)
    start_epoch = 0
    resume_batch = 0
    best_val = float("inf")
    if args.resume:
        resume_checkpoint = torch.load(args.resume, map_location="cpu",
                                       weights_only=False, mmap=True)
        model.load_state_dict(resume_checkpoint["model"], strict=True)
        best_val = float(resume_checkpoint.get(
            "best_val", resume_checkpoint.get("val_loss", float("inf"))))
        if resume_checkpoint.get("epoch_complete", True):
            start_epoch = int(resume_checkpoint["epoch"]) + 1
        else:
            start_epoch = int(resume_checkpoint["epoch"])
            resume_batch = int(resume_checkpoint.get("batch_in_epoch", 0))

    if distributed:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
                    find_unused_parameters=True)
    module = unwrap(model)
    decoder_parameters = [p for p in module.decoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": module.video_encoder.parameters(), "lr": args.lr_video},
        {"params": decoder_parameters, "lr": args.lr_decoder},
    ], weight_decay=args.weight_decay)
    if args.resume:
        optimizer.load_state_dict(resume_checkpoint["optimizer"])

    train_dataset = VideoTextDataset(train_rows, args.max_frames, augment=True)
    val_dataset = VideoTextDataset(val_rows, args.max_frames, augment=False)
    train_sampler = DistributedSampler(train_dataset, num_replicas=world,
                                       rank=rank, shuffle=True, seed=args.seed) if distributed else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world,
                                     rank=rank, shuffle=False) if distributed else None
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=train_sampler is None, sampler=train_sampler,
                              num_workers=args.workers, collate_fn=collate,
                              drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            sampler=val_sampler, shuffle=False,
                            num_workers=args.workers, collate_fn=collate,
                            drop_last=False)
    output = Path(args.out)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        print(f"video->mBART training: train={len(train_rows)} val={len(val_rows)} "
              f"device={device} world={world} init_video={args.init_from} "
              f"decoder_model={args.decoder_model} decoder_init={args.decoder_init} "
              f"decoder_layers={args.decoder_layers} cross_source_gloss={args.isolated_gloss_cross_source} "
              f"repeated_label_holdout={args.isolated_gloss_holdout_video}", flush=True)
    if distributed:
        dist.barrier()

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        train_sum = train_count = 0
        for step, batch in enumerate(train_loader):
            if epoch == start_epoch and step < resume_batch:
                continue
            if args.max_steps_per_epoch and step >= args.max_steps_per_epoch:
                break
            frames, lengths, indices, valid = batch
            frames, lengths, valid = frames.to(device), lengths.to(device), valid.to(device)
            global_valid = valid.sum().to(dtype=torch.long)
            if distributed:
                dist.all_reduce(global_valid, op=dist.ReduceOp.SUM)
            # Every rank must execute the same DDP forward/backward calls.  Do
            # not process a paired step when any local sample was rejected by
            # the video-length filter; a single valid rank is not sufficient.
            if global_valid.item() != world * args.batch_size:
                continue
            input_ids, attention_mask = text_inputs(tokenizer, train_rows, indices, device,
                                                     args.max_text_length)
            labels = input_ids.clone()
            labels[~valid] = -100
            local_empty = not bool(valid.any())
            if local_empty:
                labels[0, 0] = tokenizer.eos_token_id
            optimizer.zero_grad(set_to_none=True)
            amp_enabled = args.amp_bf16 and device.type == "cuda"
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=amp_enabled):
                loss, _ = model(frames, lengths, input_ids, attention_mask, labels)
                loss = loss * 0.0 if local_empty else loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite translation loss at epoch={epoch} step={step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()
            train_sum += float(loss.detach())
            train_count += 1
            if rank == 0 and (step + 1) % 50 == 0:
                print(f"epoch={epoch} step={step + 1} translation_loss="
                      f"{train_sum / train_count:.4f}", flush=True)
            if args.save_every and (step + 1) % args.save_every == 0:
                if rank == 0:
                    state = checkpoint_state(
                        model, optimizer, epoch, step + 1, best_val, args,
                        epoch_complete=False)
                    save_checkpoint(state, output / "progress.pt")
                    print(f"saved progress epoch={epoch} batch={step + 1}", flush=True)
                if distributed:
                    dist.barrier()

        model.eval()
        val_sum = val_count = exact_hits = exact_count = 0
        sample_lines = []
        with torch.no_grad():
            for batch in val_loader:
                frames, lengths, indices, valid = batch
                frames, lengths, valid = frames.to(device), lengths.to(device), valid.to(device)
                global_valid = valid.sum().to(dtype=torch.long)
                if distributed:
                    dist.all_reduce(global_valid, op=dist.ReduceOp.SUM)
                if global_valid.item() != world * args.batch_size:
                    continue
                input_ids, attention_mask = text_inputs(tokenizer, val_rows, indices, device,
                                                         args.max_text_length)
                labels = input_ids.clone()
                labels[~valid] = -100
                amp_enabled = args.amp_bf16 and device.type == "cuda"
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=amp_enabled):
                    loss, _ = model(frames, lengths, input_ids, attention_mask, labels)
                if valid.any():
                    val_sum += float(loss) * int(valid.sum())
                    val_count += int(valid.sum())
                per_rank_exact_limit = (args.exact_match_max_items + world - 1) // world
                if args.exact_match and (not args.exact_match_max_items or exact_count < per_rank_exact_limit):
                    base = unwrap(model)
                    memory, memory_mask = base.visual_memory(frames, lengths)
                    generated = generate_greedy(
                        base.decoder, memory, memory_mask,
                        tokenizer.lang_code_to_id['zh_CN'], tokenizer.eos_token_id,
                        max_new_tokens=24)
                    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
                    for local, prediction in enumerate(decoded):
                        if valid[local] and (not args.exact_match_max_items or exact_count < per_rank_exact_limit):
                            exact_hits += int(normalize_gloss_label(prediction) ==
                                              normalize_gloss_label(row_text(val_rows[indices[local]])))
                            exact_count += 1
                if rank == 0 and args.generation_samples and len(sample_lines) < args.generation_samples:
                    base = unwrap(model)
                    memory, memory_mask = base.visual_memory(frames, lengths)
                    generated = generate_beam(base.decoder, memory, memory_mask,
                                              tokenizer.lang_code_to_id['zh_CN'],
                                              tokenizer.eos_token_id, num_beams=5,
                                              max_new_tokens=args.max_generation_length)
                    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
                    for local, text in enumerate(decoded):
                        if valid[local] and len(sample_lines) < args.generation_samples:
                            sample_lines.append((row_text(val_rows[indices[local]]), text))
                if args.max_steps_per_epoch and val_count >= args.max_steps_per_epoch * args.batch_size:
                    break

        totals = torch.tensor([val_sum, val_count, exact_hits, exact_count], dtype=torch.float64, device=device)
        if distributed:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        val_loss = (totals[0] / totals[1].clamp_min(1)).item()
        val_exact = (totals[2] / totals[3].clamp_min(1)).item() if args.exact_match else float('nan')
        if rank == 0:
            print(f"epoch={epoch} val_translation_loss={val_loss:.4f} "
                  f"val_exact_match={val_exact:.4f} "
                  f"val_exact_count={int(totals[3].item())}", flush=True)
            if sample_lines:
                sample_path = output / f"samples_epoch{epoch}.txt"
                with sample_path.open("w", encoding="utf-8") as handle:
                    for reference, prediction in sample_lines:
                        handle.write(f"REF: {reference}\nPRED: {prediction}\n\n")
                print(f"saved video-to-text examples: {sample_path}", flush=True)
            state = checkpoint_state(
                model, optimizer, epoch, 0, min(best_val, val_loss), args,
                val_loss=val_loss, val_exact_match=val_exact, epoch_complete=True)
            save_checkpoint(state, output / "last.pt")
            if val_loss < best_val:
                best_val = val_loss
                state["best_val"] = best_val
                save_checkpoint(state, output / "best.pt")
                print("saved best video-to-text checkpoint", flush=True)
        if distributed:
            dist.barrier()

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
