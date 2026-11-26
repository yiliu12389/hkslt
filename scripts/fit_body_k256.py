"""Fit KMeans clusters for DWPose upper-body turn and relative-length features."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
BODY_FEATURE_NAMES = (
    "turn_012_sin", "turn_012_cos",
    "turn_123_sin", "turn_123_cos",
    "turn_456_sin", "turn_456_cos",
    "turn_045_sin", "turn_045_cos",
    "length_12_over_14", "length_23_over_14",
    "length_45_over_14", "length_56_over_14",
)
SHOULDER_WIDTH_EPS = 1e-6


def signed_turn(a, b, c):
    """Signed angle at b between rays b->a and b->c, in [-pi, pi]."""
    u = a - b
    v = c - b
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    dot = (u * v).sum(axis=-1)
    return np.arctan2(cross, dot)


def body_features(xy):
    """Build 12 body features from DWPose keypoints shaped [T,128,2].

    Four signed turns are encoded with sin/cos. Four bone lengths are divided
    by shoulder width, making the features invariant to uniform image scaling.
    """
    points = xy[:, 1:8, :]
    turns = (
        signed_turn(points[:, 0], points[:, 1], points[:, 2]),
        signed_turn(points[:, 1], points[:, 2], points[:, 3]),
        signed_turn(points[:, 4], points[:, 5], points[:, 6]),
        signed_turn(points[:, 0], points[:, 4], points[:, 5]),
    )
    angle_features = [value for turn in turns for value in (np.sin(turn), np.cos(turn))]
    shoulder_width = np.linalg.norm(points[:, 1] - points[:, 4], axis=-1)
    shoulder_width = np.maximum(shoulder_width, SHOULDER_WIDTH_EPS)
    lengths = (
        np.linalg.norm(points[:, 1] - points[:, 2], axis=-1) / shoulder_width,
        np.linalg.norm(points[:, 2] - points[:, 3], axis=-1) / shoulder_width,
        np.linalg.norm(points[:, 4] - points[:, 5], axis=-1) / shoulder_width,
        np.linalg.norm(points[:, 5] - points[:, 6], axis=-1) / shoulder_width,
    )
    return np.stack(angle_features + list(lengths), axis=1).astype(np.float32)


ROOT = Path(__file__).resolve().parents[2]
SKELETON_DIR = ROOT / "preprocessed_bc" / "sign_skeleton"
VALID_JSON = ROOT / "sign_align" / "normal_skeleton.json"
OUT = ROOT / "sign_align" / "checkpoints" / "body_turn_sincos_length12_k256_s3.pkl"
SAMPLE_EVERY = 3
N_CLUSTERS = 256
BATCH_ROWS = 8192
MIN_SHOULDER_WIDTH = 0.05


def valid_paths():
    with open(VALID_JSON, encoding="utf-8") as handle:
        names = json.load(handle)["normal_files"]
    return [SKELETON_DIR / name for name in names]


def read_features(path):
    x = np.load(path, mmap_mode="r")
    if x.ndim != 4 or x.shape[1:] != (1, 128, 2):
        return None
    xy = np.asarray(x[::SAMPLE_EVERY, 0], dtype=np.float32)
    if not np.isfinite(xy).all():
        return None
    shoulder_width = np.linalg.norm(xy[:, 2] - xy[:, 5], axis=-1)
    xy = xy[shoulder_width > MIN_SHOULDER_WIDTH]
    if len(xy) == 0:
        return None
    features = body_features(xy)
    if not np.isfinite(features).all():
        return None
    return features


def iter_features(paths):
    skipped = 0
    for i, path in enumerate(paths, 1):
        try:
            features = read_features(path)
        except Exception:
            features = None
        if features is None:
            skipped += 1
            continue
        yield i, features


def compute_stats(paths):
    feature_dim = len(BODY_FEATURE_NAMES)
    sums = np.zeros(feature_dim, dtype=np.float64)
    squares = np.zeros(feature_dim, dtype=np.float64)
    count = valid_videos = 0
    for i, features in iter_features(paths):
        sums += features.sum(axis=0, dtype=np.float64)
        squares += np.square(features, dtype=np.float64).sum(axis=0, dtype=np.float64)
        count += len(features)
        valid_videos += 1
        if i % 1000 == 0:
            print(f"stats videos={i}/{len(paths)} samples={count}", flush=True)
    if count == 0:
        raise RuntimeError("No valid body feature samples found")
    mean = sums / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 1e-8))
    skipped = len(paths) - valid_videos
    return mean.astype(np.float32), std.astype(np.float32), count, skipped


def train(paths, mean, std):
    model = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        batch_size=BATCH_ROWS,
        n_init=3,
        reassignment_ratio=0.01,
        random_state=42,
    )
    buffer = []
    buffered = 0
    fitted = False
    for i, features in iter_features(paths):
        buffer.append((features - mean) / std)
        buffered += len(features)
        while buffered >= BATCH_ROWS:
            batch = np.concatenate(buffer, axis=0)[:BATCH_ROWS]
            remainder = np.concatenate(buffer, axis=0)[BATCH_ROWS:]
            model.partial_fit(batch)
            fitted = True
            buffer = [remainder] if len(remainder) else []
            buffered = len(remainder)
        if i % 1000 == 0:
            print(f"fit videos={i}/{len(paths)}", flush=True)
    if buffered:
        batch = np.concatenate(buffer, axis=0)
        if len(batch) < N_CLUSTERS:
            raise RuntimeError(f"Final training batch has only {len(batch)} rows (< k={N_CLUSTERS})")
        model.partial_fit(batch)
        fitted = True
    if not fitted:
        raise RuntimeError("No training samples found")
    return model


def count_assignments(paths, model, mean, std):
    counts = np.zeros(N_CLUSTERS, dtype=np.int64)
    samples = 0
    for i, features in iter_features(paths):
        labels = model.predict((features - mean) / std)
        counts += np.bincount(labels, minlength=N_CLUSTERS)
        samples += len(labels)
        if i % 1000 == 0:
            print(f"count videos={i}/{len(paths)} samples={samples}", flush=True)
    return counts, samples


def main():
    global N_CLUSTERS, SAMPLE_EVERY, BATCH_ROWS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "stats", "fit", "count"), default="all")
    parser.add_argument("--k", type=int, default=N_CLUSTERS)
    parser.add_argument("--sample-every", type=int, default=SAMPLE_EVERY)
    parser.add_argument("--batch-rows", type=int, default=BATCH_ROWS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--skip-count", action="store_true")
    args = parser.parse_args()
    N_CLUSTERS, SAMPLE_EVERY, BATCH_ROWS = args.k, args.sample_every, args.batch_rows
    if N_CLUSTERS < 2 or SAMPLE_EVERY < 1 or BATCH_ROWS < N_CLUSTERS:
        parser.error("require k >= 2, sample-every >= 1, and batch-rows >= k")
    out = args.out if args.out.is_absolute() else ROOT / args.out
    paths = valid_paths()
    print(f"valid_videos={len(paths)} sample_every={SAMPLE_EVERY} k={N_CLUSTERS}", flush=True)

    if args.stage in ("all", "stats"):
        mean, std, samples, skipped = compute_stats(paths)
        payload = {
            "mean": mean, "std": std, "samples": samples, "skipped": skipped,
            "sample_every": SAMPLE_EVERY, "k": N_CLUSTERS,
            "feature_dim": len(BODY_FEATURE_NAMES), "features": list(BODY_FEATURE_NAMES),
            "coordinate_size": [224, 224],
            "point_convention": "DWPose points 1:8; local points 0-6 map to feature labels 1-7",
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as handle:
            pickle.dump(payload, handle)
        print(f"stats_saved={out} samples={samples} skipped={skipped}", flush=True)
        if args.stage == "stats":
            return
    else:
        with open(out, "rb") as handle:
            payload = pickle.load(handle)
        mean, std = payload["mean"], payload["std"]

    if args.stage in ("all", "fit"):
        payload["model"] = train(paths, mean, std)
        with open(out, "wb") as handle:
            pickle.dump(payload, handle)
        print(f"model_saved={out}", flush=True)
        if args.stage == "fit" or args.skip_count:
            return

    if "model" not in payload:
        raise RuntimeError(f"No model in {out}; run with --stage fit first")
    counts, samples = count_assignments(paths, payload["model"], mean, std)
    payload["counts"] = counts
    payload["samples"] = samples
    with open(out, "wb") as handle:
        pickle.dump(payload, handle)
    print(f"complete_saved={out} samples={samples} active_classes={(counts > 0).sum()}", flush=True)


if __name__ == "__main__":
    main()
