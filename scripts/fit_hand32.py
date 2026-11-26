"""Robust two-pass K=256 clustering for 32-D hand geometry features."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

FINGERTIP_POINTS = np.array([4, 8, 12, 16, 20])
FINGER_MCP_POINTS = np.array([1, 5, 9, 13, 17])
FINGER_PIP_POINTS = np.array([6, 10, 14, 18])

FEATURE_NAMES = (
    "curl_thumb_mcp", "curl_thumb_ip",
    "curl_index_pip", "curl_index_dip",
    "curl_middle_pip", "curl_middle_dip",
    "curl_ring_pip_dip_mean", "curl_pinky_pip_dip_mean",
    "flexion_index_mcp", "flexion_middle_mcp",
    "flexion_ring_mcp", "flexion_pinky_mcp",
    "tipdist_thumb_index_over_palm",
    "tipdist_thumb_middle_over_palm",
    "tipdist_thumb_ring_over_palm",
    "tipdist_thumb_pinky_over_palm",
    "tipdist_index_middle_over_palm",
    "tipdist_index_ring_over_palm",
    "tipdist_index_pinky_over_palm",
    "tipdist_middle_ring_over_palm",
    "tipdist_middle_pinky_over_palm",
    "tipdist_ring_pinky_over_palm",
    "abduction_thumb_index", "abduction_index_middle",
    "abduction_middle_ring", "abduction_ring_pinky",
)

FEATURE_NAMES_32 = FEATURE_NAMES + (
    "wrist_to_middle_mcp_direction_x", "wrist_to_middle_mcp_direction_y",
    "middle_mcp_to_tip_direction_x", "middle_mcp_to_tip_direction_y",
    "index_mcp_to_pinky_mcp_direction_x", "index_mcp_to_pinky_mcp_direction_y",
)


def _unsigned_joint_angle(a, b, c):
    u = a - b
    v = c - b
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    dot = (u * v).sum(axis=-1)
    return np.arctan2(np.abs(cross), dot)


def _unsigned_vector_angle(u, v):
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    dot = (u * v).sum(axis=-1)
    return np.arctan2(np.abs(cross), dot)


def build_hand_geometry26(hand):
    """Return [T,26] angle and relative-length features for one hand."""
    hand = np.asarray(hand, dtype=np.float32)
    if hand.ndim != 3 or hand.shape[1:] != (21, 2):
        raise ValueError(f"expected [T,21,2], got {hand.shape}")
    wrist = hand[:, 0]
    palm_length = np.linalg.norm(hand[:, 9] - wrist, axis=1).clip(1e-6)
    curl = np.stack([
        _unsigned_joint_angle(hand[:, 1], hand[:, 2], hand[:, 3]),
        _unsigned_joint_angle(hand[:, 2], hand[:, 3], hand[:, 4]),
        _unsigned_joint_angle(hand[:, 5], hand[:, 6], hand[:, 7]),
        _unsigned_joint_angle(hand[:, 6], hand[:, 7], hand[:, 8]),
        _unsigned_joint_angle(hand[:, 9], hand[:, 10], hand[:, 11]),
        _unsigned_joint_angle(hand[:, 10], hand[:, 11], hand[:, 12]),
        0.5 * (_unsigned_joint_angle(hand[:, 13], hand[:, 14], hand[:, 15])
               + _unsigned_joint_angle(hand[:, 14], hand[:, 15], hand[:, 16])),
        0.5 * (_unsigned_joint_angle(hand[:, 17], hand[:, 18], hand[:, 19])
               + _unsigned_joint_angle(hand[:, 18], hand[:, 19], hand[:, 20])),
    ], axis=1)


    nonthumb_mcp_rays = hand[:, FINGER_MCP_POINTS[1:]] - wrist[:, None, :]
    proximal_phalanges = hand[:, FINGER_PIP_POINTS] - hand[:, FINGER_MCP_POINTS[1:]]
    flexion = np.stack([
        _unsigned_vector_angle(nonthumb_mcp_rays[:, i], proximal_phalanges[:, i])
        for i in range(4)
    ], axis=1)

    # Fingertip pairwise distances, normalized by palm length.
    tip_dist = []
    for i in range(5):
        for j in range(i + 1, 5):
            tip_dist.append(np.linalg.norm(hand[:, FINGERTIP_POINTS[i]]
                                           - hand[:, FINGERTIP_POINTS[j]], axis=1)
                            / palm_length)
    tip_dist = np.stack(tip_dist, axis=1)

    # Abduction uses adjacent full-finger directions from the root toward
    # the fingertip (thumb is ordered 4 -> 2 as requested).
    base_rays = np.stack([
        hand[:, 2] - hand[:, 4],   # thumb: 4 -> 2
        hand[:, 8] - hand[:, 5],   # index: 5 -> 8
        hand[:, 12] - hand[:, 9],  # middle: 9 -> 12
        hand[:, 16] - hand[:, 13], # ring: 13 -> 16
        hand[:, 20] - hand[:, 17], # pinky: 17 -> 20
    ], axis=1)
    abduction = np.stack([
        _unsigned_vector_angle(base_rays[:, i], base_rays[:, i + 1])
        for i in range(4)
    ], axis=1)
    return np.concatenate([curl, flexion, tip_dist, abduction], axis=1)


def build_hand_geometry32(hand, palm_start=5):
    """Return 26 geometry features plus three normalized direction vectors."""
    hand = np.asarray(hand, dtype=np.float32)
    geometry = build_hand_geometry26(hand)
    vectors = np.stack([
        hand[:, 9] - hand[:, 0],    # wrist -> middle MCP
        hand[:, 12] - hand[:, 9],   # middle MCP -> middle fingertip
        hand[:, 17] - hand[:, palm_start],  # index MCP -> pinky MCP by default
    ], axis=1)
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True).clip(1e-6)
    return np.concatenate([geometry, vectors.reshape(len(hand), 6)], axis=1)

ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIM = len(FEATURE_NAMES_32)


def iter_features(names, skeleton_dir, stride, with_metadata=False, palm_start=5):
    """Yield left/right 32-D hand features, optionally with source metadata."""
    for name in names:
        try:
            x = np.load(skeleton_dir / Path(name).name, mmap_mode="r", allow_pickle=False)
            xy = np.asarray(x[::stride, 0], dtype=np.float32)
            if xy.shape[1:] != (128, 2) or not np.isfinite(xy).all():
                continue
            left = build_hand_geometry32(xy[:, 86:107], palm_start)
            right = build_hand_geometry32(xy[:, 107:128], palm_start)
            if np.isfinite(left).all() and np.isfinite(right).all():
                if with_metadata:
                    yield left, right, Path(name).name, np.arange(0, len(x), stride)
                else:
                    yield left, right
        except Exception:
            continue


def stats(names, root, stride, palm_start=5):
    sums = [np.zeros(FEATURE_DIM, np.float64) for _ in range(2)]
    squares = [np.zeros(FEATURE_DIM, np.float64) for _ in range(2)]
    counts = [0, 0]
    for video_idx, (left, right) in enumerate(iter_features(names, root, stride, palm_start=palm_start), 1):
        for side, x in enumerate((left, right)):
            sums[side] += x.sum(0, dtype=np.float64)
            squares[side] += np.square(x, dtype=np.float64).sum(0)
            counts[side] += len(x)
        if video_idx % 1000 == 0:
            print(f"phase=stats videos={video_idx}/{len(names)} samples={counts}", flush=True)
    mean = [sums[i] / counts[i] for i in range(2)]
    std = [np.sqrt(np.maximum(squares[i] / counts[i] - mean[i] ** 2, 1e-8))
           for i in range(2)]
    return mean, std, counts


def fit_models(names, root, stride, mean, std, k, batch_rows, keep=None, phase="fit",
               rejected_manifest=None, palm_start=5):
    models = [MiniBatchKMeans(n_clusters=k, batch_size=batch_rows,
                              n_init=3, random_state=42 + i)
              for i in range(2)]
    buffers, counts = [[], []], [0, 0]
    rejected_handle = rejected_manifest.open("w") if rejected_manifest else None
    for video_idx, item in enumerate(
            iter_features(names, root, stride, with_metadata=rejected_handle is not None,
                          palm_start=palm_start), 1):
        if rejected_handle is not None:
            left, right, video_name, frame_ids = item
        else:
            left, right = item
        for side, x in enumerate((left, right)):
            x = (x - mean[side]) / std[side]
            if keep is not None:
                accepted = keep(side, x)
                if rejected_handle is not None:
                    for frame_id in frame_ids[~accepted]:
                        rejected_handle.write(json.dumps({
                            "skeleton": video_name, "frame": int(frame_id),
                            "side": "left" if side == 0 else "right",
                        }) + "\n")
                x = x[accepted]
            if not len(x):
                continue
            buffers[side].append(x)
            counts[side] += len(x)
            if counts[side] >= batch_rows:
                batch = np.concatenate(buffers[side], 0)
                models[side].partial_fit(batch[:batch_rows])
                rem = batch[batch_rows:]
                buffers[side] = [rem] if len(rem) else []
                counts[side] = len(rem)
        if video_idx % 1000 == 0:
            print(f"phase={phase} videos={video_idx}/{len(names)} buffered={counts}", flush=True)
    for side in range(2):
        if counts[side]:
            models[side].partial_fit(np.concatenate(buffers[side], 0))
    if rejected_handle is not None:
        rejected_handle.close()
    return models


def evaluate(model_path, videos=3000, samples_per_hand=20000, seed=20261120):
    """Print clustering metrics from a uniform reservoir sample per hand."""
    with Path(model_path).open("rb") as handle:
        pack = pickle.load(handle)
    names = json.loads((ROOT / "sign_align/normal_skeleton.json").read_text())["normal_files"]
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(names), size=min(videos, len(names)), replace=False)
    reservoir_x = [np.empty((samples_per_hand, pack["feature_dim"]), np.float32) for _ in range(2)]
    reservoir_y = [np.empty(samples_per_hand, np.int32) for _ in range(2)]
    seen = [0, 0]
    skeleton_dir = ROOT / "preprocessed_bc/sign_skeleton"
    for n, index in enumerate(selected, 1):
        try:
            arr = np.load(skeleton_dir / Path(names[int(index)]).name, mmap_mode="r", allow_pickle=False)
            xy = np.asarray(arr[:, 0], dtype=np.float32)
            if xy.shape[1:] != (128, 2) or not np.isfinite(xy).all():
                continue
            for side, part in enumerate((slice(86, 107), slice(107, 128))):
                features = build_hand_geometry32(xy[:, part], pack.get("palm_start", 2))
                z = (features - pack["mean"][side]) / pack["std"][side]
                labels = pack["models"][side].predict(z)
                distance = np.linalg.norm(z - pack["models"][side].cluster_centers_[labels], axis=1)
                for row, label in zip(z[distance <= pack["distance_thresholds"][side]],
                                      labels[distance <= pack["distance_thresholds"][side]]):
                    seen[side] += 1
                    if seen[side] <= samples_per_hand:
                        reservoir_x[side][seen[side] - 1] = row
                        reservoir_y[side][seen[side] - 1] = label
                    else:
                        position = int(rng.integers(seen[side]))
                        if position < samples_per_hand:
                            reservoir_x[side][position] = row
                            reservoir_y[side][position] = label
        except Exception:
            continue
        if n % 500 == 0:
            print(f"phase=evaluate videos={n}/{len(selected)}", flush=True)
    for side, tag in enumerate(("left", "right")):
        count = min(seen[side], samples_per_hand)
        x, labels = reservoir_x[side][:count], reservoir_y[side][:count]
        clusters = np.bincount(labels, minlength=pack["k"])
        probabilities = clusters[clusters > 0] / clusters.sum()
        distance = np.linalg.norm(x - pack["models"][side].cluster_centers_[labels], axis=1)
        print(json.dumps({
            "side": tag, "samples": count,
            "occupied_clusters": int((clusters > 0).sum()),
            "silhouette": float(silhouette_score(x, labels)),
            "davies_bouldin": float(davies_bouldin_score(x, labels)),
            "cluster_perplexity": float(np.exp(-(probabilities * np.log(probabilities)).sum())),
            "largest_cluster_fraction": float(clusters.max() / clusters.sum()),
            "quantization_error_mean": float(distance.mean()),
            "quantization_error_median": float(np.median(distance)),
            "quantization_error_p95": float(np.quantile(distance, .95)),
            "source_videos_sampled": len(selected),
        }), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-videos", type=int, default=0)
    p.add_argument("--sample-every", type=int, default=1)
    p.add_argument("--batch-rows", type=int, default=8192)
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--outlier-quantile", type=float, default=0.995)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--palm-start", type=int, choices=(2, 5), default=5,
                   help="point used as the start of the direction toward pinky MCP 17")
    p.add_argument("--evaluate", action="store_true",
                   help="evaluate an existing --out checkpoint instead of fitting")
    p.add_argument("--eval-videos", type=int, default=3000)
    p.add_argument("--eval-samples", type=int, default=20000)
    a = p.parse_args()
    if a.evaluate:
        evaluate(a.out, a.eval_videos, a.eval_samples)
        return
    names = json.loads((ROOT / "sign_align/normal_skeleton.json").read_text())["normal_files"]
    if a.max_videos:
        names = names[:a.max_videos]
    root = ROOT / "preprocessed_bc/sign_skeleton"
    print(json.dumps({"phase": "start", "videos": len(names), "feature_dim": FEATURE_DIM,
                      "k": a.k, "sample_every": a.sample_every, "out": str(a.out)}), flush=True)
    mean, std, counts = stats(names, root, a.sample_every, a.palm_start)
    print(json.dumps({"phase": "stats_done", "samples": counts}), flush=True)
    first = fit_models(names, root, a.sample_every, mean, std, a.k, a.batch_rows,
                       phase="first_fit", palm_start=a.palm_start)
    print("phase=first_fit_done", flush=True)

    distances = [[], []]
    for video_idx, (left, right) in enumerate(iter_features(names, root, a.sample_every,
                                                              palm_start=a.palm_start), 1):
        for side, x in enumerate((left, right)):
            z = (x - mean[side]) / std[side]
            d = np.sqrt(((z - first[side].cluster_centers_[first[side].predict(z)]) ** 2).sum(1))
            distances[side].append(d)
        if video_idx % 1000 == 0:
            print(f"phase=distance videos={video_idx}/{len(names)}", flush=True)
    thresholds = [float(np.quantile(np.concatenate(d), a.outlier_quantile))
                  for d in distances]

    def keep(side, z):
        model = first[side]
        d = np.sqrt(((z - model.cluster_centers_[model.predict(z)]) ** 2).sum(1))
        return d <= thresholds[side]

    print(json.dumps({"phase": "thresholds", "distance_thresholds": thresholds}), flush=True)
    rejected_manifest = a.out.with_suffix(".outliers.jsonl")
    second = fit_models(names, root, a.sample_every, mean, std, a.k, a.batch_rows, keep,
                        phase="refit", rejected_manifest=rejected_manifest,
                        palm_start=a.palm_start)
    payload = {"mean": mean, "std": std, "models": second,
               "samples_before": counts, "k": a.k,
               "sample_every": a.sample_every, "feature_dim": FEATURE_DIM,
               "features": list(FEATURE_NAMES_32) if a.palm_start == 5 else
                           list(FEATURE_NAMES_32[:-2]) + ["thumb_mcp_to_pinky_mcp_direction_x",
                                                          "thumb_mcp_to_pinky_mcp_direction_y"],
               "palm_start": a.palm_start,
               "outlier_quantile": a.outlier_quantile,
               "distance_thresholds": thresholds,
               "outlier_manifest": str(rejected_manifest)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("wb") as f:
        pickle.dump(payload, f)
    print(json.dumps({"videos": len(names), "samples_before": counts,
                      "distance_thresholds": thresholds, "outlier_manifest": str(rejected_manifest),
                      "saved": str(a.out)}), flush=True)


if __name__ == "__main__":
    main()
