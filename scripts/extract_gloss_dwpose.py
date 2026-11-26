#!/usr/bin/env python3
"""Extract DWPose body+hand keypoints for every video in gloss_only_manifest."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
DET_MODEL = ROOT / "pretrained/dwpose/yolox_l.onnx"
POSE_MODEL = ROOT / "pretrained/dwpose/dw-ll_ucoco_384.onnx"
MANIFEST = ROOT / "sign_align/gloss_only_manifest.jsonl"
BODY_KEEP = np.array([1, 2, 3, 4, 5, 6, 7, 8, 11], dtype=np.int64)
HAND_KEEP = np.arange(92, 134, dtype=np.int64)
KEEP = np.concatenate([BODY_KEEP, HAND_KEEP])


def _providers(force_cpu=False):
    if force_cpu:
        return ["CPUExecutionProvider"]
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _det_preprocess(img, size=(640, 640)):
    h, w = img.shape[:2]
    ratio = min(size[0] / h, size[1] / w)
    resized = cv2.resize(img, (int(w * ratio), int(h * ratio)))
    canvas = np.full((size[0], size[1], 3), 114, dtype=np.uint8)
    canvas[:resized.shape[0], :resized.shape[1]] = resized
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32), ratio


def _nms(boxes, scores, threshold=0.45):
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1 + 1) * np.maximum(0, y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        overlap = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-9)
        order = order[np.where(overlap <= threshold)[0] + 1]
    return keep


def detect_person(session, img):
    inp, ratio = _det_preprocess(img)
    out = session.run(None, {session.get_inputs()[0].name: inp})[0][0]
    strides = (8, 16, 32)
    grids, expanded = [], []
    for stride in strides:
        hsize = 640 // stride
        xv, yv = np.meshgrid(np.arange(hsize), np.arange(hsize))
        grids.append(np.stack((xv, yv), 2).reshape(1, -1, 2))
        expanded.append(np.full((1, hsize * hsize, 1), stride))
    grids, expanded = np.concatenate(grids, 1), np.concatenate(expanded, 1)
    pred = out.copy()
    pred[..., :2] = (pred[..., :2] + grids) * expanded
    pred[..., 2:4] = np.exp(pred[..., 2:4]) * expanded
    boxes = pred[:, :4]
    scores = pred[:, 4:5] * pred[:, 5:]
    cls = scores.argmax(1)
    conf = scores.max(1)
    valid = (conf > 0.1) & (cls == 0)
    boxes, conf = boxes[valid], conf[valid]
    if not len(boxes):
        return np.array([0, 0, img.shape[1], img.shape[0]], dtype=np.float32)
    xyxy = np.column_stack((boxes[:, 0] - boxes[:, 2] / 2,
                            boxes[:, 1] - boxes[:, 3] / 2,
                            boxes[:, 0] + boxes[:, 2] / 2,
                            boxes[:, 1] + boxes[:, 3] / 2)) / ratio
    keep = _nms(xyxy, conf)
    xyxy, conf = xyxy[keep], conf[keep]
    xyxy = xyxy[conf > 0.3]
    if not len(xyxy):
        return np.array([0, 0, img.shape[1], img.shape[0]], dtype=np.float32)
    # Gloss clips contain a single signer; choose the largest detected person.
    area = np.maximum(0, xyxy[:, 2] - xyxy[:, 0]) * np.maximum(0, xyxy[:, 3] - xyxy[:, 1])
    return xyxy[area.argmax()].astype(np.float32)


def _affine(center, scale, out_size):
    w, h = out_size
    scale = scale.astype(np.float32).copy()
    aspect = w / h
    if scale[0] > scale[1] * aspect:
        scale[1] = scale[0] / aspect
    else:
        scale[0] = scale[1] * aspect
    src_w = scale[0]
    src_dir = np.array([0, -src_w * 0.5], dtype=np.float32)
    dst_dir = np.array([0, -w * 0.5], dtype=np.float32)
    src = np.zeros((3, 2), dtype=np.float32)
    src[0], src[1] = center, center + src_dir
    d = src[0] - src[1]
    src[2] = src[0] + np.array([-d[1], d[0]])
    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0], dst[1] = [w * .5, h * .5], [w * .5, h * .5] + dst_dir
    d = dst[0] - dst[1]
    dst[2] = dst[0] + np.array([-d[1], d[0]])
    return cv2.getAffineTransform(src, dst), scale


def pose_one(session, img, bbox):
    h, w = session.get_inputs()[0].shape[2:]
    model_w, model_h = w, h
    x0, y0, x1, y1 = bbox
    center = np.array([(x0 + x1) * .5, (y0 + y1) * .5], dtype=np.float32)
    scale = np.array([x1 - x0, y1 - y0], dtype=np.float32) * 1.25
    matrix, scale = _affine(center, scale, (model_w, model_h))
    crop = cv2.warpAffine(img, matrix, (model_w, model_h), flags=cv2.INTER_LINEAR)
    crop = (crop.astype(np.float32) - np.array([123.675, 116.28, 103.53], dtype=np.float32))
    crop /= np.array([58.395, 57.12, 57.375], dtype=np.float32)
    inp = np.ascontiguousarray(crop.transpose(2, 0, 1)[None])
    outputs = session.run(None, {session.get_inputs()[0].name: inp})
    simcc_x, simcc_y = outputs[0], outputs[1]
    k = simcc_x.shape[1]
    xx = np.argmax(simcc_x.reshape(k, -1), axis=1)
    yy = np.argmax(simcc_y.reshape(k, -1), axis=1)
    sx = np.max(simcc_x.reshape(k, -1), axis=1)
    sy = np.max(simcc_y.reshape(k, -1), axis=1)
    conf = np.minimum(sx, sy)
    points = np.stack([xx, yy], axis=-1).astype(np.float32) / 2.0
    points = points / np.array([model_w, model_h]) * scale + center - scale / 2

    # Match the official DWPose OpenPose-compatible body ordering (neck inserted at 17).
    body = np.insert(points, 17, (points[5] + points[6]) / 2, axis=0)
    body_conf = np.insert(conf, 17, min(conf[5], conf[6]))
    mmpose_idx = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]
    openpose_idx = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]
    body[openpose_idx] = body[mmpose_idx]
    body_conf[openpose_idx] = body_conf[mmpose_idx]
    # DWPose wholebody order: body(18), feet(6), face(68), hands(42).
    whole = np.concatenate([body, points[17:]], axis=0)
    whole_conf = np.concatenate([body_conf, conf[17:]], axis=0)
    return whole[KEEP], whole_conf[KEEP]


def resolve_video(name):
    path = Path(name)
    return path if path.is_absolute() else ROOT / path


def extract_video(path, det_session, pose_session):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    points, scores, sizes = [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        bbox = detect_person(det_session, frame)
        xy, conf = pose_one(pose_session, frame, bbox)
        xy /= np.array([w, h], dtype=np.float32)
        points.append(xy.astype(np.float32))
        scores.append(conf.astype(np.float32))
        sizes.append((w, h))
    cap.release()
    if not points:
        raise RuntimeError("video decoded zero frames")
    return (np.stack(points), np.stack(scores), np.asarray(sizes, dtype=np.int32), fps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=ROOT / "preprocessed_bc/gloss_dwpose_51")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--limit", type=int, default=0,
                        help="process only the first N manifest rows (0 means all)")
    parser.add_argument("--cpu", action="store_true",
                        help="use CPUExecutionProvider when CUDA/cuDNN is unavailable")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    output_manifest = args.output / "manifest.jsonl"
    rows = [json.loads(line) for line in args.manifest.open(encoding="utf-8") if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    providers = _providers(args.cpu)
    print(f"videos={len(rows)} providers={providers} output={args.output}", flush=True)
    det = ort.InferenceSession(str(DET_MODEL), providers=providers)
    pose = ort.InferenceSession(str(POSE_MODEL), providers=providers)
    done, failed = 0, 0
    recorded = set()
    if output_manifest.exists():
        with output_manifest.open(encoding="utf-8") as existing:
            for line in existing:
                if not line.strip():
                    continue
                old = json.loads(line)
                if old.get("status") == "ok" and old.get("output_file"):
                    recorded.add(Path(old["output_file"]).stem)
    with output_manifest.open("a", encoding="utf-8") as mf:
        for i, row in enumerate(rows):
            out_path = args.output / f"{i:06d}.npz"
            if out_path.exists():
                try:
                    with np.load(out_path) as saved:
                        xy, conf, sizes = (saved["keypoints"], saved["scores"],
                                           saved["frame_sizes"])
                        fps = float(saved["fps"])
                        if xy.ndim != 3 or xy.shape[1:] != (51, 2):
                            raise ValueError("invalid keypoint array shape")
                        if conf.shape != xy.shape[:2] or sizes.shape != (len(xy), 2):
                            raise ValueError("invalid metadata array shape")
                    done += 1
                    if out_path.stem not in recorded:
                        recovered = dict(row)
                        recovered.update(output_file=out_path.name,
                                         frames=int(len(xy)),
                                         width=int(sizes[0, 0]),
                                         height=int(sizes[0, 1]), fps=fps,
                                         status="ok")
                        mf.write(json.dumps(recovered, ensure_ascii=False) + "\n")
                        mf.flush()
                        recorded.add(out_path.stem)
                    continue
                except Exception:
                    out_path.unlink()
            record = dict(row)
            start = time.time()
            try:
                video_path = resolve_video(row["video_filename"])
                xy, conf, sizes, fps = extract_video(video_path, det, pose)
                tmp_path = args.output / f".{i:06d}.tmp.npz"
                tmp_path.unlink(missing_ok=True)
                np.savez_compressed(tmp_path, keypoints=xy, scores=conf,
                                    frame_sizes=sizes, fps=np.float32(fps),
                                    joint_indices=KEEP)
                os.replace(tmp_path, out_path)
                record.update(output_file=out_path.name, frames=int(len(xy)),
                              width=int(sizes[0, 0]), height=int(sizes[0, 1]),
                              fps=fps, status="ok")
                done += 1
            except Exception as exc:
                record.update(status="error", error=repr(exc))
                failed += 1
            mf.write(json.dumps(record, ensure_ascii=False) + "\n")
            mf.flush()
            if (i + 1) % args.log_every == 0 or i + 1 == len(rows):
                print(f"videos={i+1}/{len(rows)} done={done} failed={failed} "
                      f"last={row['video_filename']} seconds={time.time()-start:.1f}", flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    main()
