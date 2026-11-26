import os
import json
import random
import sys
import threading
import time
from pathlib import Path
from torch.utils.data import Dataset, IterableDataset, get_worker_info
import torch
import cv2
import numpy as np
from label_norm import row_text, strip_caption_artifact

cv2.setNumThreads(0)



class VideoTextDataset(Dataset):
    def __init__(self, rows, max_frames, augment=False, target_fps=25.0):
        self.rows, self.max_frames, self.augment = rows, max_frames, augment
        self.target_fps = float(target_fps)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        start = row.get("effective_start_frame")
        end = row.get("effective_end_frame")
        fps = float(row.get("effective_fps", self.target_fps))
        if start is not None and end is not None:
            start_25 = int(round(float(start) * self.target_fps / fps))
            end_25 = int(round(float(end) * self.target_fps / fps)) - 1
            frames = decode(row["video_filename"], self.max_frames,
                            target_fps=self.target_fps, frame_start=start_25,
                            frame_end=max(start_25, end_25), frame_fps=self.target_fps)
        else:
            frames = decode(row["video_filename"], self.max_frames,
                            target_fps=self.target_fps)
        if len(frames) < 1:
            return None
        stretch = "preprocessed_bc/sign_window/" in row["video_filename"]
        aug = sample_aug(np.random) if self.augment else None
        return torch.from_numpy(prep_clip(frames, aug=aug, crop=224, stretch=stretch)), index


def collate_video_text(batch):
    """Pad a video batch while retaining invalid samples for distributed skips."""
    good = [item for item in batch if item is not None]
    time = max(16, max((item[0].shape[0] for item in good), default=16))
    frames = torch.zeros(len(batch), time, 3, 224, 224)
    lengths = torch.full((len(batch),), 16, dtype=torch.long)
    valid, indices = torch.zeros(len(batch), dtype=torch.bool), []
    fallback = good[0][1] if good else 0
    for pos, item in enumerate(batch):
        if item is None:
            indices.append(fallback)
            continue
        images, index = item
        frames[pos, :len(images)] = images
        lengths[pos], valid[pos] = len(images), True
        indices.append(index)
    return frames, lengths, indices, valid


def text_inputs(tokenizer, rows, indices, device, max_length):
    encoded = tokenizer([row_text(rows[i]) for i in indices], padding=True,
                        add_special_tokens=True, return_tensors="pt")
    if encoded["input_ids"].shape[1] > max_length:
        raise ValueError("Text exceeds --max-text-length")
    return encoded["input_ids"].to(device), encoded["attention_mask"].to(device)


def split_sentence_rows(rows, ratio, seed):
    fixed = [row.get("split") for row in rows]
    if fixed and all(value in {"train", "val"} for value in fixed):
        return ([row for row in rows if row["split"] == "train"],
                [row for row in rows if row["split"] == "val"])
    rng, by_video = random.Random(seed), {}
    for index, row in enumerate(rows):
        by_video.setdefault(row["video_filename"], []).append(index)
    videos = list(by_video)
    rng.shuffle(videos)
    n_val = max(1, round(len(videos) * ratio)) if len(videos) > 1 else 0
    held_out = {index for video in videos[:n_val] for index in by_video[video]}
    return ([row for i, row in enumerate(rows) if i not in held_out],
            [row for i, row in enumerate(rows) if i in held_out])

SAMPLE_BUDGET_S = float(os.environ.get("SIGN_SAMPLE_BUDGET", "5"))

CONTINUOUS_BODY_KEEP = np.array(
    [1, 2, 3, 4, 5, 6, 7],
    dtype=np.int64,
)

CONTINUOUS_HAND_KEEP = np.arange(
    86,
    128,
    dtype=np.int64,
)

CONTINUOUS_KEEP_49 = np.concatenate(
    [
        CONTINUOUS_BODY_KEEP,
        CONTINUOUS_HAND_KEEP,
    ]
)


GLOSS_KEEP_49 = np.concatenate(
    [np.arange(7, dtype=np.int64), np.arange(9, 51, dtype=np.int64)]
)
FACE_FILTER_JSON = Path(
    "/mnt/users_home/cpii.local/yliu/sign_align/video_sentence_face_filter.json"
)
INVALID_SKELETON_JSON = Path(
    "/mnt/users_home/cpii.local/yliu/sign_align/sign_skeleton_invalid.json"
)

NORMAL_SKELETON_JSON = Path(
    "/mnt/users_home/cpii.local/yliu/sign_align/normal_skeleton.json"
)

VIDEO_DIR = "/mnt/users_home/cpii.local/yliu/preprocessed_bc/sign_window"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = os.environ.get("SIGN_FRAME_CACHE", "none")
CACHE_SIDE = int(os.environ.get("SIGN_CACHE_SIDE", "0"))
CACHE_Q = int(os.environ.get("SIGN_CACHE_Q", "95"))

def _open_with_timeout(path, timeout):
    box = {}
    lock = threading.Lock()

    def work():
        cap = cv2.VideoCapture(path)
        with lock:
            if box.get("taken"):
                cap.release()
            else:
                box["cap"] = cap

    threading.Thread(target=work, daemon=True).start()
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        with lock:
            if "cap" in box:
                return box.pop("cap")
        time.sleep(0.02)
    with lock:
        if "cap" in box:
            return box.pop("cap")
        box["taken"] = True
    return None


def decode(video_filename, max_frames, target_fps=None,
           frame_start=None, frame_end=None, frame_fps=None):

    t0 = time.time()
    path = Path(video_filename)
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        path = candidate if candidate.exists() else Path(VIDEO_DIR) / path
    cap = _open_with_timeout(str(path), SAMPLE_BUDGET_S)
    fs = []
    if cap is not None and cap.isOpened():
        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        source_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_start is not None:
            interval_fps = float(frame_fps or target_fps or 25.0)
            if source_fps <= 0:
                source_fps = interval_fps
            first = max(0, int(frame_start))
            last = int(frame_end) if frame_end is not None else first
            if source_fps > interval_fps:
                target_indices = np.rint(
                    np.arange(first, last + 1, dtype=np.float64)
                    * source_fps / interval_fps
                ).astype(np.int64)[:max_frames]
                source_index = int(target_indices[0]) if len(target_indices) else 0
                last_index = int(target_indices[-1]) if len(target_indices) else -1
                cap.set(cv2.CAP_PROP_POS_FRAMES, source_index)
                target_position = 0
                while len(fs) < max_frames and source_index <= last_index:
                    if time.time() - t0 > SAMPLE_BUDGET_S:
                        break
                    ok, f = cap.read()
                    if not ok:
                        break
                    while (target_position < len(target_indices)
                           and target_indices[target_position] == source_index
                           and len(fs) < max_frames):
                        fs.append(f.copy())
                        target_position += 1
                    source_index += 1
            else:
                source_start = max(0, int(np.ceil(first * source_fps / interval_fps - 1e-9)))
                source_end = int(np.ceil((last + 1) * source_fps / interval_fps - 1e-9))
                if source_count > 0:
                    source_end = min(source_end, source_count)
                cap.set(cv2.CAP_PROP_POS_FRAMES, source_start)
                source_index = source_start
                while len(fs) < max_frames and source_index < source_end:
                    if time.time() - t0 > SAMPLE_BUDGET_S:
                        break
                    ok, f = cap.read()
                    if not ok:
                        break
                    fs.append(f)
                    source_index += 1
        else:
            if target_fps and source_fps > float(target_fps) and source_count > 0:
                target_count = min(
                    max_frames,
                    int(np.ceil(source_count * float(target_fps) / source_fps)),
                )
                target_indices = np.rint(
                    np.arange(target_count, dtype=np.float64)
                    * source_fps / float(target_fps)
                ).astype(np.int64)
                target_indices = np.minimum(target_indices, source_count - 1)
                source_index = int(target_indices[0]) if len(target_indices) else 0
                last_index = int(target_indices[-1]) if len(target_indices) else -1
                cap.set(cv2.CAP_PROP_POS_FRAMES, source_index)
                target_position = 0
                while len(fs) < max_frames and source_index <= last_index:
                    if time.time() - t0 > SAMPLE_BUDGET_S:
                        break
                    ok, f = cap.read()
                    if not ok:
                        break
                    while (target_position < len(target_indices)
                           and target_indices[target_position] == source_index
                           and len(fs) < max_frames):
                        fs.append(f.copy())
                        target_position += 1
                    source_index += 1
            else:
                # Keep native frames when the source is at or below target FPS.
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                while len(fs) < max_frames:
                    if time.time() - t0 > SAMPLE_BUDGET_S:
                        break
                    ok, f = cap.read()
                    if not ok:
                        break
                    fs.append(f)
    if cap is not None:
        cap.release()
    dt = time.time() - t0
    if dt > SAMPLE_BUDGET_S or len(fs) < 8:
        fps_msg = f" target_fps={target_fps}" if target_fps else ""
        print(f"[SLOW VIDEO] pid={os.getpid()} {dt:.2f}s frames={len(fs)}{fps_msg} "
              f"{video_filename}", file=sys.stderr, flush=True)
    return np.stack(fs) if fs else np.zeros((0, 1, 1, 3), np.uint8)

IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_RGB = np.round(MEAN * 255).astype(np.uint8)


def sample_aug(rng, crop=IMG_SIZE, deg=5.0, p_rot=0.3,
               s=1.0, p_color=0.3, p_gray=0.2, hflip=False):
    color = rng.random() < p_color
    jit = lambda f: float(rng.uniform(1 - f * s, 1 + f * s)) if color else 1.0
    return {
        "angle": float(rng.uniform(-deg, deg)) if rng.random() < p_rot else 0.0,
        "bri": jit(0.8),
        "con": jit(0.8),
        "sat": jit(0.8),
        "hue": float(rng.uniform(-0.2 * s, 0.2 * s)) if color else 0.0,
        "gray": bool(rng.random() < p_gray),
    }


def center_square(img, factor=1.0):
    h, w = img.shape[:2]
    if h == w:
        return img
    s = min(h, w)
    side = s
    top, left = (h - side) // 2, (w - side) // 2
    return img[top:top + side, left:left + side]


def to_input(img, crop=IMG_SIZE, factor=1.0):
    img = center_square(img, factor)
    interp = cv2.INTER_AREA if img.shape[0] > crop else cv2.INTER_LINEAR
    return cv2.resize(img, (crop, crop), interpolation=interp)


def read_or_cache(seg_id, video_filename, max_frames, cache_dir=CACHE_DIR,
                  side=CACHE_SIDE, quality=CACHE_Q, min_frames=8):
    if not cache_dir or cache_dir.lower() == "none":
        return decode(video_filename, max_frames)
    path = os.path.join(cache_dir, f"{seg_id}.npz")
    if os.path.exists(path):
        with np.load(path) as d:
            return np.stack([cv2.imdecode(d[f"f{i}"], cv2.IMREAD_COLOR)
                             for i in range(int(d["n"]))])
    fs = decode(video_filename, max_frames)
    if len(fs) < min_frames:
        return fs
    enc = [cv2.imencode(".jpg", to_input(f, side) if side else f,
                        [int(cv2.IMWRITE_JPEG_QUALITY), quality])[1] for f in fs]
    os.makedirs(cache_dir, exist_ok=True)
    tmp = os.path.join(cache_dir, f".tmp_{os.getpid()}_{seg_id}.npz")
    np.savez(tmp, n=len(enc), **{f"f{i}": e for i, e in enumerate(enc)})
    os.replace(tmp, path)
    return np.stack([cv2.imdecode(e, cv2.IMREAD_COLOR) for e in enc])


def apply_aug(img, a, crop=IMG_SIZE):
    if a["angle"] != 0.0:
        h, w = img.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), a["angle"], 1.0)
        img = cv2.warpAffine(
            img, matrix, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=tuple(int(v) for v in PAD_RGB),
        )
    if a["hue"] != 0.0:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(np.int16)
                       + int(round(a["hue"] * 180))) % 180
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    x = img.astype(np.float32)
    if a["sat"] != 1.0:
        g = x.mean(axis=2, keepdims=True)
        x = g + (x - g) * a["sat"]
    if a["bri"] != 1.0:
        x = x * a["bri"]
    if a["con"] != 1.0:
        x = x.mean() + (x - x.mean()) * a["con"]
    if a["gray"]:
        x = np.repeat(x.mean(axis=2, keepdims=True), 3, axis=2)
    return np.clip(x, 0, 255)


def prep_clip(frames_bgr, aug=None, crop=IMG_SIZE, stretch=False):
    out = []
    for frame in frames_bgr:
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if stretch:
            interp = cv2.INTER_AREA if max(img.shape[:2]) > crop else cv2.INTER_LINEAR
            img = cv2.resize(img, (crop, crop), interpolation=interp)
        else:
            img = to_input(img, crop).astype(np.float32)
        if aug is not None:
            img = apply_aug(img, aug, crop)
        out.append((img / 255.0 - MEAN) / STD)
    return np.stack(out).transpose(0, 3, 1, 2)

def _sequence_metadata(path, target_fps):
    if path.suffix == ".npy":
        shape = np.load(path, mmap_mode="r").shape
        if shape[1:] != (1, 128, 2):
            raise ValueError(f"Expected [T,1,128,2], got {shape}: {path}")
        return shape[0], float(target_fps), 0, shape[0]

    with np.load(path) as data:
        shape = data["keypoints"].shape
        fps = float(data["fps"]) if "fps" in data else float(target_fps)
        # Use the latest confidence-and-in-frame interval when it is present.
        start = int(data["interval_start_frame"]) if "interval_start_frame" in data else 0
        end = int(data["interval_end_frame"]) if "interval_end_frame" in data else shape[0]

    if shape[1:] != (51, 2):
        raise ValueError(f"Expected source shape [T,51,2], got {shape}: {path}")
    return shape[0], fps, start, end


def _continuous_video_name(skeleton_path):
    return (
        "preprocessed_bc/sign_window/"
        + skeleton_path.name.replace("skeleton_", "video_", 1).replace(".npy", ".mp4")
    )



def _load_normal_skeletons():
    if not NORMAL_SKELETON_JSON.exists():
        return None
    with NORMAL_SKELETON_JSON.open(encoding="utf-8") as file:
        return set(json.load(file).get("normal_files", []))


def _select_files(files):
    face_excluded = _load_face_exclusions()
    normal_skeletons = _load_normal_skeletons()
    selected = []
    for path in map(Path, files):
        if path.suffix != ".npy":
            selected.append(path)
            continue
        video_name = _continuous_video_name(path)
        if video_name in face_excluded:
            continue
        if normal_skeletons is not None and path.name not in normal_skeletons:
            continue
        selected.append(path)
    return selected


def _get_frame_indices(path, target_fps):
    num_frames, fps, start, end = _sequence_metadata(path, target_fps)
    if fps > target_fps and fps > 0:
        count = int(np.ceil(num_frames * target_fps / fps))
        indices = np.ceil(
            np.arange(count, dtype=np.float64) * fps / target_fps
        ).astype(np.int64)
        indices = np.minimum(indices, num_frames - 1)
    else:
        indices = np.arange(num_frames, dtype=np.int64)
    return indices[(indices >= start) & (indices < end)]


def _load_keypoints(path, frame_ids):
    if path.suffix == ".npy":
        data = np.load(path, mmap_mode="r")
        keypoints = data[frame_ids, 0, :, :].astype(np.float32)
        keypoints = keypoints[:, CONTINUOUS_KEEP_49, :]
    else:
        with np.load(path) as data:
            keypoints = data["keypoints"][frame_ids].astype(np.float32)
            sizes = data["frame_sizes"][frame_ids].astype(np.float32)
        keypoints = keypoints[:, GLOSS_KEEP_49, :]
        widths, heights = sizes[:, 0], sizes[:, 1]
        sides = np.minimum(widths, heights)
        offsets = np.stack(
            [np.floor((widths - sides) / 2.0),
             np.floor((heights - sides) / 2.0)],
            axis=1,
        )
        keypoints = (
            keypoints * sizes[:, None, :] - offsets[:, None, :]
        ) / sides[:, None, None]

    if not np.isfinite(keypoints).all():
        raise ValueError(f"Non-finite skeleton coordinates: {path}")
    if keypoints.shape[1:] != (49, 2):
        raise ValueError(f"Unexpected skeleton shape {keypoints.shape}: {path}")
    return np.ascontiguousarray(keypoints)


class SkeletonDataset(Dataset):
    def __init__(self, data_dir=None, window_size=4, stride=4,
                 target_fps=25.0, files=None):
        if files is None:
            if data_dir is None:
                raise ValueError("Provide either data_dir or files")
            directories = data_dir if isinstance(data_dir, (list, tuple)) else [data_dir]
            files = sorted(
                path for directory in directories
                for path in list(Path(directory).glob("*.npz"))
                + list(Path(directory).glob("*.npy"))
            )
        self.files = _select_files(files)
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.target_fps = float(target_fps)
        self.frame_indices = {path: _get_frame_indices(path, target_fps) for path in self.files}
        self.samples = [
            (path, start)
            for path in self.files
            for start in range(
                0,
                len(self.frame_indices[path]) - self.window_size + 1,
                self.stride,
            )
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, start = self.samples[index]
        frame_ids = self.frame_indices[path][start:start + self.window_size]
        return torch.from_numpy(_load_keypoints(path, frame_ids))


class StreamingSkeletonDataset(IterableDataset):
    def __init__(self, files, window_size=4, stride=4, target_fps=25.0):
        super().__init__()
        self.files = _select_files(files)
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.target_fps = float(target_fps)

    def __iter__(self):
        worker = get_worker_info()
        files = self.files if worker is None else self.files[worker.id::worker.num_workers]
        for path in files:
            frame_ids = _get_frame_indices(path, self.target_fps)
            for start in range(
                0,
                len(frame_ids) - self.window_size + 1,
                self.stride,
            ):
                ids = frame_ids[start:start + self.window_size]
                yield torch.from_numpy(_load_keypoints(path, ids).copy())


def load_valid_sentence_rows(mapping_dir, normal_skeleton_path):
    """Load all sentence mappings whose skeleton appears in the whitelist."""
    mapping_dir = Path(mapping_dir)
    normal_data = json.loads(Path(normal_skeleton_path).read_text(encoding="utf-8"))
    valid_skeletons = {Path(name).name for name in normal_data["normal_files"]}
    rows, seen = [], set()
    counts = {"mapping_files": 0, "mapping_rows": 0, "invalid_skeleton": 0,
              "duplicate_skeleton": 0, "missing_subtitle": 0}
    paths = sorted(mapping_dir.glob("segment_mapping_*.json"))
    if not paths:
        raise FileNotFoundError(f"No segment_mapping_*.json files under {mapping_dir}")
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        counts["mapping_files"] += 1
        for row in payload.values():
            counts["mapping_rows"] += 1
            skeleton = Path(row.get("skeleton_filename", "")).name
            if skeleton not in valid_skeletons:
                counts["invalid_skeleton"] += 1
                continue
            if skeleton in seen:
                counts["duplicate_skeleton"] += 1
                continue
            subtitle = strip_caption_artifact(row.get("merged_subtitle", ""))
            if not subtitle or not row.get("video_filename"):
                counts["missing_subtitle"] += 1
                continue
            seen.add(skeleton)
            rows.append({
                "video_filename": f"preprocessed_bc/sign_window/{Path(row['video_filename']).name}",
                "subtitle": subtitle,
                "source": row.get("source_rel_dir") or row.get("subfile") or "sentence",
                "skeleton_filename": skeleton,
                "_manifest_index": len(rows),
            })
    return rows, counts


def sentence_token_metadata(rows, tokenizer, selected_tokens=()):
    """Return mBART token lengths and optional rows containing selected pieces."""
    selected_ids = {tokenizer.convert_tokens_to_ids(token) for token in selected_tokens}
    if tokenizer.unk_token_id in selected_ids:
        raise ValueError("A selected hard token is missing from the tokenizer vocabulary")
    lengths, selected = [], []
    for start in range(0, len(rows), 512):
        ids_batch = tokenizer([row_text(row) for row in rows[start:start + 512]],
                              add_special_tokens=True, padding=False,
                              truncation=False)["input_ids"]
        for offset, ids in enumerate(ids_batch):
            lengths.append(len(ids))
            if selected_ids.intersection(ids):
                selected.append(start + offset)
    return lengths, selected


def bucket_by_subtitle_length(rows, lengths, window_size):
    if len(rows) != len(lengths):
        raise ValueError("subtitle lengths must match training rows")
    order = []
    for start in range(0, len(rows), window_size):
        end = min(start + window_size, len(rows))
        order.extend(sorted(range(start, end), key=lambda i: (lengths[i], i)))
    return [rows[i] for i in order]
