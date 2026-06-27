import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .evidence_adapter import add_hierarchical_evidence_fields, load_dataset_evidence


MODALITY_FOLDERS = {
    "daic_audio_covarep": "audio_covarep",
    "daic_audio_formant": "audio_formant",
    "daic_audio_mfcc": "audio_mfcc",
    "daic_audio_egemaps": "audio_egemaps",
    "daic_facial_3d_landmarks": "facial_3d_landmarks",
    "daic_facial_aus": "facial_aus",
    "daic_facial_hog": "facial_hog",
    "daic_gaze": "gaze",
    "daic_head_pose": "head_pose",
    "daic_text": "text",
}


def _env_value(args, key, default=None):
    environment = getattr(args, "environment", {}) or {}
    if hasattr(environment, key):
        return getattr(environment, key)
    if isinstance(environment, dict):
        return environment.get(key, default)
    return default


def _data_root(args):
    root = _env_value(args, "daic-woz") or _env_value(args, "daic_woz")
    if root is None:
        root = Path("data") / "DAIC-WOZ"
    return Path(root)


def _num_workers(args):
    value = _env_value(args, "num_workers", 0)
    extra_args = _env_value(args, "extra_args")
    if isinstance(extra_args, dict):
        value = extra_args.get("num_workers", value)
    elif hasattr(extra_args, "num_workers"):
        value = extra_args.num_workers
    return 0 if getattr(args, "debug", 0) else int(value)


def _is_audio(modality_name):
    return "_audio_" in modality_name


def _target_length(args, modality_name):
    if modality_name == "daic_text":
        return int(args.model_args.latent_dim)
    fps = 100 if _is_audio(modality_name) else 30
    return fps * int(args.seconds_per_window)


def _pad_or_trim(array, length, input_dim):
    array = np.asarray(array, dtype=np.float32).reshape(-1, input_dim)
    output = np.zeros((length, input_dim), dtype=np.float32)
    mask = np.zeros((length,), dtype=np.float32)
    used = min(length, array.shape[0])
    if used:
        output[:used] = array[:used]
        mask[:used] = 1.0
    return output, mask


def _read_labels(root, kind):
    candidates = []
    for path in root.rglob("*.csv"):
        lower_name = path.name.lower()
        if kind == "train" and "train" not in lower_name:
            continue
        if kind in {"validation", "val", "dev"} and not any(k in lower_name for k in ("dev", "val")):
            continue
        if kind == "test" and "test" not in lower_name:
            continue
        candidates.append(path)

    labels = {}
    for path in sorted(candidates):
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                continue

            id_key = next((k for k in reader.fieldnames if k.lower() in {
                "participant_id", "participant", "participantid", "id"
            }), None)
            label_key = next((k for k in reader.fieldnames if k.lower() in {
                "phq8_score", "phq_score", "score", "label", "phq-8_score"
            }), None)
            if id_key is None or label_key is None:
                continue

            for row in reader:
                participant = str(row[id_key]).strip()
                if not participant:
                    continue
                try:
                    label = int(float(row[label_key]))
                except (TypeError, ValueError):
                    continue
                labels[participant] = label
                labels[f"{participant}_P"] = label
    return labels


class DaicWozDataset(Dataset):
    def __init__(self, args, kind="train"):
        self.args = args
        self.kind = "validation" if kind == "val" else kind
        self.root = _data_root(args)
        self.data_dir = self.root / "data"
        self.evidence_map = load_dataset_evidence(args)
        self.modalities = list(args.modalities)

        self.items = self._discover_items()

        if not self.items:
            raise FileNotFoundError(
                "No DAIC-WOZ samples were found. Expected preprocessed files under "
                f"{self.data_dir}. Put the DAIC-WOZ data/features there before running a real experiment."
            )

    @classmethod
    def train_dataloader(cls, args, annotations=None):
        dataset = cls(args=args, kind="train")
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=_num_workers(args),
            pin_memory=torch.cuda.is_available(),
        )

    @classmethod
    def val_dataloader(cls, args, annotations=None, kind="validation"):
        dataset = cls(args=args, kind=kind)
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=True,
            num_workers=_num_workers(args),
            pin_memory=torch.cuda.is_available(),
        )

    def _discover_items(self):
        labels = _read_labels(self.root, self.kind)
        if not self.data_dir.exists():
            return []

        items = []
        for session_dir in sorted(path for path in self.data_dir.iterdir() if path.is_dir()):
            label = labels.get(session_dir.name) or labels.get(session_dir.name.split("_")[0])
            if label is None:
                continue
            max_windows = self._count_windows(session_dir)
            for window in range(max_windows):
                items.append({"video_id": session_dir.name, "label": label, "window": window})
        return items

    def _count_windows(self, session_dir):
        counts = []
        for modality in self.modalities:
            folder = session_dir / MODALITY_FOLDERS.get(modality.name, modality.name)
            counts.append(len(list(folder.glob("*.npz"))) if folder.is_dir() else 1)
        count = max(counts) if counts else 1
        return count

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        return self.get_batch(item["video_id"], item["window"], item["label"])

    def get_batch(self, video_id, window_offset=0, label=None):
        item = next((entry for entry in self.items if entry["video_id"] == video_id), None)
        if label is None:
            label = item["label"] if item is not None else 0

        session_dir = self.data_dir / video_id
        total_windows = self._count_windows(session_dir)

        window_offset = int(window_offset)
        sample = {
            "video_id": video_id,
            "labels": np.array(label, dtype=np.int64),
            "audio_frame_rate": np.array(100.0, dtype=np.float32),
            "video_frame_rate": np.array(30.0, dtype=np.float32),
            "next_window_offset": np.array(min(window_offset + 1, total_windows - 1), dtype=np.int64),
            "total_windows": np.array(total_windows, dtype=np.int64),
            "is_last": np.array(1 if window_offset >= total_windows - 1 else 0, dtype=np.int64),
            "differences": np.array(1, dtype=np.int64),
            "satisfy_presence_thr": np.array(1, dtype=np.int64),
        }

        for modality in self.modalities:
            data, mask = self._load_modality(video_id, modality, window_offset)
            sample[f"modality:{modality.name}:data"] = data[np.newaxis, ...]
            sample[f"modality:{modality.name}:mask"] = mask[np.newaxis, ...]

        add_hierarchical_evidence_fields(sample, video_id, self._sample_text(video_id), label, self.evidence_map, has_audio=True, has_visual=True)
        return sample

    def _sample_text(self, video_id):
        session_dir = self.data_dir / video_id
        candidates = [
            session_dir / "text" / f"{video_id}.txt",
            session_dir / "text" / f"{video_id}_TRANSCRIPT.txt",
            session_dir / f"{video_id}_TRANSCRIPT.csv",
            session_dir / "transcript.txt",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate.read_text(encoding="utf-8", errors="ignore")
        files = sorted(session_dir.rglob("*.txt"))
        return files[0].read_text(encoding="utf-8", errors="ignore") if files else ""

    def _load_modality(self, video_id, modality, window_offset):
        length = _target_length(self.args, modality.name)
        input_dim = int(modality.input_dim)

        session_dir = self.data_dir / video_id
        folder = session_dir / MODALITY_FOLDERS.get(modality.name, modality.name)
        files = sorted(folder.glob("*.npz")) if folder.is_dir() else []

        if files:
            path = files[min(int(window_offset), len(files) - 1)]
        else:
            path = session_dir / f"{MODALITY_FOLDERS.get(modality.name, modality.name)}.npz"

        if not path.exists():
            raise FileNotFoundError(f"Missing DAIC-WOZ modality file: {path}")

        with np.load(path) as npz:
            array = npz["data"]
        return _pad_or_trim(array, length, input_dim)


class DaicWozEvaluationDataset(DaicWozDataset):
    def _discover_items(self):
        labels = _read_labels(self.root, self.kind)
        if not self.data_dir.exists():
            return []

        items = []
        for session_dir in sorted(path for path in self.data_dir.iterdir() if path.is_dir()):
            label = labels.get(session_dir.name) or labels.get(session_dir.name.split("_")[0])
            if label is None:
                continue
            items.append({"video_id": session_dir.name, "label": label, "window": 0})
        return items
