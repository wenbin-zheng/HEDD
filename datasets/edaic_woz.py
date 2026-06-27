import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .evidence_adapter import add_hierarchical_evidence_fields, feature_from_text, load_dataset_evidence


MODALITY_FOLDERS = {
    "edaic_audio_mfcc": "audio_mfcc",
    "edaic_audio_egemaps": "audio_egemaps",
    "edaic_video_cnn_resnet": "video_cnn_resnet",
    "edaic_video_pose_gaze_aus": "video_pose_gaze_aus",
    "edaic_text": "text",
    "edaic_video_text": "text",
}


def _env_value(args, key, default=None):
    environment = getattr(args, "environment", {}) or {}
    if hasattr(environment, key):
        return getattr(environment, key)
    if isinstance(environment, dict):
        return environment.get(key, default)
    return default


def _data_root(args):
    root = _env_value(args, "e-daic-woz") or _env_value(args, "edaic_woz") or _env_value(args, "edaic")
    return Path(root) if root is not None else Path("data") / "E-DAIC-WOZ"


def _num_workers(args):
    return 0 if getattr(args, "debug", 0) else int(_env_value(args, "num_workers", 0))


def _is_audio(modality_name):
    return "_audio_" in modality_name


def _target_length(args, modality_name):
    if "text" in modality_name:
        return int(getattr(args, "daic_text_seq_len", args.model_args.latent_dim))
    fps = 100 if _is_audio(modality_name) else 30
    return fps * int(args.seconds_per_window)


def _pad_or_trim(array, length, input_dim):
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    array = array.reshape(-1, input_dim)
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
        if kind == "train" and not any(token in lower_name for token in ("train", "training")):
            continue
        if kind in {"validation", "val", "dev"} and not any(token in lower_name for token in ("dev", "val", "valid")):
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
            lower_to_key = {key.lower().strip(): key for key in reader.fieldnames}
            id_key = next((lower_to_key[key] for key in [
                "participant_id", "participant", "participantid", "session_id", "session", "id"
            ] if key in lower_to_key), None)
            label_key = next((lower_to_key[key] for key in [
                "phq8_score", "phq_score", "phq-8_score", "score", "label"
            ] if key in lower_to_key), None)
            if id_key is None or label_key is None:
                continue
            for row in reader:
                sample_id = str(row[id_key]).strip()
                if not sample_id:
                    continue
                try:
                    label = int(float(row[label_key]))
                except (TypeError, ValueError):
                    continue
                labels[sample_id] = label
                labels[f"{sample_id}_P"] = label
    return labels


class EDaicWozDataset(Dataset):
    def __init__(self, args, kind="train"):
        self.args = args
        self.kind = "validation" if kind in {"val", "dev"} else kind
        self.root = _data_root(args)
        self.data_dir = self.root / "data"
        self.evidence_map = load_dataset_evidence(args)
        self.modalities = list(args.modalities)
        self.items = self._discover_items()
        if not self.items:
            raise FileNotFoundError(
                "No E-DAIC-WOZ samples were found. Expected preprocessed files under "
                f"{self.data_dir}. Run the EDAIC feature extraction scripts or set the correct e-daic-woz path."
            )

    @classmethod
    def train_dataloader(cls, args, annotations=None):
        return DataLoader(cls(args, "train"), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=_num_workers(args), pin_memory=torch.cuda.is_available())

    @classmethod
    def val_dataloader(cls, args, annotations=None, kind="validation"):
        return DataLoader(cls(args, kind), batch_size=args.batch_size, shuffle=False, drop_last=True, num_workers=_num_workers(args), pin_memory=torch.cuda.is_available())

    def _discover_items(self):
        labels = _read_labels(self.root, self.kind)
        if not self.data_dir.exists():
            return []
        items = []
        for session_dir in sorted(path for path in self.data_dir.iterdir() if path.is_dir()):
            label = labels.get(session_dir.name) or labels.get(session_dir.name.split("_")[0])
            if label is None:
                continue
            for window in range(self._count_windows(session_dir)):
                items.append({"video_id": session_dir.name, "label": label, "window": window})
        return items

    def _count_windows(self, session_dir):
        counts = []
        for modality in self.modalities:
            if "text" in modality.name:
                continue
            folder = session_dir / MODALITY_FOLDERS.get(modality.name, modality.name)
            counts.append(len(list(folder.glob("*.npz"))) if folder.is_dir() else 1)
        return max(counts) if counts else 1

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
        text = self._sample_text(video_id)
        for modality in self.modalities:
            data, mask = self._load_modality(video_id, modality, window_offset, text)
            sample[f"modality:{modality.name}:data"] = data[np.newaxis, ...]
            sample[f"modality:{modality.name}:mask"] = mask[np.newaxis, ...]
        add_hierarchical_evidence_fields(sample, video_id, text, label, self.evidence_map, has_audio=True, has_visual=True)
        return sample

    def _sample_text(self, video_id):
        session_dir = self.data_dir / video_id
        candidates = [
            session_dir / f"{video_id.split('_')[0]}_Transcript.csv",
            session_dir / f"{video_id}_Transcript.csv",
            session_dir / "transcript.csv",
            session_dir / "transcript.txt",
        ]
        for candidate in candidates:
            if candidate.exists():
                if candidate.suffix.lower() == ".csv":
                    with candidate.open("r", newline="", encoding="utf-8-sig") as handle:
                        reader = csv.DictReader(handle)
                        text_key = next((key for key in (reader.fieldnames or []) if key.lower() in {"text", "utterance", "transcript"}), None)
                        if text_key:
                            return " ".join(row.get(text_key, "") for row in reader)
                return candidate.read_text(encoding="utf-8", errors="ignore")
        files = sorted(session_dir.rglob("*.txt"))
        return files[0].read_text(encoding="utf-8", errors="ignore") if files else ""

    def _load_modality(self, video_id, modality, window_offset, text):
        length = _target_length(self.args, modality.name)
        input_dim = int(modality.input_dim)
        if "text" in modality.name:
            return _pad_or_trim(feature_from_text(text, input_dim), length, input_dim)

        session_dir = self.data_dir / video_id
        folder = session_dir / MODALITY_FOLDERS.get(modality.name, modality.name)
        files = sorted(folder.glob("*.npz")) if folder.is_dir() else []
        path = files[min(int(window_offset), len(files) - 1)] if files else session_dir / f"{MODALITY_FOLDERS.get(modality.name, modality.name)}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing E-DAIC-WOZ modality file: {path}")
        with np.load(path) as npz:
            array = npz["data"]
        return _pad_or_trim(array, length, input_dim)


class EDaicWozEvaluationDataset(EDaicWozDataset):
    def _discover_items(self):
        labels = _read_labels(self.root, self.kind)
        if not self.data_dir.exists():
            return []
        items = []
        for session_dir in sorted(path for path in self.data_dir.iterdir() if path.is_dir()):
            label = labels.get(session_dir.name) or labels.get(session_dir.name.split("_")[0])
            if label is not None:
                items.append({"video_id": session_dir.name, "label": label, "window": 0})
        return items
