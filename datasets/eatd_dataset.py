from pathlib import Path
import wave

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .evidence_adapter import add_hierarchical_evidence_fields, load_dataset_evidence


_TEXT_ENCODER_CACHE = {}


NEGATION_CUES = ("不", "没", "没有", "无", "不能", "不会", "不是", "别")
DEPRESSIVE_CUES = ("难过", "伤心", "痛苦", "崩溃", "绝望", "抑郁", "低落", "哭", "孤独", "自责", "失败", "累", "疲惫")
ANXIETY_CUES = ("焦虑", "紧张", "害怕", "担心", "恐惧", "压力", "烦", "慌")
SLEEP_CUES = ("睡", "失眠", "醒", "困", "梦")
POSITIVE_CUES = ("开心", "高兴", "喜欢", "快乐", "放松", "舒服", "满意", "希望", "不错")
SOCIAL_CUES = ("朋友", "家人", "父母", "同学", "老师", "孩子", "别人", "大家")
WORK_STUDY_CUES = ("学习", "考试", "工作", "上班", "学校", "成绩", "任务")


def _env_value(args, key, default=None):
    environment = getattr(args, "environment", {}) or {}
    if hasattr(environment, key):
        return getattr(environment, key)
    if isinstance(environment, dict):
        return environment.get(key, default)
    return default


def _root(args):
    return Path(_env_value(args, "eatd", getattr(args, "eatd_root", "E:/yechao/EATD-Corpus")))


def _num_workers(args):
    return 0 if getattr(args, "debug", 0) else int(_env_value(args, "num_workers", 0))


def _read_text(path: Path) -> str:
    emotion_texts = []
    for name in ["positive.txt", "neutral.txt", "negative.txt"]:
        candidate = path / name
        if candidate.exists():
            emotion_texts.append(candidate.read_text(encoding="utf-8", errors="ignore"))
    if emotion_texts:
        return "\n".join(emotion_texts)

    for candidate in [path / "text.txt", path / "transcript.txt"]:
        if candidate.exists():
            return candidate.read_text(encoding="utf-8", errors="ignore")
    files = sorted(path.glob("*.txt"))
    files = [file for file in files if file.name not in {"label.txt", "new_label.txt"}]
    return "\n".join(file.read_text(encoding="utf-8", errors="ignore") for file in files)


def _count_cues(text, cues):
    if not text:
        return 0
    return sum(text.count(cue) for cue in cues)


def _text_to_sequence_feature(text, num_segments=64):
    text = text or ""
    if not text:
        return np.zeros((num_segments, 16), dtype=np.float32)
    segment_length = max(int(np.ceil(len(text) / num_segments)), 1)
    rows = []
    for index in range(num_segments):
        segment = text[index * segment_length: (index + 1) * segment_length]
        if not segment:
            rows.append([0.0] * 16)
            continue
        chars = np.asarray([ord(ch) for ch in segment], dtype=np.float32)
        length = len(segment)
        chinese_count = sum("\u4e00" <= ch <= "\u9fff" for ch in segment)
        punctuation_count = sum(ch in "，。！？；、,.!?;:" for ch in segment)
        digit_count = sum(ch.isdigit() for ch in segment)
        first_person_count = segment.count("我") + segment.count("自己")
        negation_count = _count_cues(segment, NEGATION_CUES)
        depressive_count = _count_cues(segment, DEPRESSIVE_CUES)
        anxiety_count = _count_cues(segment, ANXIETY_CUES)
        sleep_count = _count_cues(segment, SLEEP_CUES)
        positive_count = _count_cues(segment, POSITIVE_CUES)
        social_count = _count_cues(segment, SOCIAL_CUES)
        work_study_count = _count_cues(segment, WORK_STUDY_CUES)
        rows.append([
            min(length / 64.0, 1.0),
            chinese_count / length,
            punctuation_count / length,
            digit_count / length,
            first_person_count / length,
            negation_count / length,
            depressive_count / length,
            anxiety_count / length,
            sleep_count / length,
            positive_count / length,
            social_count / length,
            work_study_count / length,
            float(chars.mean() / 65535.0),
            float(chars.std() / 65535.0),
            float(index / max(num_segments - 1, 1)),
            float((depressive_count + anxiety_count + sleep_count - positive_count) / max(length, 1)),
        ])
    return np.asarray(rows, dtype=np.float32)


def _fit_feature_dim(feature, target_dim):
    if feature.shape[-1] == target_dim:
        return feature.astype(np.float32)
    if feature.shape[-1] > target_dim:
        return feature[..., :target_dim].astype(np.float32)
    pad_width = [(0, 0)] * feature.ndim
    pad_width[-1] = (0, target_dim - feature.shape[-1])
    return np.pad(feature, pad_width, mode="constant").astype(np.float32)


def _load_text_encoder(model_path, local_files_only=True):
    cache_key = (str(model_path), bool(local_files_only))
    if cache_key in _TEXT_ENCODER_CACHE:
        return _TEXT_ENCODER_CACHE[cache_key]
    try:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_files_only)
        model = AutoModel.from_pretrained(model_path, local_files_only=local_files_only)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        _TEXT_ENCODER_CACHE[cache_key] = (tokenizer, model)
    except Exception as exc:
        print(f"[WARN] EATD Chinese BERT text encoder unavailable at {model_path}: {exc}")
        _TEXT_ENCODER_CACHE[cache_key] = None
    return _TEXT_ENCODER_CACHE[cache_key]


def _text_to_chinese_bert_feature(text, args, num_segments=64, target_dim=768):
    model_path = getattr(args, "eatd_text_bert_model_name_or_path", "models/pretrained/bert-base-chinese")
    local_files_only = bool(getattr(args, "eatd_text_bert_local_files_only", True))
    encoder = _load_text_encoder(model_path, local_files_only=local_files_only)
    if encoder is None:
        return None
    tokenizer, model = encoder
    max_length = int(getattr(args, "eatd_text_bert_max_length", 256))
    with torch.no_grad():
        tokenized = tokenizer(
            text or "",
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        outputs = model(**tokenized).last_hidden_state.squeeze(0).cpu().numpy()
    if outputs.shape[0] != num_segments:
        tensor = torch.from_numpy(outputs.T).unsqueeze(0)
        outputs = torch.nn.functional.interpolate(
            tensor,
            size=num_segments,
            mode="linear",
            align_corners=False,
        ).squeeze(0).T.numpy()
    return _fit_feature_dim(outputs, target_dim)


def _build_text_feature(text, args):
    feature_mode = str(getattr(args, "eatd_text_feature_mode", "manual")).lower()
    if feature_mode in {"chinese_bert", "bert", "auto_chinese_bert"}:
        bert_feature = _text_to_chinese_bert_feature(text, args)
        if bert_feature is not None:
            return bert_feature
    return _text_to_sequence_feature(text)


def _read_wav_mono(path: Path):
    with wave.open(str(path), "rb") as handle:
        sample_rate = handle.getframerate()
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if sample_width == 1:
        audio = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        audio = (audio - 128.0) / 128.0
    elif sample_width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported wav sample width: {sample_width}")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sample_rate


def _trim_silence(audio, threshold=0.02):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return audio
    active = np.abs(audio) > threshold
    if not active.any():
        return audio
    indexes = np.flatnonzero(active)
    return audio[indexes[0]: indexes[-1] + 1]


def _waveform_to_feature(audio, sample_rate, num_frames=64):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return np.zeros((num_frames, 8), dtype=np.float32)
    audio = audio - audio.mean()
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak
    audio = _trim_silence(audio)
    if audio.size > 1:
        audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])

    frame_length = max(int(sample_rate * 0.025), 1)
    hop_length = max(int(sample_rate * 0.010), 1)
    frames = []
    for start in range(0, max(audio.size - frame_length + 1, 1), hop_length):
        end = start + frame_length
        frame = audio[start:end]
        if frame.size < frame_length:
            frame = np.pad(frame, (0, frame_length - frame.size))
        frames.append(frame)
    if not frames:
        frames = [np.pad(audio, (0, max(frame_length - audio.size, 0)))[:frame_length]]

    chunks = np.array_split(np.asarray(frames, dtype=np.float32), num_frames)
    features = []
    for chunk in chunks:
        frame = chunk.reshape(-1)
        if frame.size == 0:
            features.append([0.0] * 8)
            continue
        abs_frame = np.abs(frame)
        rms = np.sqrt(np.mean(frame ** 2))
        mean_abs = np.mean(abs_frame)
        std = np.std(frame)
        max_abs = np.max(abs_frame)
        zcr = np.mean(frame[:-1] * frame[1:] < 0) if frame.size > 1 else 0.0
        log_energy = np.log(np.mean(frame ** 2) + 1e-8)
        scaled_log_energy = np.clip((log_energy + 16.0) / 16.0, 0.0, 1.0)
        p10 = np.percentile(frame, 10)
        p90 = np.percentile(frame, 90)
        features.append([rms, mean_abs, std, min(max_abs / 2.0, 1.0), zcr, scaled_log_energy, p10, p90])
    return np.asarray(features, dtype=np.float32)


def _read_audio_feature(path: Path, dim=256):
    for candidate in sorted(list(path.glob("*.npy")) + list(path.glob("*.npz"))):
        try:
            if candidate.suffix == ".npz":
                with np.load(candidate) as npz:
                    key = "data" if "data" in npz else list(npz.keys())[0]
                    array = np.asarray(npz[key], dtype=np.float32)
            else:
                array = np.asarray(np.load(candidate), dtype=np.float32)
            return array.reshape(1, -1) if array.ndim == 1 else array
        except Exception:
            continue

    waveforms = []
    sample_rates = []
    for name in ["positive.wav", "neutral.wav", "negative.wav"]:
        candidate = path / name
        if candidate.exists():
            try:
                audio, sample_rate = _read_wav_mono(candidate)
                waveforms.append(audio)
                sample_rates.append(sample_rate)
            except Exception:
                continue
    if not waveforms:
        for candidate in sorted(path.glob("*.wav")):
            if candidate.stem.endswith("_out"):
                continue
            try:
                audio, sample_rate = _read_wav_mono(candidate)
                waveforms.append(audio)
                sample_rates.append(sample_rate)
            except Exception:
                continue
    if waveforms:
        return _waveform_to_feature(np.concatenate(waveforms), sample_rates[0])
    return np.zeros((64, 8), dtype=np.float32)


def _split_dirs(root: Path, kind: str):
    if kind == "train":
        names = ["train"]
    elif kind in {"validation", "val", "dev"}:
        names = ["validation", "val", "dev"]
    elif kind == "test":
        names = ["test"]
    else:
        names = [kind]
    for name in names:
        split_dir = root / name
        if split_dir.exists():
            return sorted(path for path in split_dir.iterdir() if path.is_dir())
    if kind == "train":
        return sorted(path for path in root.iterdir() if path.is_dir() and path.name.startswith("t_"))
    return sorted(path for path in root.iterdir() if path.is_dir() and path.name.startswith("v_"))


def _read_float(path: Path):
    try:
        return float(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _read_sds_index_score(sample_dir: Path):
    index_score = _read_float(sample_dir / "new_label.txt")
    if index_score is not None:
        return index_score
    raw_score = _read_float(sample_dir / "label.txt")
    if raw_score is not None:
        return raw_score * 1.25
    return None


def _binary_label_from_sds(sample_dir: Path, threshold: float):
    sds_index_score = _read_sds_index_score(sample_dir)
    if sds_index_score is None:
        raise FileNotFoundError(f"Missing EATD SDS label file: {sample_dir / 'new_label.txt'} or {sample_dir / 'label.txt'}")
    return int(sds_index_score >= threshold), sds_index_score


class EATDDataset(Dataset):
    def __init__(self, args, kind="train"):
        self.args = args
        self.kind = "validation" if kind in {"val", "dev"} else kind
        self.root = _root(args)
        self.evidence_map = load_dataset_evidence(args)
        self.items = self._discover_items()
        self.text_feature_cache = {}
        if not self.items:
            raise FileNotFoundError(f"No EATD samples were found under {self.root}.")

    @classmethod
    def train_dataloader(cls, args, annotations=None):
        dataset = cls(args, "train")
        if bool(getattr(args, "eatd_use_weighted_sampler", True)):
            labels = np.asarray([item["label"] for item in dataset.items], dtype=np.int64)
            class_counts = np.bincount(labels, minlength=2)
            sampler_weight_power = float(getattr(args, "eatd_sampler_weight_power", 0.5))
            class_weights = (len(labels) / np.maximum(class_counts, 1)) ** sampler_weight_power
            sample_weights = torch.DoubleTensor([class_weights[label] for label in labels])
            sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
            return DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, drop_last=True, num_workers=_num_workers(args), pin_memory=torch.cuda.is_available())
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=_num_workers(args), pin_memory=torch.cuda.is_available())

    @classmethod
    def val_dataloader(cls, args, annotations=None, kind="validation"):
        return DataLoader(cls(args, kind), batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=_num_workers(args), pin_memory=torch.cuda.is_available())

    def _discover_items(self):
        items = []
        threshold = float(getattr(self.args, "eatd_sds_index_threshold", 53.0))
        for sample_dir in _split_dirs(self.root, self.kind):
            label, sds_index_score = _binary_label_from_sds(sample_dir, threshold)
            items.append({
                "sample_id": sample_dir.name,
                "path": sample_dir,
                "label": label,
                "sds_index_score": sds_index_score,
            })
        return items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        text = _read_text(item["path"])
        if item["sample_id"] not in self.text_feature_cache:
            self.text_feature_cache[item["sample_id"]] = _build_text_feature(text, self.args)
        sample = {
            "video_id": item["sample_id"],
            "labels": np.array(item["label"], dtype=np.int64),
            "sds_index_score": np.array(item["sds_index_score"], dtype=np.float32),
            "audio_frame_rate": np.array(100.0, dtype=np.float32),
            "video_frame_rate": np.array(30.0, dtype=np.float32),
            "next_window_offset": np.array(0, dtype=np.int64),
            "total_windows": np.array(1, dtype=np.int64),
            "is_last": np.array(1, dtype=np.int64),
            "differences": np.array(1, dtype=np.int64),
            "satisfy_presence_thr": np.array(1, dtype=np.int64),
            "text_feature": self.text_feature_cache[item["sample_id"]],
            "audio_feature": _read_audio_feature(item["path"]),
            "visual_feature": np.zeros((1, 256), dtype=np.float32),
        }
        return add_hierarchical_evidence_fields(sample, item["sample_id"], text, item["label"], self.evidence_map, has_audio=True, has_visual=False)

    def get_batch(self, video_id, window_offset=0, label=None):
        index = next(idx for idx, item in enumerate(self.items) if item["sample_id"] == video_id)
        return self[index]


class EATDEvaluationDataset(EATDDataset):
    pass
