import json
from typing import Any, Dict, Mapping, Optional

import numpy as np

from scripts.generate_llm_evidence import evidence_for_sample, load_evidence_map


def serialize_evidence(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def feature_from_text(text: str, dim: int = 768) -> np.ndarray:
    vector = np.zeros((dim,), dtype=np.float32)
    for idx, byte in enumerate((text or "").encode("utf-8", errors="ignore")[: dim * 8]):
        vector[idx % dim] += (byte / 255.0) / 8.0
    return vector


def add_hierarchical_evidence_fields(
    sample: Dict[str, Any],
    sample_id: Any,
    text: str,
    label: Any,
    evidence_map: Optional[Mapping[str, Dict[str, Any]]] = None,
    has_audio: bool = True,
    has_visual: bool = True,
) -> Dict[str, Any]:
    chain = evidence_for_sample(evidence_map or {}, sample_id)
    sample["sample_id"] = str(sample_id)
    sample["text"] = text or ""
    sample["label"] = label
    sample["m_a"] = np.array(1 if has_audio else 0, dtype=np.float32)
    sample["m_v"] = np.array(1 if has_visual else 0, dtype=np.float32)
    sample["transient_emotion_snapshots"] = serialize_evidence(chain["transient_emotion_snapshots"])
    sample["stable_depressive_traits"] = serialize_evidence(chain["stable_depressive_traits"])
    sample["evidence_based_reasoning"] = serialize_evidence(chain["evidence_based_reasoning"])
    sample.setdefault("text_feature", feature_from_text(text))
    sample.setdefault("audio_feature", np.zeros((1, 256), dtype=np.float32))
    sample.setdefault("visual_feature", np.zeros((1, 256), dtype=np.float32))
    return sample


def load_dataset_evidence(args) -> Dict[str, Dict[str, Any]]:
    return load_evidence_map(getattr(args, "evidence_json_path", None))
