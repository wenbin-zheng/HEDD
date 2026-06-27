import json
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from lib.model_extra import ClassificationOutput, ModelOutput, MultiHead


def mean_pool(x):
    return x.mean(dim=1) if x.dim() == 3 else x


def _ensure_sequence(x):
    return x.unsqueeze(1) if x.dim() == 2 else x


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off", "none", ""}:
            return False
    return bool(value)


def _serialize_batch(values: Any):
    if values is None:
        return [""]
    if isinstance(values, str):
        return [values]
    if isinstance(values, dict):
        return [json.dumps(values, ensure_ascii=False, sort_keys=True)]
    if hasattr(values, "tolist") and not isinstance(values, torch.Tensor):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        return [v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True) for v in values]
    return [str(values)]


class SerializedEvidenceLevelEncoder(nn.Module):
    def __init__(self, evidence_dim=512, max_length=256, num_heads=8, dropout=0.1):
        super().__init__()
        self.max_length = max_length
        self.byte_embedding = nn.Embedding(257, evidence_dim, padding_idx=0)
        layer = nn.TransformerEncoderLayer(
            d_model=evidence_dim,
            nhead=num_heads,
            dim_feedforward=evidence_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.layer_norm = nn.LayerNorm(evidence_dim)

    def forward(self, values, batch_size, device):
        texts = _serialize_batch(values)
        if len(texts) == 1 and batch_size > 1:
            texts = texts * batch_size
        ids = torch.zeros((batch_size, self.max_length), dtype=torch.long, device=device)
        for row, text in enumerate(texts[:batch_size]):
            encoded = str(text).encode("utf-8", errors="ignore")[: self.max_length]
            if encoded:
                ids[row, : len(encoded)] = torch.tensor([b + 1 for b in encoded], device=device)
        encoded = self.byte_embedding(ids)
        encoded = self.encoder(encoded, src_key_padding_mask=ids.eq(0))
        return self.layer_norm(encoded)


class EvidenceEncoder(nn.Module):
    """
    Encode serialized transient emotion snapshots, stable depressive traits,
    and evidence-based reasoning.
    """

    def __init__(self, evidence_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.snapshot_encoder = SerializedEvidenceLevelEncoder(evidence_dim, num_heads=num_heads, dropout=dropout)
        self.trait_encoder = SerializedEvidenceLevelEncoder(evidence_dim, num_heads=num_heads, dropout=dropout)
        self.reasoning_encoder = SerializedEvidenceLevelEncoder(evidence_dim, num_heads=num_heads, dropout=dropout)

    def forward(self, transient_emotion_snapshots, stable_depressive_traits, evidence_based_reasoning, batch_size, device):
        """
        Returns:
            H_s: encoded transient emotion snapshot representation
            H_tau: encoded stable depressive trait representation
            H_e: encoded evidence-based reasoning representation
        """
        H_s = self.snapshot_encoder(transient_emotion_snapshots, batch_size, device)
        H_tau = self.trait_encoder(stable_depressive_traits, batch_size, device)
        H_e = self.reasoning_encoder(evidence_based_reasoning, batch_size, device)
        return H_s, H_tau, H_e


class CrossAttention(nn.Module):
    def __init__(self, hidden_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, Q, K, V, key_padding_mask=None):
        """CA(Q, K, V)"""
        attended, _ = self.attention(Q, K, V, key_padding_mask=key_padding_mask, need_weights=False)
        return self.layer_norm(Q + attended)


class BERTTextEmotionEncoder(nn.Module):
    def __init__(
        self,
        input_dim=512,
        hidden_dim=512,
        bert_model_name_or_path="models/pretrained/bert-base-uncased",
        require_real_bert=False,
        use_raw_text_bert=True,
    ):
        super().__init__()
        self.use_raw_text_bert = use_raw_text_bert
        self.bert = None
        self.tokenizer = None
        self.bert_projection = None
        self.fallback_projection = nn.LazyLinear(hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)
        if not self.use_raw_text_bert:
            return
        try:
            from transformers import BertModel, BertTokenizerFast

            self.tokenizer = BertTokenizerFast.from_pretrained(bert_model_name_or_path, local_files_only=True)
            self.bert = BertModel.from_pretrained(bert_model_name_or_path, local_files_only=True)
            self.bert_projection = nn.Linear(self.bert.config.hidden_size + input_dim, hidden_dim)
        except Exception as exc:
            if require_real_bert:
                raise RuntimeError(f"Failed to load local bert-base-uncased from {bert_model_name_or_path}") from exc

    def forward(self, F_te, texts: Optional[Sequence[str]] = None):
        F_te = _ensure_sequence(F_te.float())
        if not self.use_raw_text_bert or self.bert is None or self.tokenizer is None or texts is None or not any(str(t).strip() for t in texts):
            return self.output_norm(self.fallback_projection(F_te))
        tokenized = self.tokenizer(list(texts), padding=True, truncation=True, max_length=128, return_tensors="pt").to(F_te.device)
        bert_tokens = self.bert(**tokenized).last_hidden_state
        if bert_tokens.size(1) != F_te.size(1):
            bert_tokens = torch.nn.functional.interpolate(
                bert_tokens.transpose(1, 2), size=F_te.size(1), mode="linear", align_corners=False
            ).transpose(1, 2)
        return self.output_norm(self.bert_projection(torch.cat([F_te, bert_tokens], dim=-1)))


class ModalityTransformerEncoder(nn.Module):
    def __init__(self, encoder_dim=256, hidden_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.input_projection = nn.LazyLinear(encoder_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=encoder_dim,
            nhead=max(1, min(num_heads, encoder_dim // 64)),
            dim_feedforward=encoder_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.output_projection = nn.Linear(encoder_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        x = self.input_projection(_ensure_sequence(x.float()))
        return self.layer_norm(self.output_projection(self.encoder(x)))


class HierarchicalEvidenceMultimodalDepressionModel(nn.Module):
    """
    Implementation of the hierarchical evidence-based framework
    for multimodal depression detection.
    """

    def __init__(
        self,
        args=None,
        text_encoder=None,
        audio_encoder=None,
        visual_encoder=None,
        evidence_encoder=None,
        hidden_dim=512,
        text_emotion_dim=512,
        audio_video_encoder_dim=256,
        evidence_dim=512,
        num_heads=8,
        multimodal_transformer_layers=2,
        task_type="regression",
        num_classes=2,
        use_tes=True,
        use_sdt=True,
        use_ebr=True,
        use_pair_cm=True,
        use_mmt=True,
        use_hem=True,
    ):
        super().__init__()
        self.args = args
        if args is not None:
            hidden_dim = int(getattr(args, "hidden_dim", hidden_dim))
            text_emotion_dim = int(getattr(args, "text_emotion_dim", text_emotion_dim))
            audio_video_encoder_dim = int(getattr(args, "audio_video_encoder_dim", audio_video_encoder_dim))
            evidence_dim = int(getattr(args, "evidence_dim", evidence_dim))
            num_heads = int(getattr(args, "cross_modal_attention_heads", num_heads))
            multimodal_transformer_layers = int(getattr(args, "multimodal_transformer_layers", multimodal_transformer_layers))
            task_type = getattr(args, "task_type", getattr(args, "target", task_type))
            if hasattr(args, "heads"):
                num_classes = int(args.heads[0].args.num_classes)
        self.hidden_dim = hidden_dim
        self.audio_video_encoder_dim = audio_video_encoder_dim
        self.task_type = task_type
        self.use_raw_feature_shortcut = _as_bool(getattr(args, "use_raw_feature_shortcut", False)) if args is not None else False
        self.use_eatd_auxiliary_head = _as_bool(getattr(args, "use_eatd_auxiliary_head", False)) if args is not None else False
        self.eatd_auxiliary_logit_weight = float(getattr(args, "eatd_auxiliary_logit_weight", 1.0)) if args is not None else 1.0
        self.use_eatd_statistical_prior = _as_bool(getattr(args, "use_eatd_statistical_prior", False)) if args is not None else False
        self.eatd_statistical_prior_weight = float(getattr(args, "eatd_statistical_prior_weight", 1.0)) if args is not None else 1.0
        self.use_eatd_statistical_prior_as_logits = (
            _as_bool(getattr(args, "use_eatd_statistical_prior_as_logits", False)) if args is not None else False
        )
        self.use_eatd_text_tfidf_prior = _as_bool(getattr(args, "use_eatd_text_tfidf_prior", False)) if args is not None else False
        self.eatd_text_tfidf_weight = float(getattr(args, "eatd_text_tfidf_weight", 1.0)) if args is not None else 1.0
        self.use_eatd_text_tfidf_as_logits = (
            _as_bool(getattr(args, "use_eatd_text_tfidf_as_logits", False)) if args is not None else False
        )
        self.use_classification_threshold_for_labels = (
            _as_bool(getattr(args, "use_classification_threshold_for_labels", False)) if args is not None else False
        )
        self.classification_threshold = float(getattr(args, "classification_threshold", 0.5)) if args is not None else 0.5
        self.use_tes = use_tes
        self.use_sdt = use_sdt
        self.use_ebr = use_ebr
        self.use_pair_cm = use_pair_cm
        self.use_mmt = use_mmt
        self.use_hem = use_hem

        bert_path = getattr(args, "bert_model_name_or_path", "models/pretrained/bert-base-uncased") if args is not None else "models/pretrained/bert-base-uncased"
        require_real_bert = _as_bool(getattr(args, "require_real_bert", False)) if args is not None else False
        use_raw_text_bert = _as_bool(getattr(args, "use_raw_text_bert", True)) if args is not None else True
        self.evidence_encoder = evidence_encoder or EvidenceEncoder(evidence_dim, num_heads)
        self.text_emotion_projection = nn.LazyLinear(text_emotion_dim)
        self.text_encoder = text_encoder or BERTTextEmotionEncoder(text_emotion_dim, hidden_dim, bert_path, require_real_bert, use_raw_text_bert)
        self.audio_encoder = audio_encoder or ModalityTransformerEncoder(audio_video_encoder_dim, hidden_dim, num_heads)
        self.visual_encoder = visual_encoder or ModalityTransformerEncoder(audio_video_encoder_dim, hidden_dim, num_heads)
        self.emotion_prompt_mlp = nn.Sequential(nn.Linear(evidence_dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.cross_attention = CrossAttention(hidden_dim, num_heads)
        self.text_enhancer = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.audio_enhancer = nn.LayerNorm(hidden_dim)
        self.visual_enhancer = nn.LayerNorm(hidden_dim)
        self.decision_prompt = nn.Linear(evidence_dim, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=float(getattr(args, "dropout", 0.1)) if args is not None else 0.1,
            batch_first=True,
            activation="gelu",
        )
        self.multimodal_transformer = nn.TransformerEncoder(layer, num_layers=multimodal_transformer_layers)
        self.evidence_guided_attention = CrossAttention(hidden_dim, num_heads)
        self.evidence_projection = nn.Linear(hidden_dim, hidden_dim)
        self.raw_feature_projection = nn.LazyLinear(hidden_dim)
        self.raw_feature_dropout = nn.Dropout(float(getattr(args, "dropout", 0.1)) if args is not None else 0.1)
        self.raw_feature_classifier = nn.Linear(hidden_dim, num_classes)
        self.final_layer_norm = nn.LayerNorm(hidden_dim)
        self.regression_head = nn.Linear(hidden_dim, 1)
        self.classification_head = nn.Linear(hidden_dim, num_classes)
        self.classification_layer = MultiHead(args) if args is not None and hasattr(args, "heads") else None
        self.register_buffer("eatd_prior_mean", torch.empty(0), persistent=False)
        self.register_buffer("eatd_prior_scale", torch.empty(0), persistent=False)
        self.register_buffer("eatd_prior_coef", torch.empty(0), persistent=False)
        self.register_buffer("eatd_prior_intercept", torch.empty(0), persistent=False)
        self.eatd_text_tfidf_vectorizer = None
        self.eatd_text_tfidf_classifier = None
        if self.use_eatd_statistical_prior:
            self._initialize_eatd_statistical_prior(args)
        if self.use_eatd_text_tfidf_prior:
            self._initialize_eatd_text_tfidf_prior(args)
        self.modality_encoders = nn.ModuleDict()
        if args is not None and hasattr(args, "modalities"):
            from lib import nomenclature

            self.modality_encoders = nn.ModuleDict({
                m.name: nomenclature.MODALITY_ENCODERS[m.name](args, m)
                for m in args.modalities
            })

    def _mask(self, mask, length, device):
        return mask.float().to(device).view(-1, 1, 1).expand(-1, length, 1)

    def _collect_single_modal_features(self, batch):
        has_windowed = any(str(key).startswith("modality:") for key in batch.keys())
        if not has_windowed and all(k in batch for k in ("text_feature", "audio_feature", "visual_feature")):
            return batch["text_feature"].float(), batch["audio_feature"].float(), batch["visual_feature"].float()
        text_features, audio_features, visual_features = [], [], []
        device = next((v.device for v in batch.values() if isinstance(v, torch.Tensor)), next(self.parameters()).device)
        batch_size = batch["labels"].shape[0] if "labels" in batch else 1
        framerate_ratio = batch.get("video_frame_rate", torch.ones(batch_size, device=device)) / batch.get("audio_frame_rate", torch.ones(batch_size, device=device))
        if self.args is not None:
            for modality in self.args.modalities:
                data_key = f"modality:{modality.name}:data"
                mask_key = f"modality:{modality.name}:mask"
                if data_key not in batch:
                    continue
                encoded = self.modality_encoders[modality.name](batch[data_key], batch[mask_key], framerate_ratio=framerate_ratio)
                if "text" in modality.name:
                    text_features.append(encoded)
                elif "audio" in modality.name:
                    audio_features.append(encoded)
                else:
                    visual_features.append(encoded)
        F_t = torch.cat(text_features, dim=1) if text_features else torch.zeros(batch_size, 1, 768, device=device)
        F_a = torch.cat(audio_features, dim=1) if audio_features else torch.zeros(batch_size, 1, self.audio_video_encoder_dim, device=device)
        F_v = torch.cat(visual_features, dim=1) if visual_features else torch.zeros(batch_size, 1, self.audio_video_encoder_dim, device=device)
        return F_t, F_a, F_v

    def _eatd_prior_feature(self, F_t, F_a):
        return torch.cat([
            _ensure_sequence(F_t).float().flatten(start_dim=1),
            _ensure_sequence(F_a).float().flatten(start_dim=1),
        ], dim=-1)

    def _parse_eatd_class_weight(self, value):
        if not isinstance(value, str):
            return value
        value = value.strip().lower()
        if value == "none":
            return None
        if value == "balanced":
            return "balanced"
        if ":" in value:
            weight_0, weight_1 = value.split(":", 1)
            return {0: float(weight_0), 1: float(weight_1)}
        return value

    def _initialize_eatd_statistical_prior(self, args):
        if args is None or getattr(args, "dataset", "") != "eatd":
            return
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler

            from datasets.eatd_dataset import EATDDataset

            dataset = EATDDataset(args, "train")
            features, labels = [], []
            for index in range(len(dataset)):
                sample = dataset[index]
                feature = np.concatenate([
                    np.asarray(sample["text_feature"], dtype=np.float32).reshape(-1),
                    np.asarray(sample["audio_feature"], dtype=np.float32).reshape(-1),
                ])
                features.append(feature)
                labels.append(int(sample["labels"]))

            features = np.asarray(features, dtype=np.float32)
            labels = np.asarray(labels, dtype=np.int64)
            scaler = StandardScaler()
            scaled_features = scaler.fit_transform(features)
            prior_c = float(getattr(args, "eatd_statistical_prior_c", 0.05))
            prior_class_weight = self._parse_eatd_class_weight(getattr(args, "eatd_statistical_prior_class_weight", None))
            classifier = LogisticRegression(
                C=prior_c,
                class_weight=prior_class_weight,
                max_iter=1000,
                random_state=int(getattr(args, "seed", 42)),
            )
            classifier.fit(scaled_features, labels)

            self.eatd_prior_mean = torch.tensor(scaler.mean_, dtype=torch.float32)
            self.eatd_prior_scale = torch.tensor(scaler.scale_, dtype=torch.float32)
            self.eatd_prior_coef = torch.tensor(classifier.coef_[0], dtype=torch.float32)
            self.eatd_prior_intercept = torch.tensor(classifier.intercept_[0], dtype=torch.float32)
        except Exception as exc:
            print(f"[WARN] Failed to initialize EATD statistical prior: {exc}")
            self.use_eatd_statistical_prior = False

    def _initialize_eatd_text_tfidf_prior(self, args):
        if args is None or getattr(args, "dataset", "") != "eatd":
            return
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression

            from datasets.eatd_dataset import EATDDataset, _read_text

            dataset = EATDDataset(args, "train")
            texts = [_read_text(item["path"]) for item in dataset.items]
            labels = np.asarray([int(item["label"]) for item in dataset.items], dtype=np.int64)
            if len(set(labels.tolist())) < 2:
                raise ValueError("EATD train split has fewer than two classes.")

            ngram_min = int(getattr(args, "eatd_text_tfidf_ngram_min", 1))
            ngram_max = int(getattr(args, "eatd_text_tfidf_ngram_max", 3))
            vectorizer = TfidfVectorizer(
                analyzer=str(getattr(args, "eatd_text_tfidf_analyzer", "char")),
                ngram_range=(ngram_min, ngram_max),
                max_features=int(getattr(args, "eatd_text_tfidf_max_features", 12000)),
                min_df=int(getattr(args, "eatd_text_tfidf_min_df", 1)),
                sublinear_tf=_as_bool(getattr(args, "eatd_text_tfidf_sublinear_tf", True), default=True),
            )
            features = vectorizer.fit_transform(texts)
            classifier = LogisticRegression(
                C=float(getattr(args, "eatd_text_tfidf_c", 0.1)),
                class_weight=self._parse_eatd_class_weight(getattr(args, "eatd_text_tfidf_class_weight", "balanced")),
                max_iter=int(getattr(args, "eatd_text_tfidf_max_iter", 1000)),
                random_state=int(getattr(args, "seed", 42)),
                solver="liblinear",
            )
            classifier.fit(features, labels)
            self.eatd_text_tfidf_vectorizer = vectorizer
            self.eatd_text_tfidf_classifier = classifier
            print(
                "[INFO] Initialized EATD raw-text TF-IDF prior "
                f"with {features.shape[0]} train samples and {features.shape[1]} features."
            )
        except Exception as exc:
            print(f"[WARN] Failed to initialize EATD raw-text TF-IDF prior: {exc}")
            self.use_eatd_text_tfidf_prior = False

    def eatd_statistical_prior_logits(self, F_t, F_a):
        if self.eatd_prior_coef.numel() == 0:
            return None
        features = self._eatd_prior_feature(F_t, F_a)
        if features.size(1) != self.eatd_prior_coef.numel():
            return None
        mean = self.eatd_prior_mean.to(features.device)
        scale = self.eatd_prior_scale.to(features.device).clamp_min(1e-6)
        coef = self.eatd_prior_coef.to(features.device)
        intercept = self.eatd_prior_intercept.to(features.device)
        class_1_logit = ((features - mean) / scale).matmul(coef) + intercept
        return torch.stack([-0.5 * class_1_logit, 0.5 * class_1_logit], dim=-1)

    def eatd_text_tfidf_prior_logits(self, texts, device):
        if self.eatd_text_tfidf_vectorizer is None or self.eatd_text_tfidf_classifier is None or texts is None:
            return None
        if isinstance(texts, str):
            texts = [texts]
        texts = [str(text) for text in texts]
        features = self.eatd_text_tfidf_vectorizer.transform(texts)
        if hasattr(self.eatd_text_tfidf_classifier, "decision_function"):
            class_1_logit = self.eatd_text_tfidf_classifier.decision_function(features)
        else:
            probas = self.eatd_text_tfidf_classifier.predict_proba(features)[:, 1]
            probas = np.clip(probas, 1e-6, 1.0 - 1e-6)
            class_1_logit = np.log(probas / (1.0 - probas))
        class_1_logit = torch.tensor(class_1_logit, dtype=torch.float32, device=device)
        return torch.stack([-0.5 * class_1_logit, 0.5 * class_1_logit], dim=-1)

    def build_text_emotion_feature(self, text_feature, H_s, H_tau):
        """
        Construct text-emotion feature F_te by integrating original text feature,
        transient emotion snapshots, and stable depressive traits.
        """
        text_feature = _ensure_sequence(text_feature)
        H_s_pool = mean_pool(H_s).unsqueeze(1).expand(-1, text_feature.size(1), -1)
        H_tau_pool = mean_pool(H_tau).unsqueeze(1).expand(-1, text_feature.size(1), -1)
        # F_te = [F_t ; Encoder_s(Serialize(S_i)) ; Encoder_tau(Serialize(T_i))]
        return self.text_emotion_projection(torch.cat([text_feature.float(), H_s_pool, H_tau_pool], dim=-1))

    def build_emotion_prompt(self, H_s, H_tau):
        """P_emo = MLP([mean_pool(H_s); mean_pool(H_tau)])"""
        return self.emotion_prompt_mlp(torch.cat([mean_pool(H_s), mean_pool(H_tau)], dim=-1)).unsqueeze(1)

    def enhance_text_emotion_representation(self, H_t, H_t_from_a, H_t_from_v):
        """H_hat_t = MLP([H_t ; H_t<-a ; H_t<-v])"""
        return self.text_enhancer(torch.cat([H_t, H_t_from_a, H_t_from_v], dim=-1))

    def representation_layer_fusion(self, H_t, H_a, H_v, P_emo, m_a, m_v):
        H_t_from_a = self.cross_attention(Q=H_t, K=torch.cat([H_a, P_emo], dim=1), V=torch.cat([H_a, P_emo], dim=1))
        H_t_from_v = self.cross_attention(Q=H_t, K=torch.cat([H_v, P_emo], dim=1), V=torch.cat([H_v, P_emo], dim=1))
        H_t_from_a = H_t_from_a * self._mask(m_a, H_t.size(1), H_t.device)
        H_t_from_v = H_t_from_v * self._mask(m_v, H_t.size(1), H_t.device)
        if m_v.sum() == 0:
            H_t_from_v = torch.zeros_like(H_t)
        H_hat_t = self.enhance_text_emotion_representation(H_t, H_t_from_a, H_t_from_v)
        H_hat_a = self.audio_enhancer(H_a)
        H_hat_v = self.visual_enhancer(H_v) * self._mask(m_v, H_v.size(1), H_v.device)
        return H_hat_t, H_hat_a, H_hat_v

    def build_decision_prompt(self, H_e):
        """P_dec = Linear(mean_pool(H_e))"""
        return self.decision_prompt(mean_pool(H_e)).unsqueeze(1)

    def build_global_multimodal_input(self, H_hat_t, H_hat_a, H_hat_v, P_dec, m_a, m_v):
        """F_multi = [m_v * H_hat_v ; H_hat_t ; m_a * H_hat_a ; P_dec]"""
        return torch.cat([
            H_hat_v * self._mask(m_v, H_hat_v.size(1), H_hat_v.device),
            H_hat_t,
            H_hat_a * self._mask(m_a, H_hat_a.size(1), H_hat_a.device),
            P_dec,
        ], dim=1)

    def final_decision_representation(self, Z_0, Z_e):
        return self.final_layer_norm(mean_pool(Z_0) + self.evidence_projection(mean_pool(Z_e)))

    def build_raw_feature_shortcut(self, F_t, F_a, F_v, m_a, m_v):
        def summarize(x):
            x = _ensure_sequence(x).float()
            return torch.cat([
                x.mean(dim=1),
                x.std(dim=1, unbiased=False),
                x.amin(dim=1),
                x.amax(dim=1),
            ], dim=-1)

        raw = torch.cat([
            summarize(F_t),
            summarize(F_a) * m_a.float().view(-1, 1),
            summarize(F_v) * m_v.float().view(-1, 1),
        ], dim=-1)
        return self.raw_feature_projection(raw)

    def prediction_head(self, Z):
        if self.task_type == "classification":
            return self.classification_head(Z)
        return self.regression_head(Z)

    def forward(self, batch, latent=None):
        # 1. Load original multimodal inputs
        F_t, F_a, F_v = self._collect_single_modal_features(batch)
        device = F_t.device
        batch_size = F_t.shape[0]
        m_a = batch.get("m_a", torch.ones(batch_size, device=device)).to(device)
        m_v = batch.get("m_v", torch.ones(batch_size, device=device)).to(device)

        # 2. LLM-assisted hierarchical evidence encoding
        H_s, H_tau, H_e = self.evidence_encoder(
            batch.get("transient_emotion_snapshots"),
            batch.get("stable_depressive_traits"),
            batch.get("evidence_based_reasoning"),
            batch_size=batch_size,
            device=device,
        )

        # 3. Feature layer: build text-emotion feature
        F_te = self.build_text_emotion_feature(F_t, H_s, H_tau)

        # 4. Single-modal encoding
        H_t = self.text_encoder(F_te, texts=batch.get("text"))
        H_a = self.audio_encoder(F_a)
        H_v = self.visual_encoder(F_v)

        # 5. Representation layer: emotion-prompt-guided cross-modal fusion
        P_emo = self.build_emotion_prompt(H_s, H_tau)
        H_hat_t, H_hat_a, H_hat_v = self.representation_layer_fusion(H_t, H_a, H_v, P_emo, m_a, m_v)

        # 6. Decision layer: evidence-guided multimodal aggregation
        P_dec = self.build_decision_prompt(H_e)
        F_multi = self.build_global_multimodal_input(H_hat_t, H_hat_a, H_hat_v, P_dec, m_a, m_v)
        Z_0 = self.multimodal_transformer(F_multi)
        Z_e = self.evidence_guided_attention(Q=H_e, K=Z_0, V=Z_0)
        Z = self.final_decision_representation(Z_0, Z_e)
        raw_feature_shortcut = None
        if self.use_raw_feature_shortcut or self.use_eatd_auxiliary_head:
            raw_feature_shortcut = self.raw_feature_dropout(self.build_raw_feature_shortcut(F_t, F_a, F_v, m_a, m_v))
        if self.use_raw_feature_shortcut:
            Z = self.final_layer_norm(Z + raw_feature_shortcut)

        # 7. Prediction
        prediction = self.prediction_head(Z)
        outputs = {
            "prediction": prediction,
            "Z": Z,
            "H_t": H_t,
            "H_a": H_a,
            "H_v": H_v,
            "H_s": H_s,
            "H_tau": H_tau,
            "H_e": H_e,
            "P_emo": P_emo,
            "P_dec": P_dec,
            "latent": None,
        }
        if self.classification_layer is not None:
            head_outputs = self.classification_layer(ModelOutput(representation=Z))
            if self.use_eatd_auxiliary_head and self.task_type == "classification" and "depression" in head_outputs:
                depression_output = head_outputs["depression"]
                auxiliary_logits = self.raw_feature_classifier(raw_feature_shortcut)
                logits = depression_output.logits + self.eatd_auxiliary_logit_weight * auxiliary_logits
                prior_logits = self.eatd_statistical_prior_logits(F_t, F_a) if self.use_eatd_statistical_prior else None
                text_prior_logits = (
                    self.eatd_text_tfidf_prior_logits(batch.get("text"), device)
                    if self.use_eatd_text_tfidf_prior
                    else None
                )
                replace_with_prior_logits = (
                    (prior_logits is not None and self.use_eatd_statistical_prior_as_logits)
                    or (text_prior_logits is not None and self.use_eatd_text_tfidf_as_logits)
                )
                if replace_with_prior_logits:
                    logits = depression_output.logits * 0.0
                if prior_logits is not None:
                    logits = logits + self.eatd_statistical_prior_weight * prior_logits
                if text_prior_logits is not None:
                    logits = logits + self.eatd_text_tfidf_weight * text_prior_logits
                probas = torch.softmax(logits, dim=-1)
                if self.use_classification_threshold_for_labels and probas.shape[-1] == 2:
                    labels = (probas[:, 1] >= self.classification_threshold).long()
                else:
                    labels = probas.argmax(dim=-1)
                head_outputs["depression"] = ClassificationOutput(
                    logits=logits,
                    probas=probas,
                    labels=labels,
                    category=depression_output.category,
                )
            outputs.update(head_outputs)
        return outputs
