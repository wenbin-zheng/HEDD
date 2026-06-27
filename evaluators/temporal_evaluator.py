from lib.evaluator_extra import AcumenEvaluator
import sklearn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, zero_one_loss
import torch
import os
from tqdm import tqdm
import numpy as np
import json
from scipy import stats
from sklearn import metrics
import pandas as pd
from collections import defaultdict

import pprint

import warnings
warnings.filterwarnings("ignore", category=sklearn.exceptions.UndefinedMetricWarning)

class TemporalEvaluator(AcumenEvaluator):
    def __init__(self, args, model, evaluator_args, logger = None):
        super(TemporalEvaluator, self).__init__(args, model, logger = logger)
        from lib import nomenclature
        from lib import device

        self.nomenclature = nomenclature

        self.evaluator_args = evaluator_args
        self.dataset = nomenclature.DATASETS[self.evaluator_args.dataset]

        self.val_dataloader = self.dataset.val_dataloader(args, kind = self.evaluator_args.kind)
        self.device = device

    def trainer_evaluate(self, step):
        print("Running Evaluation.")
        results = self.evaluate(save=True)

        pprint.pprint(results)
        return results

    def compute_metrics(self, y_labels, y_preds):
        metrics_results = {}

        if self.args.target == "classification":
            metrics_results["accuracy"] = metrics.accuracy_score(y_labels, y_preds)
            metrics_results["balanced_accuracy"] = metrics.balanced_accuracy_score(y_labels, y_preds)
            metrics_results["f1"] = metrics.f1_score(y_labels, y_preds)
            metrics_results["precision"] = metrics.precision_score(y_labels, y_preds)
            metrics_results["recall"] = metrics.recall_score(y_labels, y_preds)
            metrics_results["f1_weighted"] = metrics.f1_score(y_labels, y_preds, average="weighted")
            metrics_results["precision_weighted"] = metrics.precision_score(y_labels, y_preds, average="weighted")
            metrics_results["recall_weighted"] = metrics.recall_score(y_labels, y_preds, average="weighted")
        elif self.args.target == "regression":
            metrics_results["mae"] = metrics.mean_absolute_error(y_labels, y_preds)
            metrics_results["rmse"] = np.sqrt(metrics.mean_squared_error(y_labels, y_preds))
            metrics_results["mape"] = metrics.mean_absolute_percentage_error(y_labels, y_preds)
            metrics_results["r2"] = metrics.r2_score(y_labels, y_preds)

        return metrics_results


    @torch.no_grad()
    def evaluate(self, save=True):
        true_labels = {}

        y_preds_presence = {}
        y_preds_proba_presence = {}
        y_preds_proba_over_time_presence = defaultdict(lambda: {'preds': [], 'class_1_probas': [], 'true_label': None})

        for i, batch in enumerate(tqdm(self.val_dataloader, total=len(self.val_dataloader))):
            finished = False
            current_latents = None

            for video_id, label in zip(batch['video_id'], batch['labels']):
                true_labels[video_id] = label.item()

            next_video_offsets = batch['next_window_offset'].cpu().numpy()

            progress_bars = {video_id: tqdm(range(total_windows), leave = False, colour="green") for video_id, total_windows in zip(batch['video_id'], batch['total_windows'])}

            while not finished:
                current_windows = {}

                for video_id, next_window_offset in zip(batch['video_id'], next_video_offsets):
                    new_sample = self.val_dataloader.dataset.get_batch(video_id, next_window_offset)

                    for key, value in new_sample.items():
                        if key not in current_windows:
                            current_windows[key] = []

                        current_windows[key].append(value)

                for key, value in current_windows.items():
                    current_windows[key] = np.stack(value, axis = 0)
                    if type(value[0]) == str:
                        continue

                    current_windows[key] = torch.from_numpy(current_windows[key]).to(self.device)

                    if 'modality' in key:
                        current_windows[key] = current_windows[key].squeeze(1)

                next_video_offsets = current_windows['next_window_offset'].cpu().numpy()

                model_output = self.model(current_windows, latent = current_latents)

                probas = model_output['depression'].probas
                y_labels = model_output['depression'].labels
                if self.args.target == "classification" and probas.dim() == 2 and probas.shape[-1] > 1:
                    class_1_probas = probas[:, 1]
                else:
                    class_1_probas = probas.reshape(-1)
                current_latents = model_output['latent']

                finished_indexes = (current_windows['is_last'] == 1).detach().cpu().numpy()
                finished_video_ids = [batch['video_id'][idx] for idx in np.argwhere(finished_indexes).ravel()]
                not_finished_video_ids = [batch['video_id'][idx] for idx in np.argwhere(finished_indexes == False).ravel()]
                not_finished_offset_differences = current_windows['differences'][finished_indexes == False].detach().cpu().numpy()
                final_probas = probas[finished_indexes]
                final_class_1_probas = class_1_probas[finished_indexes]
                final_y_labels = y_labels[finished_indexes]
                final_satisty_presence_thr = current_windows["satisfy_presence_thr"][finished_indexes]

                for video_id, difference in zip(not_finished_video_ids, not_finished_offset_differences):
                    progress_bars[video_id].update(difference)

                for video_id, label_pred, class_1_proba, satisfy_presence_thr in zip(batch['video_id'], y_labels.cpu().numpy(), class_1_probas.cpu().numpy(), current_windows["satisfy_presence_thr"]):
                    if video_id in not_finished_video_ids:
                        if satisfy_presence_thr:
                            y_preds_proba_over_time_presence[video_id]['preds'].append(label_pred.item())
                            y_preds_proba_over_time_presence[video_id]['class_1_probas'].append(float(class_1_proba))

                            y_preds_proba_over_time_presence[video_id]['true_label'] = true_labels[video_id]

                            y_preds_presence[video_id] = label_pred.round().item()
                            y_preds_proba_presence[video_id] = float(class_1_proba)

                for video_id, label_pred, class_1_proba, satisfy_presence_thr in zip(finished_video_ids, final_y_labels, final_class_1_probas, final_satisty_presence_thr):
                    if video_id in y_preds_presence:
                        continue

                    if satisfy_presence_thr:
                        y_preds_presence[video_id] = label_pred.round().item()
                        y_preds_proba_presence[video_id] = float(class_1_proba)
                        y_preds_proba_over_time_presence[video_id]['preds'].append(label_pred.item())
                        y_preds_proba_over_time_presence[video_id]['class_1_probas'].append(float(class_1_proba))

                if torch.all(current_windows['is_last'] == 1):
                    finished = True

        sorted_keys = sorted(y_preds_proba_over_time_presence.keys())
        true_labels_np = np.array([true_labels[key] for key in sorted_keys])
        metadata_by_id = {
            item.get("sample_id", item.get("video_id")): item
            for item in getattr(self.val_dataloader.dataset, "items", [])
        }

        y_preds_mode_over_time_presence_np = np.array([stats.mode(np.array(y_preds_proba_over_time_presence[key]['preds']).round())[0].item() for key in sorted_keys])
        metrics_mode_over_time_presence = self.compute_metrics(true_labels_np, y_preds_mode_over_time_presence_np)
        class_1_probas_np = np.array([
            np.mean(y_preds_proba_over_time_presence[key]['class_1_probas'])
            if len(y_preds_proba_over_time_presence[key]['class_1_probas']) else 0.0
            for key in sorted_keys
        ])
        prediction_details_for_logging = None

        if self.args.target == "classification":
            thresholds = np.arange(0.05, 0.96, 0.05)
            threshold_results = []
            for threshold in thresholds:
                threshold_preds = (class_1_probas_np >= threshold).astype(int)
                threshold_results.append((
                    metrics.f1_score(true_labels_np, threshold_preds, zero_division=0),
                    metrics.precision_score(true_labels_np, threshold_preds, zero_division=0),
                    metrics.recall_score(true_labels_np, threshold_preds, zero_division=0),
                    float(threshold),
                    threshold_preds,
                ))
            best_f1, best_precision, best_recall, best_threshold, best_threshold_preds = max(
                threshold_results,
                key=lambda item: (item[0], item[2], item[1])
            )
            configured_threshold = float(getattr(self.args, "classification_threshold", 0.5))
            threshold_preds_np = (class_1_probas_np >= configured_threshold).astype(int)
            metrics_threshold = self.compute_metrics(true_labels_np, threshold_preds_np)
            prediction_details = []
            for index, sample_id in enumerate(sorted_keys):
                true_label = int(true_labels_np[index])
                pred_label = int(y_preds_mode_over_time_presence_np[index])
                threshold_pred = int(threshold_preds_np[index])
                best_threshold_pred = int(best_threshold_preds[index])
                if true_label == 1 and pred_label == 1:
                    error_type = "TP"
                elif true_label == 0 and pred_label == 0:
                    error_type = "TN"
                elif true_label == 0 and pred_label == 1:
                    error_type = "FP"
                else:
                    error_type = "FN"
                item_metadata = metadata_by_id.get(sample_id, {})
                prediction_details.append({
                    "name": f"{self.args.group}:{self.args.name}",
                    "run_id": self.args.run_id,
                    "sample_id": sample_id,
                    "true": true_label,
                    "pred": pred_label,
                    "prob_class_1": float(class_1_probas_np[index]),
                    "error_type": error_type,
                    "threshold": configured_threshold,
                    "threshold_pred": threshold_pred,
                    "best_threshold": best_threshold,
                    "best_threshold_pred": best_threshold_pred,
                    "sds_index_score": item_metadata.get("sds_index_score", None),
                })
            prediction_details_for_logging = pd.DataFrame(prediction_details)
            results_for_logging = {
                "name": [f"{self.args.group}:{self.args.name}"],
                "run_id": [self.args.run_id],
                "f1": [metrics_mode_over_time_presence["f1"]],
                "accuracy": [metrics_mode_over_time_presence["accuracy"]],
                "balanced_accuracy": [metrics_mode_over_time_presence["balanced_accuracy"]],
                "precision": [metrics_mode_over_time_presence["precision"]],
                "recall": [metrics_mode_over_time_presence["recall"]],
                "f1_weighted": [metrics_mode_over_time_presence["f1_weighted"]],
                "precision_weighted": [metrics_mode_over_time_presence["precision_weighted"]],
                "recall_weighted": [metrics_mode_over_time_presence["recall_weighted"]],
                "dataset": [self.args.dataset],
                "dataset_kind": [self.evaluator_args.kind],
                "model": [self.args.model],
                "seconds_per_window": [self.args.seconds_per_window],
                "presence_threshold": [self.args.presence_threshold],
                "modalities": [self.args.use_modalities],
                "prediction_kind": ['mode'],
                "sample_id": [np.array(sorted_keys)],
                "pred": [y_preds_mode_over_time_presence_np],
                "true": [true_labels_np],
                "prob_class_1": [class_1_probas_np],
                "threshold": [configured_threshold],
                "threshold_pred": [threshold_preds_np],
                "threshold_f1": [metrics_threshold["f1"]],
                "threshold_accuracy": [metrics_threshold["accuracy"]],
                "threshold_balanced_accuracy": [metrics_threshold["balanced_accuracy"]],
                "threshold_precision": [metrics_threshold["precision"]],
                "threshold_recall": [metrics_threshold["recall"]],
                "best_threshold": [best_threshold],
                "best_threshold_pred": [best_threshold_preds],
                "best_f1": [best_f1],
                "best_precision": [best_precision],
                "best_recall": [best_recall],
            }

            actual_results = {
                "accuracy": metrics_mode_over_time_presence["accuracy"],
                "balanced_accuracy": metrics_mode_over_time_presence["balanced_accuracy"],
                "f1": metrics_mode_over_time_presence["f1"],
                "recall": metrics_mode_over_time_presence["recall"],
                "precision": metrics_mode_over_time_presence["precision"],
                "best_f1": best_f1,
                "best_recall": best_recall,
                "best_precision": best_precision,
            }
        elif self.args.target == "regression":
            results_for_logging = {
                "name": [f"{self.args.group}:{self.args.name}"],
                "run_id": [self.args.run_id],

                "mae": [metrics_mode_over_time_presence["mae"]],
                "rmse": [metrics_mode_over_time_presence["rmse"]],
                "mape": [metrics_mode_over_time_presence["mape"]],
                "r2": [metrics_mode_over_time_presence["r2"]],

                "dataset": [self.args.dataset],
                "dataset_kind": [self.evaluator_args.kind],
                "model": [self.args.model],
                "seconds_per_window": [self.args.seconds_per_window],
                "presence_threshold": [self.args.presence_threshold],
                "modalities": [self.args.use_modalities],
                "prediction_kind": ['mode'],
                "sample_id": [np.array(sorted_keys)],
                "pred": [y_preds_mode_over_time_presence_np],
                "true": [true_labels_np],
            }

            actual_results = {
                "mae": [metrics_mode_over_time_presence["mae"]],
                "rmse": [metrics_mode_over_time_presence["rmse"]],
                "mape": [metrics_mode_over_time_presence["mape"]],
                "r2": [metrics_mode_over_time_presence["r2"]],
            }

        if save:
            file_path = f"results/{self.args.group}/{self.args.date_id}/{self.args.name}_{self.evaluator_args.kind}.csv"
            directory = os.path.dirname(file_path)
            if not os.path.exists(directory):
                os.makedirs(directory)
            file_exists = os.path.isfile(file_path)
            evaluation_round = 1
            if file_exists:
                try:
                    evaluation_round = len(pd.read_csv(file_path)) + 1
                except Exception:
                    evaluation_round = 1
            file = open(file_path, "a")

            pd.DataFrame.from_dict(results_for_logging).to_csv(
                file,
                mode='a', header=not file_exists, index=False
            )
            file.close()
            if prediction_details_for_logging is not None:
                prediction_details_for_logging.insert(2, "evaluation_round", evaluation_round)
                prediction_path = f"results/{self.args.group}/{self.args.date_id}/{self.args.name}_{self.evaluator_args.kind}_predictions.csv"
                prediction_file_exists = os.path.isfile(prediction_path)
                prediction_details_for_logging.to_csv(
                    prediction_path,
                    mode="a",
                    header=not prediction_file_exists,
                    index=False,
                )
                error_details = prediction_details_for_logging[
                    prediction_details_for_logging["error_type"].isin(["FP", "FN"])
                ]
                error_path = f"results/{self.args.group}/{self.args.date_id}/{self.args.name}_{self.evaluator_args.kind}_errors.csv"
                error_file_exists = os.path.isfile(error_path)
                error_details.to_csv(
                    error_path,
                    mode="a",
                    header=not error_file_exists,
                    index=False,
                )



        return actual_results
