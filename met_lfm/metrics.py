"""SEVIR scores using the FlowCast ensemble-mean and Gaussian CRPS protocol."""

import math

import torch
import torch.nn.functional as F


THRESHOLDS = (16, 74, 133, 160, 181, 219)
FSS_SCALES = (1, 4, 16)


def _ratio(numerator, denominator):
    # Undefined scores are excluded from cross-threshold and cross-lead means.
    return torch.where(denominator != 0, numerator / denominator, torch.nan)


def _json_scores(scores):
    """Convert undefined metrics to JSON null."""
    if isinstance(scores, dict):
        return {key: _json_scores(value) for key, value in scores.items()}
    if isinstance(scores, torch.Tensor):
        return _json_scores(scores.tolist())
    if isinstance(scores, list):
        return [_json_scores(value) for value in scores]
    return scores if math.isfinite(scores) else None


def _contingency(truth, forecast, threshold):
    truth = truth > threshold
    forecast = forecast > threshold
    dims = (0, 2, 3)
    return torch.stack(
        (
            (truth & forecast).sum(dim=dims),
            (truth & ~forecast).sum(dim=dims),
            (~truth & forecast).sum(dim=dims),
            (~truth & ~forecast).sum(dim=dims),
        ),
        dim=-1,
    )


def _fractions(binary, scale):
    if scale == 1:
        return binary
    padding = scale // 2
    # Match the FlowCast FSS box filter, including symmetric padding at even scales.
    binary = F.pad(binary, (padding, padding, padding, padding))
    return F.avg_pool2d(binary, kernel_size=scale, stride=1)


class StreamingMetrics:
    """Accumulate lead-wise sufficient statistics from finite [0, 255] VIL batches."""

    def __init__(self, lead_times, *, device):
        self.lead_times = lead_times
        self.count = 0
        self.squared_error = torch.zeros(lead_times, dtype=torch.float64, device=device)
        self.crps = torch.zeros_like(self.squared_error)
        self.pixel = torch.zeros(lead_times, len(THRESHOLDS), 4, dtype=torch.int64, device=device)
        self.pooled = torch.zeros_like(self.pixel)
        shape = (lead_times, len(THRESHOLDS), len(FSS_SCALES))
        self.fss_error = torch.zeros(shape, dtype=torch.float64, device=device)
        self.fss_reference = torch.zeros_like(self.fss_error)

    @torch.no_grad()
    def update(self, truth, members):
        """Take truth [B,T,H,W] and decoded forecasts [B,S,T,H,W]."""
        batch, lead_times, height, width = truth.shape
        if members.ndim != 5 or truth.shape != (members.shape[0], *members.shape[2:]):
            raise ValueError("Forecast members must align with the target batch and lead times.")
        if lead_times != self.lead_times:
            raise ValueError(f"Expected {self.lead_times} lead times, got {lead_times}.")

        forecast = members.mean(dim=1)
        error = forecast - truth
        dims = (0, 2, 3)
        self.count += batch * height * width
        self.squared_error += error.square().sum(dim=dims, dtype=torch.float64)

        # FlowCast fits a normal distribution to the decoded ensemble at each pixel.
        if members.shape[1] == 1:
            crps = error.abs()
        else:
            std = members.std(dim=1, unbiased=True)
            scale = std + 1e-10
            standardized = error / scale
            crps = scale * (
                standardized * torch.erf(standardized / math.sqrt(2))
                + math.sqrt(2 / math.pi) * torch.exp(-0.5 * standardized.square())
                - 1 / math.sqrt(math.pi)
            )
        self.crps += crps.sum(dim=dims, dtype=torch.float64)

        truth_pooled = F.max_pool2d(truth, kernel_size=16, stride=16)
        forecast_pooled = F.max_pool2d(forecast, kernel_size=16, stride=16)
        for index, threshold in enumerate(THRESHOLDS):
            self.pixel[:, index] += _contingency(truth, forecast, threshold)
            self.pooled[:, index] += _contingency(truth_pooled, forecast_pooled, threshold)

            truth_binary = (truth >= threshold).float().flatten(0, 1).unsqueeze(1)
            forecast_binary = (forecast >= threshold).float().flatten(0, 1).unsqueeze(1)
            for scale_index, scale in enumerate(FSS_SCALES):
                observed = _fractions(truth_binary, scale)
                predicted = _fractions(forecast_binary, scale)
                squared_error = (observed - predicted).square().reshape(batch, lead_times, -1)
                reference = (observed.square() + predicted.square()).reshape(batch, lead_times, -1)
                self.fss_error[:, index, scale_index] += squared_error.sum(dim=(0, 2), dtype=torch.float64)
                self.fss_reference[:, index, scale_index] += reference.sum(dim=(0, 2), dtype=torch.float64)

    def finalize(self):
        if not self.count:
            raise ValueError("No test windows were evaluated.")

        hits, misses, false_alarms, correct_negatives = self.pixel.to(torch.float64).unbind(dim=-1)
        pooled_hits, pooled_misses, pooled_false_alarms, _ = self.pooled.to(torch.float64).unbind(dim=-1)
        scores = {
            "csi": _ratio(hits, hits + misses + false_alarms),
            "csi_pool": _ratio(pooled_hits, pooled_hits + pooled_misses + pooled_false_alarms),
            "pod": _ratio(hits, hits + misses),
            "far": _ratio(false_alarms, hits + false_alarms),
            "hss": _ratio(
                2 * (hits * correct_negatives - misses * false_alarms),
                (hits + misses) * (misses + correct_negatives)
                + (hits + false_alarms) * (false_alarms + correct_negatives),
            ),
        }
        fss = 1 - _ratio(self.fss_error, self.fss_reference)
        fss_by_scale = fss.nanmean(dim=0).nanmean(dim=0)
        mse = self.squared_error / self.count
        crps = self.crps / self.count

        results = {
            "mse_from_mean_mean": mse.mean(),
            "mse_from_mean_t_list": mse,
            "crps_mean": crps.mean(),
            "crps_mean_scaled": crps.mean() / 255,
            "crps_t_list": crps,
            "fss_m_from_mean": fss_by_scale.nanmean(),
            "fss_m_from_mean_by_scale": dict(zip(FSS_SCALES, fss_by_scale)),
            "fss_m_from_mean_lead_time": fss.nanmean(dim=(1, 2)),
            "fss_from_mean": {
                threshold: dict(zip(FSS_SCALES, fss[:, index].nanmean(dim=0)))
                for index, threshold in enumerate(THRESHOLDS)
            },
            "fss_from_mean_lead_time_by_scale": {
                scale: fss[:, :, index].nanmean(dim=1) for index, scale in enumerate(FSS_SCALES)
            },
        }
        for name, score in scores.items():
            by_threshold = score.nanmean(dim=0)
            results[f"{name}_from_mean_m"] = by_threshold.nanmean()
            results[f"{name}_from_mean_mean"] = dict(zip(THRESHOLDS, by_threshold))
            results[f"{name}_m_from_mean_lead_time"] = score.nanmean(dim=1)
            results[f"{name}_from_mean_t_dict"] = dict(zip(THRESHOLDS, score.unbind(dim=1)))
        return _json_scores(results)
