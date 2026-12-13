"""Load a pre-trained SiameseTransformer checkpoint in evaluation mode."""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from siamese_model import SiameseTransformer


def _infer_layers_from_state_dict(sd: Dict[str, torch.Tensor]) -> List[int]:
    """Infer projection MLP layer widths from feature_extractor.{0,3,6,...}.weight."""
    layer_dims = []
    idx = 0
    while True:
        key = f"feature_extractor.{idx}.weight"
        if key not in sd:
            break
        layer_dims.append(sd[key].shape[0])
        idx += 3  # Linear -> ReLU -> Dropout
    if not layer_dims:
        raise ValueError("No feature_extractor layers found in state_dict.")
    return layer_dims


def _has_classifier(sd: Dict[str, torch.Tensor]) -> bool:
    return any(k.startswith("classifier.") for k in sd)


def load_config(
    training_log: Optional[str],
    fallback_model_name: str,
    fallback_dropout: float,
) -> Dict:
    cfg = {
        "model_name": fallback_model_name,
        "dropout": fallback_dropout,
        "layers": None,
        "loss_function": None,
    }
    if training_log and Path(training_log).is_file():
        with open(training_log, encoding="utf-8") as f:
            log = json.load(f)
        c = log.get("config", {})
        cfg["model_name"] = c.get("model_name", fallback_model_name)
        cfg["dropout"] = c.get("dropout", fallback_dropout)
        cfg["layers"] = c.get("layers")
        cfg["loss_function"] = c.get("loss_function")
    return cfg


def load_siamese(
    checkpoint_path: str,
    training_log: Optional[str] = None,
    model_name: str = "bert-base-uncased",
    dropout: float = 0.15,
    device: Optional[torch.device] = None,
) -> Tuple[SiameseTransformer, Dict]:
    """Load checkpoint weights, reconstruct the model, and switch to eval mode."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]

    cfg = load_config(training_log, model_name, dropout)
    layers = cfg["layers"] or _infer_layers_from_state_dict(sd)
    has_clf = _has_classifier(sd)
    use_contrastive = not has_clf
    if cfg["loss_function"] is not None:
        use_contrastive = cfg["loss_function"] == "contrastive"

    model = SiameseTransformer(
        model_name=cfg["model_name"],
        layers=layers,
        dropout=cfg["dropout"],
        use_contrastive=use_contrastive,
    )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    critical_missing = [k for k in missing if not k.startswith("encoder.")]
    if critical_missing:
        raise RuntimeError(f"Critical missing keys while loading checkpoint: {critical_missing}")
    model.to(device).eval()

    meta = {
        "model_name": cfg["model_name"],
        "layers": layers,
        "dropout": cfg["dropout"],
        "use_contrastive": use_contrastive,
        "has_classifier": has_clf,
        "feature_dim": model.feature_dim,
        "device": str(device),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }
    return model, meta
