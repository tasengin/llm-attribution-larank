"""Batched frozen embedding extraction for SiameseTransformer."""
from typing import List


def encode_texts_to_features(
    model,
    tokenizer,
    texts: List[str],
    device,
    max_length: int,
    batch_size: int,
    use_fp16: bool = True,
    desc: str = "Encoding",
):
    """Encode documents into frozen projection features on CPU."""
    import torch
    from tqdm import tqdm

    if len(texts) == 0:
        return torch.empty((0, 0), dtype=torch.float32)
    model.eval()
    feats = []
    autocast_enabled = use_fp16 and device.type == "cuda"
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc=desc):
            chunk = [str(t) for t in texts[i:i + batch_size]]
            tok = tokenizer(
                chunk,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = tok["input_ids"].to(device, non_blocking=True)
            attention_mask = tok["attention_mask"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=autocast_enabled):
                cls = model.encode(input_ids, attention_mask)
                feat = model.feature_extractor(cls)
            feats.append(feat.float().cpu())
    return torch.cat(feats, dim=0)
