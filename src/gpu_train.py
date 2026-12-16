"""Train buyer-price classifiers. Only candidate scores leave the private notebook."""
import gc
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("USE_TF", "0")
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

CATEGORIES = ("товары", "транспорт", "недвижимость", "услуги")
RUNS = {"roberta": ("ai-forever/ruRoberta-large", 8, 1e-5, 3, 224)}


def inputs():
    path = Path("work/price_contexts.json")
    if not path.exists():
        path = next(Path("/kaggle/input").rglob("price_contexts.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def encode(rows, tokenizer, limit):
    # Put the marked turn first to retain both boundaries after truncation.
    texts, labels, owners = [], [], []
    marker = tokenizer.mask_token
    for i, (category, _, answers, contexts) in enumerate(rows):
        for y, (prev, left, raw, right, following) in zip(answers, contexts, strict=True):
            head = f"{CATEGORIES[category]}. Покупатель: {left[-130:]} {marker} {raw} {marker} {right[:130]}"
            texts.append(f"{head} | Далее: {following} | До этого: {prev}")
            labels.append(y)
            owners.append(i)
    ids, positions = [], []
    for start in range(0, len(texts), 1024):
        batch = tokenizer(texts[start:start+1024], max_length=limit, truncation=True)["input_ids"]
        for seq in batch:
            hits = [j for j, token in enumerate(seq) if token == tokenizer.mask_token_id]
            positions.append((hits[0], hits[1]) if len(hits) >= 2 else (0, 0))
            ids.append(seq)
    return ids, np.array(positions), np.array(labels), np.array(owners)


class PriceModel(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(checkpoint)
        size = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(size * 3, 1))

    def forward(self, ids, attention, positions):
        hidden = self.encoder(input_ids=ids, attention_mask=attention).last_hidden_state
        rows = torch.arange(len(ids), device=ids.device)
        start = hidden[rows, positions[:, 0]]
        end = hidden[rows, positions[:, 1]]
        return self.head(torch.cat([hidden[:, 0], start, end], dim=1)).flatten()


def batches(dataset, size, shuffle):
    ids = dataset[0]
    order = list(range(len(ids)))
    if shuffle:
        random.shuffle(order)
    order.sort(key=lambda i: len(ids[i]) // 16)
    blocks = [order[i:i+size] for i in range(0, len(order), size)]
    if shuffle:
        random.shuffle(blocks)
    return blocks


def tensors(dataset, block, pad, device):
    ids, positions, labels, _ = dataset
    length = math.ceil(max(len(ids[i]) for i in block) / 8) * 8
    array = np.full((len(block), length), pad, dtype=np.int64)
    for j, i in enumerate(block):
        array[j, :len(ids[i])] = ids[i]
    tokens = torch.as_tensor(array, device=device)
    args = (tokens, tokens.ne(pad).long(), torch.as_tensor(positions[block], device=device))
    return args, torch.as_tensor(labels[block], device=device, dtype=torch.float32)


@torch.inference_mode()
def predict(model, dataset, size, pad, device, amp):
    model.eval()
    result = np.empty(len(dataset[0]), dtype=np.float32)
    for block in batches(dataset, size, False):
        args, _ = tensors(dataset, block, pad, device)
        with torch.autocast(device.type, enabled=amp):
            logits = model(*args)
        result[block] = logits.float().sigmoid().cpu().numpy()
    assert np.isfinite(result).all()
    return result


def score(rows, dataset, probs, cutoff=0.4):
    labels, owners = dataset[2:]
    best = np.zeros(len(rows))
    matched = np.zeros(len(rows))
    for i, p, y in zip(owners, probs, labels, strict=True):
        if p > best[i]:
            best[i], matched[i] = p, y
    scores = []
    for v in range(4):
        mask = np.array([r[0] == v for r in rows])
        total = sum(r[1] for r in rows if r[0] == v)
        predicted = mask & (best >= cutoff)
        scores.append(2 * matched[predicted].sum() / max(1, total + predicted.sum()))
    return [round(float(f), 5) for f in [*scores, np.mean(scores)]]


def run(name, seed=42, smoke=False, batch_size=None, epochs=None, fold=None):
    checkpoint, size, lr, default_epochs, limit = RUNS[name]
    size = batch_size or size
    epochs = 1 if smoke else (epochs or default_epochs)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    if not amp:
        torch.set_num_threads(6)
    print(name, seed, torch.cuda.get_device_name() if amp else "CPU", flush=True)
    train, val, test = inputs()
    suffix = f"{name}_{seed}"
    original_val = val
    if fold is not None:
        from sklearn.model_selection import StratifiedKFold
        strata = [2*r[0] + r[1] for r in train]
        folds = StratifiedKFold(5, shuffle=True, random_state=42)
        fit, held = list(folds.split(strata, strata))[fold]
        val = [train[i] for i in held]
        train = [train[i] for i in fit]
        suffix += f"_fold{fold}"
    if smoke:
        train, val, test = train[:120], val[:60], test[:60]
        suffix += "_smoke"
    output = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("work/predictions")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = PriceModel(checkpoint).to(device)
    if not amp and not smoke:
        # Full embeddings have a large optimizer state on a memory-constrained CPU.
        model.encoder.get_input_embeddings().requires_grad_(False)
        suffix += "_cpu"
    encoded = [encode(rows, tokenizer, limit) for rows in (train, val, test)]
    training, validation, testing = encoded
    if fold is not None:
        external = encode(original_val, tokenizer, limit)
    print("Candidates", [len(x[0]) for x in encoded], flush=True)
    pad = tokenizer.pad_token_id
    accumulate = max(1, round(32 / size))
    steps = math.ceil(math.ceil(len(training[0]) / size) / accumulate) * epochs
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": lr},
                                   {"params": model.head.parameters(), "lr": lr * 5}], weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps*0.08), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        model.train()
        losses = []
        blocks = batches(training, size, True)
        for j, block in enumerate(blocks, 1):
            args, y = tensors(training, block, pad, device)
            with torch.autocast(device.type, enabled=amp):
                loss = criterion(model(*args), y)
            scaler.scale(loss / accumulate).backward()
            losses.append(loss.detach().float())
            if j % accumulate == 0 or j == len(blocks):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    schedule.step()
                optimizer.zero_grad(set_to_none=True)
            if j % 200 == 0:
                print(epoch, j, "/", len(blocks), round(time.monotonic()-started), "sec", flush=True)
        val_p = predict(model, validation, size*2, pad, device, amp)
        test_p = predict(model, testing, size*2, pad, device, amp)
        extra = {}
        if fold is not None:
            extra["held"] = held
            extra["external"] = predict(model, external, size*2, pad, device, amp)
            extra["external_owner"] = external[3]
        np.savez_compressed(output / f"{suffix}_e{epoch}.npz", val=val_p, test=test_p,
                            val_owner=validation[3], test_owner=testing[3], **extra)
        print(suffix, epoch, "loss", float(torch.stack(losses).mean()),
              "scores", score(val, validation, val_p), "sec", round(time.monotonic()-started), flush=True)
