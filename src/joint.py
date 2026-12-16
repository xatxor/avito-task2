"""Listwise extraction: score competing offers alongside an explicit no-answer token."""
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from gpu_train import CATEGORIES, RUNS, inputs, score


def pack(rows, tokenizer, max_length=288, max_candidates=7):
    """A long dialogue can span chunks. Each candidate keeps its original global index."""
    data, labels, owners = [], [], []
    mask = tokenizer.mask_token_id
    sep = tokenizer.sep_token_id

    def tokenize(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prefixes = [[tokenizer.cls_token_id] + tokenize("Цена покупателя. " + c + ".") for c in CATEGORIES]
    buyer = tokenize("Покупатель:")
    for dialog, (v, _, positive, contexts) in enumerate(rows):
        for offset in range(0, len(contexts), max_candidates):
            chunk = contexts[offset:offset+max_candidates]
            ids = prefixes[v].copy()
            starts, ends, indices = [], [], []
            capacity = (max_length-len(ids)) // len(chunk)
            for j, (before, left, raw, right, after) in enumerate(chunk):
                amount = tokenize(raw)[:12]
                room = capacity - len(buyer) - len(amount) - 5
                # Spend most tokens on the buyer's own turn. Preserve both markers.
                left_ids = tokenize(left)[-max(1, int(room*0.36)):]
                right_ids = tokenize(right)[:int(room*0.36)]
                spare = room-len(left_ids)-len(right_ids)
                next_ids = tokenize(after)[:min(64, round(spare*0.65))]
                n_before = min(45, spare-len(next_ids))
                before_ids = tokenize(before)[-n_before:] if n_before else []
                ids.extend(before_ids + [sep] + buyer + left_ids)
                starts.append(len(ids))
                ids.extend([mask] + amount)
                ends.append(len(ids))
                ids.extend([mask] + right_ids + [sep] + next_ids + [sep])
                indices.append(len(labels))
                owners.append(dialog)
                labels.append(positive[offset+j])
            assert len(ids) <= max_length
            data.append((ids, starts, ends, indices))
    return data, np.array(labels), np.array(owners)


def collate(items, labels, pad, device):
    length = math.ceil(max(len(r[0]) for r in items)/8)*8
    width = max(len(r[3]) for r in items)
    ids = np.full((len(items), length), pad, dtype=np.int64)
    bounds = np.zeros((len(items), width, 2), dtype=np.int64)
    idx = np.full((len(items), width), -1, dtype=np.int64)
    for i, (seq, starts, ends, indices) in enumerate(items):
        ids[i, :len(seq)] = seq
        bounds[i, :len(starts), 0] = starts
        bounds[i, :len(ends), 1] = ends
        idx[i, :len(indices)] = indices
    valid = idx >= 0
    targets = labels[idx] * valid
    arrays = ids, (ids != pad).astype(np.int64), bounds, valid, targets
    return [torch.as_tensor(x, device=device) for x in arrays], idx


class JointPrice(nn.Module):
    def __init__(self, model_id):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.15)
        self.offer = nn.Linear(2*hidden, 1)
        self.none = nn.Linear(hidden, 1)

    def forward(self, ids, attention, bounds, valid, targets):
        encoded = self.encoder(input_ids=ids, attention_mask=attention).last_hidden_state
        batch = torch.arange(len(ids), device=ids.device)[:, None]
        pairs = torch.cat([encoded[batch, bounds[:,:,0]], encoded[batch, bounds[:,:,1]]], dim=-1)
        offers = self.offer(self.dropout(pairs)).squeeze(-1).float().masked_fill(~valid, -1e4)
        none = self.none(self.dropout(encoded[:,0])).float()
        logits = torch.cat([none, offers], dim=1)
        correct = torch.cat([targets.sum(1, keepdim=True) == 0, targets.bool()], dim=1)
        # Sum the probability mass of all exact mentions of the gold string.
        loss = torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~correct, -1e4), 1)
        return loss.mean(), torch.softmax(logits, dim=1)[:,1:]


def blocks(packed, size, training):
    items = packed[0].copy()
    if training:
        random.shuffle(items)
    items.sort(key=lambda x: len(x[0]) // 24)
    result = [items[i:i+size] for i in range(0, len(items), size)]
    if training:
        random.shuffle(result)
    return result


@torch.inference_mode()
def infer(model, packed, size, pad, device):
    model.eval()
    probs = np.full(len(packed[1]), np.nan, dtype=np.float32)
    for block in blocks(packed, size, False):
        tensors, indices = collate(block, packed[1], pad, device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            _, values = model(*tensors)
        valid = indices >= 0
        probs[indices[valid]] = values.cpu().numpy()[valid]
    assert np.isfinite(probs).all()
    return probs


def train_joint(name, seed=21, smoke=False, fold=None, refit=False):
    checkpoint, size, lr, epochs, _ = RUNS[name]
    size = min(32, max(4, size//2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.manual_seed(seed)
    random.seed(seed)
    if not amp:
        torch.set_num_threads(4)
    train, val, test = inputs()
    suffix = f"joint_{name}_{seed}"
    if refit:
        assert not smoke and fold is None
        train = train + val
        val = []
        suffix += "_full"
    if smoke:
        train, val, test = train[:90], val[:80], test[:80]
        suffix += "_smoke"
        epochs = 1
    original = val
    if fold is not None:
        from sklearn.model_selection import StratifiedKFold
        groups = [2*r[0]+r[1] for r in train]
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        fit, held = list(cv.split(groups, groups))[fold]
        val = [train[i] for i in held]
        train = [train[i] for i in fit]
        suffix += f"_fold{fold}"
    print("Starting", suffix, device, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = JointPrice(checkpoint).to(device)
    pad = tokenizer.pad_token_id
    training, validation, testing = [pack(rows, tokenizer) for rows in (train, val, test)]
    if fold is not None:
        external = pack(original, tokenizer)
    print("Candidates", len(training[1]), len(validation[1]), len(testing[1]), flush=True)
    accumulate = max(1, round(24/size))
    steps = math.ceil(len(blocks(training, size, False))/accumulate) * epochs
    opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": lr},
                             {"params": model.offer.parameters(), "lr": lr*5},
                             {"params": model.none.parameters(), "lr": lr*5}], weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(opt, int(steps*0.08), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    directory = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("work/predictions")
    for epoch in range(1, epochs+1):
        started = time.monotonic()
        model.train()
        losses = []
        batches = blocks(training, size, True)
        for j, block in enumerate(batches, 1):
            tensors, _ = collate(block, training[1], pad, device)
            with torch.autocast(device.type, enabled=amp):
                loss, _ = model(*tensors)
            scaler.scale(loss / accumulate).backward()
            losses.append(loss.detach())
            if j % accumulate == 0 or j == len(batches):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale:
                    schedule.step()
                opt.zero_grad(set_to_none=True)
        val_p = infer(model, validation, 2*size, pad, device)
        test_p = infer(model, testing, 2*size, pad, device)
        extra = {}
        if fold is not None:
            extra.update(held=held, external=infer(model, external, 2*size, pad, device),
                         external_owner=external[2])
        np.savez_compressed(directory/f"{suffix}_e{epoch}.npz", val=val_p, test=test_p,
                            val_owner=validation[2], test_owner=testing[2], **extra)
        if refit:
            print(suffix, epoch, "test scores saved", len(test_p), flush=True)
            continue
        print(suffix, epoch, "loss", float(torch.stack(losses).mean()),
              "scores", score(val, (None, None, *validation[1:]), val_p),
              "seconds", round(time.monotonic()-started), flush=True)
