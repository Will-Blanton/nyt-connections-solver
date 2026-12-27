"""Training primitives for the selected candidate-local GINE baseline.

Only pretrained Qwen vectors are frozen. There is no curriculum, transferred
adapter, auxiliary contrastive task, scheduler, or checkpoint selection on test.
"""
import itertools
import math
import random
from collections import Counter
from time import perf_counter

import numpy as np
import torch

from .graph_models import StandaloneCandidateGINE


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def validate_splits(splits):
    """Require explicit, nonoverlapping puzzle-date splits; never infer from CSV."""
    if set(splits) != {'train', 'val', 'test'} or not splits['train']:
        raise ValueError('Require train/val/test date lists and a nonempty train split')
    seen = set()
    for dates in splits.values():
        if not isinstance(dates, list) or not all(isinstance(d, str) for d in dates):
            raise ValueError('Split dates must be lists of strings')
        if len(set(dates)) != len(dates) or seen.intersection(dates):
            raise ValueError('Split dates repeat or overlap')
        seen.update(dates)


def candidate_artifacts():
    """Enumerate quartets and labels for canonical 8/12/16-word states."""
    artifacts = {}
    for size in (2, 3, 4):
        candidates = list(itertools.combinations(range(size * 4), 4))
        positives = {tuple(range(group * 4, group * 4 + 4)) for group in range(size)}
        artifacts[size] = {
            'idx': torch.tensor(candidates, dtype=torch.long),
            'y': torch.tensor([c in positives for c in candidates], dtype=torch.bool),
        }
    return artifacts


def mixed_state_schedule(seed, updates):
    """Shuffle each block of 2/3/4-group states; equal exposure from the start."""
    if updates < 3 or updates % 3:
        raise ValueError('Updates must be positive and divisible by three')
    rng = random.Random(seed)
    schedule = []
    for _ in range(updates // 3):
        block = [2, 3, 4]
        rng.shuffle(block)
        schedule.extend(block)
    return schedule


def probability_mass_with_floor(scores, relevance, *, weight=.1, beta=.1):
    """Negative log total correct mass plus the selected small positive floor.

    Each correct candidate gets a log-probability shortfall penalty only below
    beta / number_of_correct_candidates. This is the final baseline loss.
    """
    if not math.isfinite(weight) or weight < 0 or not math.isfinite(beta) or not 0 < beta < 1:
        raise ValueError('Require finite nonnegative weight and 0 < beta < 1')
    logits = scores.squeeze(-1).float() if scores.ndim == 3 else scores.float()
    positive = relevance.unsqueeze(0).expand_as(logits) if relevance.ndim == 1 else relevance
    if logits.ndim != 2 or positive.shape != logits.shape or positive.dtype != torch.bool:
        raise ValueError('Expected boolean candidate labels matching batch logits')
    counts = positive.sum(dim=1)
    if not (counts > 0).all():
        raise ValueError('Every training state needs at least one positive candidate')
    log_probs = logits.log_softmax(dim=1)
    mass = -torch.logsumexp(log_probs.masked_fill(~positive, -torch.inf), dim=1)
    if weight == 0:
        return mass.mean()
    log_floor = math.log(beta) - counts.float().log()
    shortfall = torch.clamp_min(log_floor[:, None] - log_probs, 0.)
    penalty = torch.where(positive, shortfall, 0.).sum(dim=1) / counts
    return (mass + weight * penalty).mean()


def peel_off_artifacts(base_artifacts=None):
    """Augment candidate_artifacts() with disjoint bitmasks and exact 8-word bipartitions."""
    artifacts = candidate_artifacts() if base_artifacts is None else base_artifacts
    augmented = {}
    for size in (2, 3, 4):
        idx = artifacts[size]['idx']
        y = artifacts[size]['y']
        pos_idx = y.nonzero(as_tuple=False).squeeze(-1)
        cand_mask = (1 << idx).sum(dim=-1).to(torch.long)
        pos_mask = cand_mask[pos_idx]
        mask_to_cand = {int(m): c for c, m in enumerate(cand_mask.tolist())}

        pair_lookup = torch.full((size, size), -1, dtype=torch.long)
        bipart_list = []
        for pair_id, (a, b) in enumerate(itertools.combinations(range(size), 2)):
            pair_lookup[a, b] = pair_id
            pair_lookup[b, a] = pair_id
            union_mask = int((pos_mask[a] | pos_mask[b]).item())
            true_pair = (min(int(pos_idx[a]), int(pos_idx[b])), max(int(pos_idx[a]), int(pos_idx[b])))
            wrong_pairs = []
            seen = {true_pair}
            for c, cm in enumerate(cand_mask.tolist()):
                if (cm & ~union_mask) == 0:
                    comp_c = mask_to_cand[union_mask ^ cm]
                    pair = (min(c, comp_c), max(c, comp_c))
                    if pair not in seen:
                        seen.add(pair)
                        wrong_pairs.append(pair)
            if len(wrong_pairs) != 34:
                raise ValueError(f'Expected 34 wrong 8-word bipartitions, got {len(wrong_pairs)}')
            bipart_list.append(torch.tensor([true_pair] + sorted(wrong_pairs), dtype=torch.long))

        augmented[size] = {
            **artifacts[size],
            'pos_idx': pos_idx,
            'cand_mask': cand_mask,
            'pos_mask': pos_mask,
            'pair_lookup': pair_lookup,
            'bipart_pairs': torch.stack(bipart_list, dim=0),
        }
    return augmented


def peel_off_plackett_luce(scores, state_art, *, floor_weight=0.1, floor_beta=0.1, bipart_weight=0.25):
    """Confidence-ordered sequential peel-off Plackett-Luce loss plus final 8-word bipartition sum loss.

    Orders true groups by the model's current scores g_(1) >= ... >= g_(m), then at each
    step t = 0 .. m-2 masks out all quartets overlapping already-peeled groups g_(1)..g_(t)
    and requires remaining true groups to win the conditional softmax over surviving disjoint
    quartets (1820 -> 495 -> 70), plus an exact 35-bipartition sum term on the final 8 words.
    """
    if not math.isfinite(floor_weight) or floor_weight < 0 or not math.isfinite(floor_beta) or not 0 < floor_beta < 1:
        raise ValueError('Require finite nonnegative floor_weight and 0 < floor_beta < 1')
    if not math.isfinite(bipart_weight) or bipart_weight < 0:
        raise ValueError('Require finite nonnegative bipart_weight')
    logits = scores.squeeze(-1).float() if scores.ndim == 3 else scores.float()
    pos_idx = state_art['pos_idx']
    cand_mask = state_art['cand_mask']
    pos_mask = state_art['pos_mask']
    m = int(pos_idx.numel())
    if logits.ndim != 2 or logits.shape[1] != cand_mask.numel() or m < 2:
        raise ValueError('Invalid candidate logits or peel-off state artifacts')

    pos_scores = logits[:, pos_idx]  # (B, m)
    order = pos_scores.detach().argsort(dim=-1, descending=True)  # (B, m)
    ordered_pos_idx = pos_idx[order]    # (B, m)
    ordered_pos_mask = pos_mask[order]  # (B, m)

    total_peel = logits.new_zeros(logits.shape[0])
    for t in range(m - 1):
        if t == 0:
            masked_logits = logits
        else:
            peeled_mask = ordered_pos_mask[:, :t].sum(dim=-1, keepdim=True)  # (B, 1)
            surviving = (cand_mask.unsqueeze(0) & peeled_mask) == 0          # (B, C)
            masked_logits = logits.masked_fill(~surviving, -torch.inf)
        step_lp = masked_logits.log_softmax(dim=-1)
        rem_lp = step_lp.gather(1, ordered_pos_idx[:, t:])  # (B, m - t)
        step_loss = -torch.logsumexp(rem_lp, dim=-1)
        if floor_weight > 0:
            k_t = m - t
            log_floor = math.log(floor_beta) - math.log(k_t)
            shortfall = torch.clamp_min(log_floor - rem_lp, 0.0).sum(dim=-1) / k_t
            step_loss = step_loss + floor_weight * shortfall
        total_peel = total_peel + step_loss

    loss = (total_peel / (m - 1)).mean()
    if bipart_weight > 0:
        pair_ids = state_art['pair_lookup'][order[:, m - 2], order[:, m - 1]]  # (B,)
        pairs = state_art['bipart_pairs'][pair_ids]                            # (B, 35, 2)
        pair_scores = 0.5 * (logits.gather(1, pairs[:, :, 0]) + logits.gather(1, pairs[:, :, 1]))
        bipart_loss = -pair_scores.log_softmax(dim=-1)[:, 0].mean()
        loss = loss + bipart_weight * bipart_loss
    return loss


def build_model(config, group_idx, seed):
    seed_everything(seed)
    model = StandaloneCandidateGINE(group_idx=group_idx, **config)
    for module in (model.input_norm, model.proj, model.edge_encoder, model.group_readout):
        if not all(p.requires_grad for p in module.parameters()):
            raise ValueError('Baseline requires all active learned layers to be trainable')
    return model


def train_fixed(model, loaders, artifacts, device, *, seed, updates, lr,
                weight_decay, floor_weight=.1, floor_beta=.1, log_every=500,
                callback=None):
    """Run a fixed budget and return final weights; no validation/test access."""
    if set(loaders) != {2, 3, 4} or any(len(loader) == 0 for loader in loaders.values()):
        raise ValueError('Require nonempty loaders for all three state sizes')
    if log_every < 1 or not math.isfinite(lr) or lr <= 0 or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('Invalid optimizer or logging settings')
    schedule = mixed_state_schedule(seed, updates)
    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=lr, weight_decay=weight_decay)
    # Matches the selected refit: gradient scaling, but no autocast.
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')
    labels = {s: {k: v.to(device) for k, v in a.items()} for s, a in artifacts.items()}
    iterators = {s: iter(loader) for s, loader in loaders.items()}
    history = []
    running = count = 0
    started = perf_counter()
    for step, size in enumerate(schedule, 1):
        try:
            batch = next(iterators[size])
        except StopIteration:
            iterators[size] = iter(loaders[size])
            batch = next(iterators[size])
        model.train()
        optimizer.zero_grad(set_to_none=True)
        scores = model(batch['x'].to(device), group_idx=labels[size]['idx'],
                       edge_features=batch['edge_features'].to(device))
        loss = probability_mass_with_floor(scores, labels[size]['y'],
                                           weight=floor_weight, beta=floor_beta)
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite training loss at update {step}')
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running += loss.item()
        count += 1
        if step % log_every == 0 or step == updates:
            row = dict(update=step, train_loss=running/count, lr=lr,
                       seconds=perf_counter()-started)
            history.append(row)
            print(f"Update {step}/{updates} | train loss {row['train_loss']:.4f}", flush=True)
            if callback is not None:
                callback(row)
            running = count = 0
            started = perf_counter()
    return model.cpu().eval(), dict(
        updates_ran=updates, history=history, state_updates=dict(Counter(schedule)),
        checkpoint_rule='final fixed update; no validation or test selection',
        loss='probability_mass_with_floor', floor_weight=floor_weight, floor_beta=floor_beta)
