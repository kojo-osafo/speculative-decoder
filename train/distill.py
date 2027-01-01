"""Distillation: the loss, and one training update."""

import torch


def distill_loss(student_logits, top_ids, top_probs):
    """Mean KL divergence from the teacher's odds to the student's, as one number (a 0-D tensor).

    student_logits: [n, vocabulary], for n positions.
    top_ids, top_probs: [n, 64], the teacher's likeliest tokens and their probabilities.
    Everything outside those tokens is treated as one extra "rest" token.
    """
    student_log_odds_all = torch.log_softmax(student_logits, dim=-1)
    student_log_odds = student_log_odds_all.gather(-1, top_ids)

    kl_loss = (top_probs * (torch.log(top_probs) - student_log_odds)).sum(dim=1)

    teacher_rests = (1 - top_probs.sum(dim=1)).clamp(min=1e-6)
    student_rests = (1 - student_log_odds.exp().sum(dim=1)).clamp(min=1e-6)
    kl_loss_rests = teacher_rests * (torch.log(teacher_rests) - torch.log(student_rests))

    return (kl_loss + kl_loss_rests).mean()


def answer_logits(model, example):
    """The model's logits for each token of the answer, shaped [answer length, vocabulary]."""
    ids = torch.tensor([example["ids"]], device=model.device)
    length = ids.shape[1] - example["start"]
    with torch.autocast(model.device.type, dtype=torch.float16, enabled=model.device.type == "cuda"):
        logits = model(ids, use_cache=False, logits_to_keep=length + 1).logits
    return logits[0, :-1].float()  # the logits at each position predict the token after it


def update(model, examples, optimizer, scaler):
    """One training step on a list of examples. Returns the average loss as a plain number."""
    optimizer.zero_grad()
    total = 0

    for example in examples:
        student_logits = answer_logits(model, example)
        kl_loss = distill_loss(student_logits, example["top_ids"], example["top_probs"])
        avg_loss = kl_loss / len(examples)

        scaler.scale(avg_loss).backward()
        total += avg_loss.item()

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    return total
