"""Sampling: ordinary, and with speculative decoding that keeps the target's odds."""

import torch


def to_probs(logits, temperature):
    """Turn logits into probabilities. A lower temperature favours the likeliest tokens more."""
    return (logits.float() / temperature).softmax(-1)


def sample(weights, rng):
    """Pick one index at random from a 1-D tensor of weights. They don't need to add up to 1."""
    return torch.multinomial(weights, 1, generator=rng).item()


def uniform(rng):
    """A random number from 0 to 1."""
    return torch.rand(1, generator=rng, device=rng.device).item()


@torch.no_grad()
def plain_sample(model, prompt_ids, max_new_tokens, eos_ids, temperature, rng):
    """Ordinary sampling, as the baseline."""
    model.prefill(prompt_ids[:, :-1])
    newest, tokens = prompt_ids[:, -1:], []
    while len(tokens) < max_new_tokens:
        tokens.append(sample(to_probs(model.step(newest)[0, -1], temperature), rng))
        if tokens[-1] in eos_ids:
            break
        newest = torch.tensor([[tokens[-1]]], device=prompt_ids.device)
    return torch.cat([prompt_ids, torch.tensor([tokens], device=prompt_ids.device)], dim=1)


def verify(p, q, guesses, rng):
    """Return (count, next_token).

    p: target probabilities, shaped [k + 1, vocabulary]. Row i is for the position of guess i.
    q: draft probabilities, shaped [k, vocabulary].
    guesses: a list of k token numbers, each sampled from its row of q.
    count: how many guesses were accepted before the first rejection (0 to k).
    next_token: the replacement, or the extra token if every guess was accepted.
    """
    count = 0

    for guess, token in enumerate(guesses):
        prob = min(1, p[guess, token] / q[guess, token])

        # use uniform to accept or reject
        if uniform(rng) > prob:  # reject
            weights = (p[guess] - q[guess]).clamp(min=0)
            next_token = sample(weights, rng)
            break

        count = count + 1

    if count == len(guesses):
        next_token = sample(p[count], rng)

    return count, next_token


@torch.no_grad()
def speculative_sample(target, draft, prompt_ids, max_new_tokens, k, eos_ids, temperature, rng):
    """Return (ids, accepted), like speculative_greedy, but sampling at the given temperature."""
    target.prefill(prompt_ids[:, :-1])
    draft.prefill(prompt_ids[:, :-1])

    next_token = prompt_ids[:, -1:]
    accepted = []
    initial_length = prompt_ids.shape[1]

    while prompt_ids.shape[1] - initial_length < max_new_tokens:
        draft_tokens = next_token
        draft_next = draft.step(next_token)
        q_rows = []

        for _ in range(k):
            draft_next_probs = to_probs(draft_next[0, -1], temperature)
            q_rows.append(draft_next_probs)

            sample_id = sample(draft_next_probs, rng)
            next_id = torch.tensor([[sample_id]], device=prompt_ids.device)
            draft_tokens = torch.cat([draft_tokens, next_id], dim=1)
            draft_next = draft.step(next_id)

        q = torch.stack(q_rows)
        guesses = draft_tokens[:, 1:]
        target_logits = target.step(draft_tokens)
        p = to_probs(target_logits[0], temperature)

        count, next_sample = verify(p, q, guesses[0].tolist(), rng)
        accepted.append(count)

        next_token = torch.tensor([[next_sample]], device=prompt_ids.device)
        prompt_ids = torch.cat([prompt_ids, guesses[:, :count], next_token], dim=1)

        # rollback
        target.rollback(k - count)
        draft.rollback(k - count)

        # eos check, on this round's tokens only
        for i in range(count + 1, 0, -1):
            if prompt_ids[:, prompt_ids.shape[1] - i] in eos_ids:
                prompt_ids = prompt_ids[:, : prompt_ids.shape[1] - i + 1]
                return prompt_ids[:, : initial_length + max_new_tokens], accepted

    # trim, because the last round can overshoot
    return prompt_ids[:, : initial_length + max_new_tokens], accepted
