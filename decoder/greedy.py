"""Greedy generation: ordinary, and with speculative decoding."""

import torch


@torch.no_grad()
def plain_greedy(model, prompt_ids, max_new_tokens, eos_ids):
    """Return the prompt plus up to max_new_tokens greedy tokens, shaped [1, length].

    Stops after any token in eos_ids, and includes that token in the output.
    """
    model.prefill(prompt_ids[:, :-1])  # everything except the newest token
    next_token_logits = model.step(prompt_ids[:, -1:])  # feed the newest token to predict the next one

    for _ in range(max_new_tokens):
        next_id = next_token_logits[:, -1, :].argmax(-1, keepdim=True)
        prompt_ids = torch.cat([prompt_ids, next_id], dim=1)

        if next_id[0, 0] in eos_ids:
            break

        next_token_logits = model.step(next_id)

    return prompt_ids


@torch.no_grad()
def speculative_greedy(target, draft, prompt_ids, max_new_tokens, k, eos_ids):
    """Return (ids, accepted).

    ids: exactly what plain_greedy(target, ...) would return.
    accepted: one number per round, saying how many drafted tokens matched (0 to k).
    """
    target.prefill(prompt_ids[:, :-1])
    draft.prefill(prompt_ids[:, :-1])

    next_token = prompt_ids[:, -1:]
    accepted = []
    initial_length = prompt_ids.shape[1]

    while prompt_ids.shape[1] - initial_length < max_new_tokens:
        draft_tokens = next_token
        draft_next = draft.step(next_token)

        for _ in range(k):
            next_id = draft_next[:, -1, :].argmax(-1, keepdim=True)
            draft_tokens = torch.cat([draft_tokens, next_id], dim=1)
            draft_next = draft.step(next_id)

        guesses = draft_tokens[:, 1:]
        target_logits = target.step(draft_tokens)  # reads the newest token and k guesses, returns k + 1 predictions
        target_pred = torch.argmax(target_logits[:, :-1, :], dim=-1)
        matches = (guesses == target_pred)

        if matches.all():
            prompt_ids = torch.cat([prompt_ids, guesses], dim=1)
            accepted.append(k)
            next_token = torch.argmax(target_logits[:, -1:], dim=-1)  # a free extra token
        else:
            first_mismatch = (~matches).nonzero(as_tuple=True)[1][0].item()
            prompt_ids = torch.cat([prompt_ids, guesses[:, :first_mismatch]], dim=1)
            accepted.append(first_mismatch)
            next_token = target_pred[:, first_mismatch : first_mismatch + 1]

            # rollback
            target.rollback(k - first_mismatch)
            draft.rollback(k - first_mismatch)

        prompt_ids = torch.cat([prompt_ids, next_token], dim=1)

        # eos check, on this round's tokens only
        for i in range(accepted[-1] + 1, 0, -1):
            if prompt_ids[:, prompt_ids.shape[1] - i] in eos_ids:
                prompt_ids = prompt_ids[:, : prompt_ids.shape[1] - i + 1]
                return prompt_ids[:, : initial_length + max_new_tokens], accepted

    # trim, because the last round can overshoot
    return prompt_ids[:, : initial_length + max_new_tokens], accepted
