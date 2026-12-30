"""Sampling can't be checked word for word, so compare how often each result appears with the exact odds."""

import torch

from decoder.sampling import sample, speculative_sample, to_probs, verify


def compare(counts, exact, runs, what):
    """Fail if the observed counts are too far from the exact probabilities to be luck."""
    impossible = [o for o in counts if exact.get(o, 0) == 0]
    assert not impossible, f"{what}: got results that should never happen, such as {impossible[0]}"
    likely = {o: pr for o, pr in exact.items() if pr * runs >= 5}
    score = sum((counts.get(o, 0) - pr * runs) ** 2 / (pr * runs) for o, pr in likely.items())
    limit = len(likely) + 6 * (2 * len(likely)) ** 0.5
    worst = max(likely, key=lambda o: abs(counts.get(o, 0) / runs - likely[o]))
    assert score < limit, (f"{what}: the odds are off. Example: {worst} came up {counts.get(worst, 0) / runs:.1%} "
                           f"of the time, but should be {exact[worst]:.1%}")


def test_verify(runs=8000):
    rng = torch.Generator().manual_seed(0)
    p = torch.tensor([[0.5, 0.3, 0.2, 0.0], [0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.1, 0.4]])
    q = torch.tensor([[0.2, 0.2, 0.3, 0.3], [0.4, 0.3, 0.2, 0.1]])
    counts = {}
    for _ in range(runs):
        guesses = [sample(row, rng) for row in q]
        count, token = verify(p, q, guesses, rng)
        assert 0 <= count <= 2, f"count should be 0 to 2, got {count}"
        result = (count, *guesses[:count], int(token))
        counts[result] = counts.get(result, 0) + 1
    # Exact odds, worked out from the rule in part 2.
    exact = {}
    accept, rest = torch.minimum(p[:2], q), (p[:2] - q).clamp(min=0)
    for t in range(4):
        exact[(0, t)] = rest[0, t].item()
        for a in range(4):
            exact[(1, a, t)] = (accept[0, a] * rest[1, t]).item()
            for b in range(4):
                exact[(2, a, b, t)] = (accept[0, a] * accept[1, b] * p[2, t]).item()
    compare(counts, exact, runs, "verify")
    for _ in range(200):  # when both models agree, nothing should be rejected
        assert verify(p, p[:2], [sample(row, rng) for row in p[:2]], rng)[0] == 2, "Identical models should never reject"


class PretendSampler:
    """A tiny model whose odds depend on every token in its cache, so cache mistakes show up."""
    VOCAB = 3

    def __init__(self, seed):
        self.seed, self.known, self.tokens, self.step_sizes = seed, {}, [], []

    def logits_after(self, tokens):
        key = tuple(tokens)
        if key not in self.known:
            mix = self.seed
            for t in key:
                mix = (mix * 31 + t + 1) % 1_000_003
            self.known[key] = torch.randn(self.VOCAB, generator=torch.Generator().manual_seed(mix)) * 1.5
        return self.known[key]

    def prefill(self, ids):
        self.tokens, self.step_sizes = ids[0].tolist(), []

    def step(self, ids):
        assert ids.ndim == 2 and ids.shape[0] == 1 and ids.shape[1] > 0, f"Expected shape [1, n], got {list(ids.shape)}"
        self.step_sizes.append(ids.shape[1])
        rows = []
        for token in ids[0].tolist():
            self.tokens.append(token)
            rows.append(self.logits_after(self.tokens))
        return torch.stack(rows)[None]

    def rollback(self, n):
        assert 0 <= n <= len(self.tokens), f"Can't roll back {n} of {len(self.tokens)} tokens"
        if n:
            del self.tokens[-n:]


def exact_odds(model, prompt, length, eos_ids, temperature):
    odds, finished = {(): 1.0}, {}
    for _ in range(length):
        longer = {}
        for text, chance in odds.items():
            probs = to_probs(model.logits_after(prompt + list(text)), temperature).tolist()
            for token, pr in enumerate(probs):
                (finished if token in eos_ids else longer)[text + (token,)] = chance * pr
        odds = longer
    return {**finished, **odds}


def test_speculative_sample(runs=2500):
    prompt, temperature = [2, 0, 1], 0.7
    for k, eos_ids in ((1, []), (2, []), (4, []), (2, [1])):
        rng, counts = torch.Generator().manual_seed(k), {}
        target, draft = PretendSampler(11), PretendSampler(22)
        for _ in range(runs):
            ids, accepted = speculative_sample(target, draft, torch.tensor([prompt]), 4, k, eos_ids, temperature, rng)
            assert target.step_sizes == [k + 1] * len(accepted), "The target should read k + 1 tokens once per round"
            assert set(draft.step_sizes) == {1}, "The draft should read one token at a time"
            assert all(0 <= a <= k for a in accepted), "Accepted counts must be 0 to k"
            assert draft.tokens == target.tokens[:len(draft.tokens)], "The two caches don't match, so one of them still holds rejected tokens. Check both rollbacks"
            result = ids[0].tolist()
            assert result[:3] == prompt, "The output should start with the prompt"
            counts[tuple(result[3:])] = counts.get(tuple(result[3:]), 0) + 1
        compare(counts, exact_odds(target, prompt, 4, eos_ids, temperature), runs, f"k={k}, eos_ids={eos_ids}")
        same = PretendSampler(11)
        for _ in range(50):
            _, accepted = speculative_sample(target, same, torch.tensor([prompt]), 12, k, [], temperature, rng)
            assert set(accepted) == {k}, "Identical models should never reject. Check both caches and temperatures"
