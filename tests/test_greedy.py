"""The decoder must return exactly what ordinary generation returns, on pretend models that expose cache mistakes."""

import torch

from decoder.greedy import plain_greedy, speculative_greedy


class PretendModel:
    """Predicts a fixed function of the cached tokens. disagree=n makes it differ about 1 time in n."""
    VOCAB = 50

    def __init__(self, disagree=0):
        self.disagree = disagree
        self.tokens, self.step_sizes = [], []

    def prefill(self, ids):
        self.tokens, self.step_sizes = ids[0].tolist(), []

    def step(self, ids):
        assert ids.ndim == 2 and ids.shape[0] == 1 and ids.shape[1] > 0, f"Expected shape [1, n], got {list(ids.shape)}"
        self.step_sizes.append(ids.shape[1])
        logits = torch.zeros(1, ids.shape[1], self.VOCAB)
        for i, token in enumerate(ids[0].tolist()):
            self.tokens.append(token)
            mix = 7
            for t in self.tokens:
                mix = (mix * 31 + t + 1) % 1_000_003
            differs = self.disagree and mix % self.disagree == 0
            logits[0, i, (mix + bool(differs)) % self.VOCAB] = 1
        return logits

    def rollback(self, n):
        assert 0 <= n <= len(self.tokens), f"Can't roll back {n} of {len(self.tokens)} tokens"
        if n:
            del self.tokens[-n:]


def expected_output(prompt_ids, max_new_tokens, eos_ids):
    model, tokens = PretendModel(), prompt_ids[0].tolist()
    for _ in range(max_new_tokens):
        model.prefill(torch.tensor([tokens[:-1]], dtype=torch.long))
        tokens.append(model.step(torch.tensor([tokens[-1:]]))[0, -1].argmax().item())
        if tokens[-1] in eos_ids:
            break
    return tokens


PROMPT = torch.tensor([[3, 14, 15, 9, 2, 6]])
NO_EOS = expected_output(PROMPT, 40, [])
# For each number of new tokens, stop on the token that lands there.
CASES = [(n, []) for n in (1, 2, 5, 40)] + [(40, [NO_EOS[6 + i]]) for i in range(8)]


def test_plain_greedy():
    for limit, eos in CASES:
        model = PretendModel()
        got = plain_greedy(model, PROMPT, limit, eos)
        assert got[0].tolist() == expected_output(PROMPT, limit, eos), f"Wrong output for max_new_tokens={limit}, eos_ids={eos}"
        assert set(model.step_sizes) == {1}, f"step() should read one token at a time, but it read {model.step_sizes}. This makes the real baseline slow."


def test_speculative_greedy():
    for disagree in (0, 1, 2, 3, 5):  # 0: the draft is always right, 1: always wrong
        for k in (1, 2, 4):
            for limit, eos in CASES:
                target, draft = PretendModel(), PretendModel(disagree)
                ids, accepted = speculative_greedy(target, draft, PROMPT, limit, k, eos)
                where = f"disagree={disagree}, k={k}, max_new_tokens={limit}, eos_ids={eos}"
                want = expected_output(PROMPT, limit, eos)
                assert ids[0].tolist() == want, f"Wrong output for {where}"
                assert target.step_sizes == [k + 1] * len(accepted), f"The target should read k + 1 tokens once per round: {where}"
                assert set(draft.step_sizes) == {1}, f"The draft should read one token at a time: {where}"
                assert all(0 <= a <= k for a in accepted), f"Accepted counts must be 0 to k: {where}"
                new = len(want) - PROMPT.shape[1]
                made = sum(a + 1 for a in accepted)
                assert made >= new > made - accepted[-1] - 1, f"Accepted counts don't add up, or you ran an extra round: {where}"
                if disagree == 0:
                    assert set(accepted) == {k}, f"This draft is always right, so every token should be accepted. Is the draft's cache missing one? {where}"
