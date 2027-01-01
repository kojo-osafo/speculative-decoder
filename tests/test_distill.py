"""Checks for the distillation loss and the training update, on tiny made-up models."""

import torch

from train.distill import answer_logits, distill_loss, update


def test_distill_loss():
    log = lambda *odds: torch.tensor([odds]).log()
    every = torch.tensor([[0, 1, 2]])
    teacher = torch.tensor([[0.7, 0.2, 0.1]])
    got = distill_loss(log(0.4, 0.4, 0.2), every, teacher)
    assert got.ndim == 0, f"Return a single number, not shape {list(got.shape)}"
    assert abs(got.item() - 0.1838) < 1e-3, f"The cat, dog and fish example should give 0.184, got {got.item():.3f}"
    same = distill_loss(log(0.7, 0.2, 0.1), every, teacher).item()
    assert abs(same) < 1e-3, f"Identical odds should give 0, got {same:.3f}"
    # Save only two of four tokens. The other two are lumped together: teacher 0.1, student 0.4.
    ids, probs = torch.tensor([[2, 0]]), torch.tensor([[0.6, 0.3]])
    got = distill_loss(log(0.4, 0.1, 0.2, 0.3), ids, probs).item()
    want = 0.6 * 1.0986 + 0.3 * -0.2877 + 0.1 * -1.3863
    assert abs(got - want) < 1e-3, f"With a rest of 0.1, expected {want:.3f}, got {got:.3f}. Check gather and the rest term"
    both = distill_loss(torch.cat([log(0.4, 0.1, 0.2, 0.3), log(0.3, 0.05, 0.6, 0.05)]), ids.repeat(2, 1), probs.repeat(2, 1)).item()
    assert abs(both - want / 2) < 1e-3, "With two positions, return the mean of the two, not the sum"
    # Training on this loss should pull the student's odds onto the teacher's.
    torch.manual_seed(0)
    goal = torch.randn(5, 8).softmax(-1)
    probs, ids = goal.topk(4)
    guess = torch.zeros(5, 8, requires_grad=True)
    optimizer = torch.optim.Adam([guess], lr=0.1)
    for _ in range(300):
        optimizer.zero_grad()
        distill_loss(guess, ids, probs).backward()
        optimizer.step()
    gap = (guess.softmax(-1).gather(-1, ids) - probs).abs().max().item()
    assert gap < 0.01, f"Training on this loss should match the teacher, but the odds are still {gap:.2f} apart"


class TinyStudent(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.table = torch.nn.Embedding(6, 6)

    def forward(self, ids, use_cache=False, logits_to_keep=0):
        return type("Output", (), {"logits": 10 * self.table(ids)[:, -logits_to_keep:]})()


def test_update():
    def example(seed):
        rng = torch.Generator().manual_seed(seed)
        ids = torch.randint(0, 6, (9,), generator=rng).tolist()
        probs, top = torch.randn(6, 6, generator=rng).softmax(-1).topk(3)
        return {"ids": ids, "start": 3, "top_ids": top, "top_probs": probs}
    examples, scaler = [example(s) for s in range(4)], torch.amp.GradScaler("cpu", init_scale=1024.0)
    yours, reference = TinyStudent(), TinyStudent()
    optimizer = torch.optim.SGD(yours.parameters(), lr=1.0)
    for _ in range(2):  # twice, to catch gradients that were never cleared
        before = [p.detach().clone() for p in yours.parameters()]
        reference.load_state_dict(yours.state_dict())
        loss = sum(distill_loss(answer_logits(reference, e), e["top_ids"], e["top_probs"]) for e in examples) / len(examples)
        reference.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        got = update(yours, examples, optimizer, scaler)
        assert isinstance(got, float), "Return a plain number: add up loss.item(), not loss"
        assert abs(got - loss.item()) < 1e-4, f"Expected an average loss of {loss.item():.4f}, got {got:.4f}"
        for old, new, ref in zip(before, yours.parameters(), reference.parameters()):
            assert not torch.equal(old, new), "The weights didn't change. Did you call scaler.step(optimizer)?"
            assert torch.allclose(new, old - ref.grad, atol=1e-4), "The weights changed by the wrong amount. Check zero_grad, the division and the clipping"
