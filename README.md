# Speculative decoding in PyTorch

A small language model (Qwen3 0.6B) drafts several tokens, and a larger one (Qwen3 4B) checks them all in one pass. The output keeps the larger model's quality: greedy output matches it, and sampled output follows the same odds.

The training and testing was done with Google Colab, using its Tesla T4 GPU.

**Status:** the decoders work and are measured. The draft model has been trained to imitate the target. Whether that makes decoding faster hasn't been measured yet.

## Results so far

Tesla T4, 30 random GSM8K test questions and 30 random MBPP test tasks, up to 128 new tokens each. Speedup is over ordinary generation with the same compiled target model. Brackets show 95% intervals from resampling the prompts.

| Drafting 4 tokens per round | Accepted | Kept, of all drafted | Speedup |
| --- | --- | --- | --- |
| Maths, greedy | 88% | 72% | 1.87x (1.81 to 1.94) |
| Code, greedy | 85% | 66% | 1.75x (1.67 to 1.83) |
| Maths, sampling at 0.7 | 86% | 69% | 1.64x (1.57 to 1.71) |
| Code, sampling at 0.7 | 83% | 62% | 1.52x (1.43 to 1.61) |

"Accepted" is the share of checked tokens. Once one is rejected, the rest of that round is thrown away unchecked, so those count only in "Kept, of all drafted".

![Speedup by draft length, and acceptance by position](results/day4_charts.png)

- Greedy output was identical to ordinary generation in 287 of 300 runs. The other 13, from 4 prompts, split where the target's top two choices were nearly tied, which half-precision rounding can flip.
- Drafting more than 4 tokens helps maths slightly (6 tokens is 3% faster than 4) and doesn't help code (8 tokens is 6% slower than 4).
- These numbers are for one GPU, one pair of models and one prompt at a time.

## Training the draft model

The draft model was trained for 3 passes on the target's answers to 1,400 GSM8K training questions, using KL divergence on the target's 64 likeliest tokens. Both numbers below are from 100 held-back answers.

| | Held-back loss | Agreement with the target's top token |
| --- | --- | --- |
| Before | 0.2521 | 88.5% |
| After 3 passes | 0.1978 | 90.9% |

Training loss ended much lower, at 0.0485, so the model had started to memorise. Agreement isn't acceptance or speed: those still need measuring on unseen test questions, including code, which it wasn't trained on.

## Layout

- `decoder/greedy.py`: ordinary and speculative greedy generation
- `decoder/sampling.py`: the accept rule (rejection sampling) and speculative sampling
- `decoder/fast_model.py`: a compiled model with a static cache and rollback
- `train/distill.py`: the distillation loss and training update
- `tests/`: checks on small pretend models (no GPU needed)
- `bench/`: the measurement and training notebooks
- `results/`: raw numbers and charts

## Run the tests

```
pip install -r requirements.txt
pytest
```

## Scope
I wrote the generation loops, the speculative decoders, the accept rule, the distillation loss and the training update, with explanations, hints and corrections from Claude (Anthropic's AI model). Claude wrote the model wrapper, tests, benchmarks, charts and the rest of the training notebook.
