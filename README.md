# Speculative decoding in PyTorch

A small language model (Qwen3 0.6B) drafts several tokens, and a larger one (Qwen3 4B) checks them all in one pass. The output keeps the larger model's quality: greedy output matches it, and sampled output follows the same odds.

The training and testing was done with Google Colab, using its Tesla T4 GPU.

**Status:** the decoders work and are measured. Training the draft model to raise acceptance is next.

## Results so far

Tesla T4, 30 random GSM8K test questions and 30 random MBPP test tasks, up to 128 new tokens each. Speedup is over ordinary generation with the same compiled target model. Brackets show 95% intervals from resampling the prompts.

| Drafting 4 tokens per round | Accepted | Speedup |
| --- | --- | --- |
| Maths, greedy | 88% | 1.87x (1.81 to 1.94) |
| Code, greedy | 85% | 1.75x (1.67 to 1.83) |
| Maths, sampling at 0.7 | 86% | 1.64x (1.57 to 1.71) |
| Code, sampling at 0.7 | 83% | 1.52x (1.43 to 1.61) |

![Speedup by draft length, and acceptance by position](results/day4_charts.png)

- Greedy output was identical to ordinary generation in 287 of 300 runs. The other 13, from 4 prompts, split where the target's top two choices were nearly tied, which half-precision rounding can flip.
- Drafting more than 4 tokens helps maths slightly (6 tokens is 3% faster than 4) and doesn't help code (8 tokens is 6% slower than 4).
- These numbers are for one GPU, one pair of models and one prompt at a time.

## Layout

- `decoder/greedy.py`: ordinary and speculative greedy generation
- `decoder/sampling.py`: the accept rule (rejection sampling) and speculative sampling
- `decoder/fast_model.py`: a compiled model with a static cache and rollback
- `tests/`: checks on small pretend models (no GPU needed)
- `bench/`: the measurement notebook
- `results/`: raw numbers and charts

## Run the tests

```
pip install -r requirements.txt
pytest
```

## Scope
I wrote the generation loops, the speculative decoders and the accept rule, with explanations, hints and corrections from Claude (Anthropic's AI model). Claude wrote the model wrapper, tests, benchmarks and charts.
