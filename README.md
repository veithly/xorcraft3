# xorcraft3

Find binary switch settings for a three-stage system with noisy observations. For example, if a signal travels through an input port, an adapter and an output port, any of them might reverse the polarity. Which settings explain the most reliable measurements?

Standard library only, Python 3.10+. Copy `xorcraft3.py` into your project.

```python
from xorcraft3 import fit

# input port, adapter, output port, measured bit, penalty for a mismatch
samples = [(0, 0, 0, 1, 4), (0, 1, 0, 0, 3), (1, 1, 0, 1, 7)]
answer = fit((2, 2, 1), samples)
assert answer.cost == 0
assert answer.predict(1, 0, 0) == 0
```

Each size is a positive integer and indices start at zero. The output is the XOR of the three selected bits. Penalties are nonnegative integers; repeated readings may disagree. `fit` returns an immutable result with three switch tuples in the original axis order, the minimum penalty and the number of patterns tested. Predictions are from one optimum, not a guarantee that the physical settings are identifiable.

## Why the minimum is exact

Flipping all the switches in two banks leaves every measurement unchanged. Fix the first switch of each of the two smaller banks to zero. Every solution has an equivalent representative of this form. Enumerate the remaining settings in Gray order. With those settings fixed, each switch in the largest bank independently takes the value with the greater total penalty against changing it. A Gray step reverses only votes incident to the changed switch. The objective is updated as each such vote reverses. At ties the first optimal pattern wins; independent tied switches are zero.

For sorted bank sizes x ≤ y ≤ z, there are exactly 2^(x+y−2) patterns. Search time is linear in input length plus the cost of traversing those patterns and updating incident votes. Storage is linear in the total number of switches and distinct observed triples. The default `max_patterns=1 << 20` rejects larger searches before consuming observations. Large banks can still require substantial memory.

## Tests

Run `python -B -m unittest -v`. The suite checks boundaries, contradictory high-weight votes, deterministic ties and 300 randomized comparisons against independent enumeration of **all** switch settings.

MIT license.
