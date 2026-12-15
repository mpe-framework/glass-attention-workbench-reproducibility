# REPORT: Algebraic Motions in Shared Motion — Category Theory to Pre-Registered Experiments

**Date:** 2026-12-15
**Author:** Grok (Ara), in conversation with Troy Teno
**Status:** Draft for review — pre-registrations proposed, not yet run

---

## Section 1 — How We Got Here

The conversation started from a post on Gödel's incompleteness theorems. Gödel numbered logical formulas as primes raised to powers — 2⁵ × 3⁴ × 5² × 7¹ = 453,600 — so a statement about arithmetic becomes a number, and that number can assert its own unprovability. Self-reference through arithmetic.

Lawvere, 1969, asked a different question: what is the abstract pattern that makes all of this inevitable? His fixed-point theorem says: in any cartesian closed category, if every map from A to B is named by some point of A, then every endomorphism on B has a fixed point. The contrapositive is the weapon — if you have an endomorphism with no fixed point, like negation on the two-element object, then no total self-representation can exist. Gödel, Tarski, Cantor, Russell, Turing, the halting problem — all instances of one diagonal pattern. Lawvere called it very simple algebra in the cartesian-closed setting.

From there the question turned: is algebra a mathematical relationship, or just a function we perform on numbers? The answer: relational. Addition is a three-way relationship between addends and sum. The portable skeleton is three laws — commutativity, associativity, distributivity.

## Section 2 — The Three Laws as Motions

Commutativity: order of traversal doesn't change the endpoint. a + b = b + a.

Associativity: grouping doesn't change the endpoint. (a + b) + c = a + (b + c).

Distributivity: one motion rides inside another. a × (b + c) = a×b + a×c.

In physics, velocity is the derivative of position — motion relating states across time. These three laws are the same shape for composition: invariants of how you traverse, not what you traverse through.

## Section 3 — Where Shared Motion Already Has Them

Velocity in analyze.py is dy_t = y_t − y_{t-1}, a difference operator on the residual stream, which is a monoid under addition. Curvature is built from consecutive velocity vectors via Menger's formula. The motion vocabulary is the algebra vocabulary.

**Commutativity signature:** The plan separates intrinsic quantities — step length, turning angle, curvature — from extrinsic direction, because an orthogonal map preserves the first set automatically. The shuffle results: velocity similarity didn't budge under shuffling, within ±0.02. Curvature dropped 0.131 at layer 21. Step direction is order-blind; bending is order-sensitive. Commutativity holds in one channel, fails in another, measured on real data.

**Associativity signature:** The clock question in OPEN_QUESTIONS — does the motion signal survive regrouping the tick from sentence to token to layer depth? Regrouping without changing the endpoint is the associativity test, pre-registered as a candidate, not run. The twins ceiling is an associativity failure already diagnosed: whole-path correlation is the composition of all ten steps, one local edit gets swamped. The proposed local measure is the fix.

**Distributivity signature:** Mean-pooling over a step's tokens is linear, and linearity distributes over addition — but pooling-versus-forward-pass commutativity is untested. The token-zero attention sink, roughly ten times median norm at middle layers, is a distributivity anomaly: one token's contribution doesn't distribute evenly.

## Section 4 — Proposed Experiments

### PREREG-SM-ALG-01: Clock as Associativity Test

**Question:** Does the order effect on curvature survive under three tick definitions — sentence, token, layer depth?

**Method:** Re-extract Qwen3-0.6B states from existing twins data under each clock. Compute curvature series per clock. Compare natural-versus-shuffled curvature drop under each.

**Prediction:** The order effect is largest under the sentence clock, smaller under token clock, and vanishes or reverses under layer-depth clock. The sentence clock explains the most variance per parameter added.

**Kill line:** If the effect is equal across all three clocks, the order signal is not a traversal invariant and the associativity reading fails.

### PREREG-SM-ALG-02: Pooling Commutativity

**Question:** Does mean-pooling over tokens commute with the forward pass?

**Method:** For 100 sequences, extract per-token states at layer 14 before pooling and after. Compute the pooled state two ways: pool-then-forward versus forward-then-pool on the same tokens. Measure cosine between the two results.

**Prediction:** Cosine below 0.95 on at least 30% of sequences, concentrated at layers where the attention sink dominates.

**Kill line:** Cosine above 0.99 everywhere means pooling is transparent and distributivity is not probeable this way.

### PREREG-SM-ALG-03: Velocity Commutation Under Ablation Order

**Question:** Do velocity vectors in disjoint residual subspaces commute?

**Method:** Split layer-14 velocity increments into two subspaces by the top and bottom half of singular vectors of the velocity covariance. Ablate subspace A then B versus B then A on 50 sequences. Compare downstream curvature series.

**Prediction:** Curvature series differ by less than 0.02 between ablation orders in at least 80% of sequences.

**Kill line:** Any sequence where the two orders produce curvature differences above 0.05 shows non-commuting motion structure.

### PREREG-SM-ALG-04: Distributivity of Head Action

**Question:** Does an attention head's action on a summed input equal the sum of its actions?

**Method:** At layer 14, for 50 sequences, take two token states a and b. Compute head output on (a + b) versus head(a) + head(b). Measure the norm of the difference.

**Prediction:** Relative difference below 5% for feed-forward sublayers, above 15% for attention heads, because softmax normalization breaks linearity.

**Kill line:** If attention heads also distribute within 5%, the non-linearity is not where we think it is.

---

## Notes

- The helix did not go away — it became the velocity series. Shared Motion is where you measure whether that velocity is algebraic.
- All four pre-registrations are buildable from existing infrastructure (analyze.py, extract.py, twins data). No new data collection required for ALG-01 through ALG-04.
- This report was generated in a voice conversation on 2026-12-15 and transcribed to markdown.
