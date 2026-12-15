# Algebraic Motions: From Gödel's Diagonal to the Residual Stream

## I. The Number That Names Itself

In 1931, a twenty-five-year-old Kurt Gödel did something that still unsettles mathematics. He showed that any formal system powerful enough to do arithmetic contains true statements it cannot prove — including, most damningly, a statement of its own consistency. The mechanism was a numbering trick: encode every logical symbol as a prime, raise each prime to the power of its position in a formula, and the entire formula collapses into a single integer. The formula 2⁵ × 3⁴ × 5² × 7¹ equals 453,600, and that number is not a decoration of the formula — it *is* the formula, in a different skin.

Once formulas are numbers, statements about formulas become statements about numbers. And a statement about numbers can point at itself. Gödel constructed a sentence G that, through this encoding, asserts: "I am not provable." If the system could prove G, it would prove something false. If it could prove not-G, it would prove something true is unprovable. Either way, the system fails — not because it is broken, but because it is *complete enough to see itself*.

That last clause matters. Incompleteness is not a defect you can patch. It is what happens when a system internalizes enough of its own structure to ask questions about that structure. The diagonal — the self-reference — is forced by the richness, not by any mistake in the construction.

## II. Lawvere's Abstraction

Thirty-eight years later, William Lawvere asked a question Gödel's construction implicitly answered: what is the *shape* of this phenomenon? Not the arithmetic of it — the pattern underneath.

His 1969 paper, "Diagonal Arguments and Cartesian Closed Categories," showed that Gödel's theorem, Tarski's undefinability of truth, Cantor's theorem on power sets, Russell's paradox, and Turing's halting problem are all instances of one abstract result. In any cartesian closed category — a category with enough structure to support function spaces — if every map from an object A to an object B is "named" by some point of A, then every endomorphism on B has a fixed point. The contrapositive is the blade: if you have an endomorphism with no fixed point — negation on the two-element set is the classic case — then no such total self-representation can exist.

Lawvere's framing stripped the result of its number-theoretic costume. Gödel numbered formulas with primes. Cantor diagonalized over infinite lists. Turing encoded machines as numbers. Each used a different encoding, but each was doing the same thing: taking a system that can represent its own maps, and showing that self-representation cannot be total. The system must leave something out — some map it cannot name, some truth it cannot reach, some computation it cannot decide.

Lawvere called this "very simple algebra in the cartesian-closed setting." Simple, but not shallow. The theorem says: *whenever a structure is rich enough to model its own transformations, diagonal gaps are inevitable.* That is the universal claim. Gödel found it in arithmetic. Turing found it in computation. Tarski found it in semantics. Lawvere found it in the geometry of composition itself.

## III. What Algebra Actually Is

This raises a prior question, and it is more basic than it sounds: what *is* algebra?

School teaches algebra as a procedure — a function you perform on numbers. Add these, multiply those, solve for x. That picture is not wrong, but it is the shadow of the thing. At first principles, algebra is relational. Addition is not something done *to* a number; it is a three-way relationship between two addends and a sum. The operation is the derived object. The relation is primary.

What makes algebra portable — what lets the same laws govern numbers, matrices, functions, symmetries, and categories — is not the objects but the rules those objects obey. Three rules carry almost everything:

**Commutativity**: order of combination doesn't matter. a + b = b + a.

**Associativity**: grouping doesn't matter. (a + b) + c = a + (b + c).

**Distributivity**: one operation spreads over another. a × (b + c) = a×b + a×c.

These are not properties numbers happen to have. They are the invariants that survive when you abstract away from numbers entirely. Drop commutativity and you get groups. Keep it and add inverses and you get abelian groups. Add a second operation with distributivity and you get rings. The laws are the skeleton; the objects are the flesh.

## IV. The Laws as Motions

Here is the move that connects this to physics, and to the work that follows.

In classical mechanics, velocity is the derivative of position — the rate at which a state changes across time. Motion is the relation between states at different moments. The three algebraic laws have exactly this shape, except the axis of traversal is not time but *composition*. Commutativity says the path from A to B to C doesn't depend on sequencing. Associativity says the path can be chunked at different granularities without changing the endpoint. Distributivity says one traversal can ride inside another.

These are invariants of how you move through a structure, not of what the structure contains. That is why they transfer: the same three statements describe adding integers, composing functions, multiplying matrices, and — as we will see — moving through the layers of a neural network.

The connection to the number helix work is direct. Discrete tokens as intermediate states on a continuous unitary path, residual projection as readout — that is already a motion picture. Velocity along the helix, curvature of the trajectory. The question Shared Motion asked was whether that motion is *algebraic*: whether the residual stream's evolution obeys the three laws in measurable subspaces.

## V. Shared Motion Already Contains Them

The Shared Motion project measures geometric quantities — velocity, curvature, step length, turning angle — on the residual stream trajectories of transformer models, primarily Qwen3-0.6B, using twin sequences that differ by a single sentence swap. The vocabulary was built from physics: velocity as the first difference of hidden states, curvature via Menger's formula on consecutive velocity vectors. But the measurements already encode the algebraic laws, whether or not that was the intent.

**Commutativity** appears in the separation between intrinsic and extrinsic quantities. Step length, turning angle, and curvature are invariant under orthogonal transformation — they survive any rotation of the coordinate frame. Direction transfer is not. When twin trajectories are shuffled, velocity similarity holds within two hundredths while curvature drops by roughly 0.13 at layer 21. Step direction is order-blind; bending is order-sensitive. That is commutativity holding in one channel and failing in another, measured on real forward passes. The system has commutative and non-commutative subspaces, and the boundary between them is an empirical finding, not a theoretical assumption.

**Associativity** appears in the clock question. The motion signal is computed with respect to a tick — a unit of progression through the sequence. Is the tick a sentence, a token, a layer? Regrouping the same trajectory under different clocks without changing the underlying states is precisely the associativity test: does the composition's invariants survive re-chunking? It was pre-registered as an open question and never run. The twins ceiling problem is an associativity failure already diagnosed in different language: whole-path correlation is the composition of all ten sentence-steps, so a single local edit is diluted across the full chain. The proposed local measure — read the tension at the edit site rather than averaging the pond — is the associativity-preserving alternative.

**Distributivity** is the thinnest but not absent. Mean-pooling over a step's tokens is a linear operation, and linearity distributes over addition by definition. But whether pooling commutes with the forward pass — whether the pooled state equals the state of the pooled input — is untested. The token-zero attention sink, with norm eleven to five hundred fifty times the median at middle layers, is a distributivity anomaly in plain sight: one token's contribution does not spread evenly across the pooled representation. It concentrates. Concentration is what non-distributivity looks like from the inside.

## VI. The Pedagogy: Boundary, Weights, Reconstruction

The tensor network picture is not decoration. It is the right geometry for what the measurements show, and it earns its keep by making the next experiments obvious.

Treat the paragraph — the ten-sentence block — as the object of study. The first word is the anchor: a fixed index the contraction hangs from. Each sentence is a tensor. Each connection between sentences is a bond, and the bond has two properties that matter: strength, which is the dimension of the shared index, and length, which is the depth of contraction before readout. The paragraph is not stored as an object in any layer. It is the *result* of contracting the network from the anchor inward. That is why the local measure was the correction: you don't average the pond, you read the tension at each bond.

This is holography in the pedagogical sense. Every word sits on the boundary — the sequence axis, the token positions. The interior — the residual stream's trajectory through layers — is reconstructed from boundary data on the fly, step by step, never stored. The rubber bands are the entanglement: every boundary weight connects to every other, and the tension between them suspends the interior state. The model regenerates the bulk from the boundary at each layer. The curvature we measured is the cost of that re-solving.

The word "word" is the fixed point of this structure. It is the bond whose dimension equals the rank of the whole — the term that, when everything else is contracted away, still points at the contraction. In Lawvere's language: the point that names the map. In the network: the self-referential index. The word for word is the diagonal element, the one that sees the boundary from inside it.

None of this requires the transformer to *be* an AdS/CFT system. The pedagogy is load-bearing for visualization and for experiment design, not for ontology. It gives handles. The handles happen to be the same shape as the ones physics uses, which is either a deep fact or a deep coincidence, and the experiments below are how you find out which.

## VII. The Experiments

Four pre-registrations. Each names the algebraic law it tests, the method, the prediction, and the kill line. All four run on data and infrastructure that already exist.

### PREREG-SM-ALG-01: The Clock as Associativity Test

**Question**: Does the order-effect on curvature survive under three tick definitions — sentence, token, layer depth?

**Method**: Re-extract Qwen3-0.6B hidden states from the existing twins corpus under each clock definition. Compute the curvature series per clock. Compare natural-versus-shuffled curvature drop under each.

**Prediction**: The order effect is largest under the sentence clock, smaller under the token clock, and vanishes or reverses under the layer-depth clock. Sentence-clock explains the most variance per parameter.

**Kill line**: If the effect magnitude is equal across all three clocks, the order signal is not a traversal invariant. The associativity reading fails, and curvature is clock-artifact.

### PREREG-SM-ALG-02: Pooling Commutativity

**Question**: Does mean-pooling over tokens commute with the forward pass?

**Method**: For one hundred sequences, extract per-token states at layer 14. Compute the pooled state two ways: pool-then-forward, and forward-then-pool, on identical token sets. Measure cosine similarity between the two resulting states.

**Prediction**: Cosine below 0.95 on at least thirty percent of sequences, concentrated at layers where the attention sink dominates.

**Kill line**: Cosine above 0.99 everywhere means pooling is transparent to the forward pass. Distributivity is not probeable through this channel, and the anomaly is pooling-specific rather than structural.

### PREREG-SM-ALG-03: Velocity Commutation Under Ablation Order

**Question**: Do velocity vectors in disjoint residual subspaces commute?

**Method**: Split layer-14 velocity increments into two subspaces by the top and bottom halves of the singular vectors of the velocity covariance matrix. Ablate subspace A then B, versus B then A, across fifty sequences. Compare downstream curvature series.

**Prediction**: Curvature series differ by less than 0.02 between ablation orders in at least eighty percent of sequences.

**Kill line**: Any sequence where the two orders produce curvature differences above 0.05 demonstrates non-commuting motion structure in the residual stream. The commutative subspace is smaller than the covariance split suggests.

### PREREG-SM-ALG-04: Distributivity of Head Action

**Question**: Does an attention head's action on a summed input equal the sum of its actions on the parts?

**Method**: At layer 14, across fifty sequences, take two token states a and b. Compute the head output on (a + b) and compare against head(a) + head(b). Measure the norm of the difference, normalized by the output norm.

**Prediction**: Relative difference below five percent for feed-forward sublayers — which are affine — and above fifteen percent for attention heads, because softmax normalization breaks linearity.

**Kill line**: If attention heads also distribute within five percent, the non-linearity is not located where the architecture suggests. The softmax's effect is either absorbed upstream or the head's effective action is more linear than its components.

## VIII. What Survives

If all four kill lines hold, the residual stream is a monoid under addition with measurable commutative and non-commutative subspaces, a clock-dependent associativity structure, and a distributivity gradient from linear sublayers to nonlinear heads. That is a specific, falsifiable claim about transformer geometry, and it connects directly to Lawvere: the system represents enough of its own maps that diagonal gaps — the things it cannot name — are forced.

If the kill lines fire, the interesting finding is not the failure but the *pattern* of failure. Which law breaks first, in which subspace, at which layer — that map is the geometry of the system's self-representation, and it is exactly the kind of map Lawvere's theorem says must have holes.

The helix did not go away when Shared Motion started. It became the velocity series. Shared Motion is the instrument that asks whether that velocity is algebraic. These four experiments are the first questions the instrument can answer.
