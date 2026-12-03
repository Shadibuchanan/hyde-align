# Can the reranker decide which questions warrant a Jev call?

This policy is fixed before opening the reranker outcomes. In each dataset calculate the median difference between the fifth and sixth ranked reranker logits on the 60 development questions. Request Jev when the gap is strictly below that dataset's median. Otherwise use the reranker's first five. Simulate this policy with saved decisions, keeping the same five-paragraph reader budget on every question. It uses information available before paying for a decision.

Measure Jev call rate, complete-evidence gains and losses versus the reranker, retained gains versus always calling Jev, the gap to random calls at the same rate, and exact expected saved selector tokens using archived usage. This policy always incurs the reranker cost. Report held-out results separately by dataset. Compare answer F1 only when actual paired reader outputs exist.
