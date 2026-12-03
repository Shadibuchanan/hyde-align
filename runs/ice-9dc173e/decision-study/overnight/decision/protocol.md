# Archived Jev subset probabilities

This replay tests whether a different decision rule over the existing 252 Jev choices improves annotated evidence coverage. It also tests whether entropy predicts which questions benefit from reading ten paragraphs. No model calls are required.

## Freeze

1. Use the same ten MiniLM candidates for every arm. All exported positions use zero-based retrieval order. Map the blinded Jev label through the archived display order and paragraph ID.
2. The joint MAP arm uses the provider's chosen five. Verify that its reported mass equals the maximum, including ties.
3. The marginal arm adds the reported masses of every subset containing each paragraph. Choose the five largest inclusion masses, breaking exact ties by earlier retrieval rank. Use exact integer hundredths for the saved probabilities.
4. Compute natural-log Shannon entropy over the normalized, reported subset masses, ignoring zero terms. Compute one cutoff, the pooled median across all 120 development questions. On both cohorts use all ten if entropy strictly exceeds that cutoff, otherwise use joint MAP. Record the cutoff and its source before accessing evidence outcomes. Stored probabilities are rounded. Neither selection rule estimates answer correctness.
5. Primary evidence outcomes are complete coverage of any annotated gold set and maximum recall across alternative gold sets. Compare within each dataset. For marginal vs MAP use paired question deltas and a 20,000-draw paired cluster percentile interval with a fixed seed. Report reader outcomes separately.
6. Compare entropy widening to widening the same number of questions uniformly within each dataset and cohort while using MAP on the rest. Compute the exact expected result. For complete coverage, use the exact hypergeometric upper-tail probability of rescuing at least as many questions as entropy at the same count. A same-budget difference with a positive lower paired cluster interval on confirmation would warrant further evaluation. For this interval, re-estimate the widening proportion within each bootstrap resample. Separately show the expected evidence of sampling five paragraphs uniformly within each ten-candidate pool.

The archived confirmation results have been used in earlier work. The marginal rule and median rule use no outcome labels. This is a retrospective comparison on those inputs.
