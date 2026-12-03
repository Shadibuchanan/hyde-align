# Preregistered MuSiQue reader instruction experiment

Frozen on 2026-12-01 UTC before any supplemental reader requests. The question is whether an explicit instruction to use and cite the intermediate links changes answer token F1. The motivation came from archived Gemma citations on these questions. This experiment uses the local Qwen 2.5 1.5B model. It is a follow-up on previously examined examples.

## Design

Use the 60 frozen confirmation MuSiQue questions. Cross the original evidence selection (Jev joint mode or independent cross-encoder five) with the reader instruction (vanilla or hop instruction). The vanilla prompts, reference scorer, Q4_K_M model, llama.cpp build, temperature zero, seed 9137, answer schema, and 256-output-token limit come from the frozen Qwen core experiment. Reuse the raw vanilla receipts. In both new arms insert exactly one sentence after the original instructions and before the paragraphs.

> To answer, use and cite the paragraphs supporting each necessary step, including intermediate links.

Keep the original five paragraphs, their original retrieval order, question and answer schema. The generator sees no gold evidence, reference, hop count or selector identity. Gold annotations are available only to the scorer. Model inference runs after all core prompts finish on the same serial local endpoint. Identical prompts share a physical completion. Qwen weights and GPU-cluster Gemma weights have separate results.

## Outcomes and analysis

The primary endpoint is canonical maximum-reference token F1. The primary contrast is the within-question hop-minus-vanilla change averaged equally over both selectors. Also estimate the instruction effect for each selector and their interaction (Jev change minus cross-encoder change). Secondary endpoints are non-abstaining answers whose cited paragraph IDs cover all annotated support, abstention, exact match, count of distinct valid cited paragraphs, and the fraction of questions with increased citation coverage but lower F1. Report mean reader input and output tokens. Include a joint tabulation of citation-completeness changes and F1 changes. An exact answer with complete citations is also reported descriptively. Citation coverage and correctness require separate checks.

Use 10,000 paired cluster-bootstrap draws with seed 20261130 over the frozen MuSiQue question-component IDs, retaining the four arms for every sampled question. Report nominal 95% percentile intervals for the primary estimand, simple effects and interaction. Report paired gains and losses. The analysis is exploratory and intervals have no multiplicity adjustment.

## Truncation and replication

Hash question IDs with the salt `hop-reader-confirmation-musique-v1/` within each hop-count stratum. At each step choose the stratum with the largest deficit relative to its empirical share at the next prefix length, breaking ties by smaller hop count. Alternate which selector runs first as the question index increases. Commit each new receipt immediately. Analyze only the longest completed prefix of four-arm questions. The target is 60 questions. If the common deadline arrives first, report the achieved denominator, hop composition and unresolved count. Keep interrupted partial receipts for a reproducible restart. The stage never starts a second reader process.
