# MuSiQue reader wording control

This exploratory training run asks whether Gemma gives more exact or partially correct answers when its answer field must contain a short span. The original prompt already asks for brevity. The intervention appends one sentence after the question.

> In the answer field, give only the shortest entity, name, date, number, or phrase that answers the question, without a sentence, restatement, or citations.

All four arms use the same 100 frozen MuSiQue training questions, 100 archived raw HyDE contexts and 100 archived dense contexts. Each context gets each prompt once. A seeded shuffle interleaves the 400 requests on one vLLM server. The model receives only the canonical response schema, prompt, question and retrieved text. The scorer joins references after all completions finish.

The primary comparison is the within-retriever change in exact match. Token F1, paired flips, abstentions and invalid responses distinguish genuine answer improvements from changes in formatting or refusal. The retrieval-by-prompt interaction asks whether any benefit is specific to HyDE. Exact McNemar tests use discordant pairs. Percentile intervals use 4,000 exploratory question-level bootstrap resamples. Historical original-prompt predictions provide a separate drift check.

A positive exact-match change with stable or higher F1 merits testing the exact wording on unseen questions. A similar effect on dense and HyDE favors a shared reader change. This cohort has one question per exact-match percentage point and one fresh completion per arm. A training result selects a hypothesis for validation.
