# Qwen as a five-paragraph selector

The local Qwen2.5-1.5B-Instruct selector yielded 240 of 240 planned receipts. Its terminal status is complete. The evidence comparison covers 240 questions in 60 complete four-stratum rounds; 0 additional receipts remain in the checkpoint.

| Cohort / dataset | Questions | Qwen complete | Retrieval first five | MS MARCO complete | Jev complete | Qwen / Jev mean recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| confirmation/qasper | 60 | 18 | 23 | 32 | 36 | 34.72% / 65.38% |
| confirmation/musique | 60 | 6 | 18 | 19 | 34 | 46.53% / 81.39% |
| dev/qasper | 60 | 15 | 26 | 32 | 33 | 29.94% / 60.81% |
| dev/musique | 60 | 4 | 11 | 10 | 28 | 43.06% / 77.78% |

Across all 240 observed raw outputs, Qwen selected blinded display labels 1 through 5 on 197 questions. The decoder produced 12 distinct valid five-label answers. The number of fallback decisions was 0. Display order was blinded and independent of retrieval rank. [Matched display-order control](../display-control/results.md).

Exact Qwen request payloads reuse the serialized question and displayed paragraphs from the original Jev requests. The primary metric credits complete coverage of any annotated support set. Each method used the same ten candidates and selected five. [Protocol](protocol.md), [paired intervals and position frequencies](summary.json), and [question-level evidence](per_question.jsonl).
