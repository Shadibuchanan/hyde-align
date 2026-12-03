# Stage B evidence selection on frozen training questions

Keep the existing five-paragraph order for this experiment. On 100 questions per benchmark, scoring each candidate together with the paragraphs already selected gave complete evidence for 19 MuSiQue questions and 39 QASPER questions. The original ranking gave complete evidence for 21 and 38. All selectors saw the same ten candidates from the saved Stage A filtered HyDE ranking.

| Selection | MuSiQue complete | MuSiQue recall | MuSiQue literal | QASPER complete | QASPER recall | QASPER literal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First five, bypass selector | 21.0% | 53.9% | 60.0% | 38.0% | 44.2% | 25.0% |
| Uniform five, exact expectation | 5.9% | 35.7% | 43.2% | 24.9% | 31.5% | 19.8% |
| Independent cross-encoder | 12.0% | 45.0% | 41.0% | 40.0% | 48.0% | 28.0% |
| Greedy joint cross-encoder | 19.0% | 52.2% | 52.0% | 39.0% | 46.1% | 27.0% |
| Foreign-question prefix control | 13.0% | 44.4% | 42.0% | 42.0% | 50.5% | 27.0% |
| All ten, selection ceiling | 44.0% | 71.3% | 78.0% | 56.0% | 62.4% | 34.0% |

Complete means every paragraph in at least one reference evidence set was present. Recall is the maximum fraction of a reference set present. Literal counts questions with a complete normalized reference answer in at least one selected paragraph. This last measure describes text availability. Abstract answers, yes/no answers, and paraphrases can be supported without appearing literally.

On MuSiQue, switching from independent scoring to joint scoring recovered complete evidence on 11 questions and lost it on four. The gain was 7 percentage points, with a paired 95% interval from 0 to 14. Against the unchanged first five the difference was −2 points [−11, 7]. Against the foreign-prefix control the difference was 6 points [−1, 13].

On QASPER the joint selector changed complete coverage by −1 point [−9.1, 6.9] against independent scoring, by 1 point [−9.8, 11.2] against the first five, and by −3 points [−10.5, 4.1] against the foreign-prefix control. Intervals use 10,000 paired bootstrap samples of 100 MuSiQue questions or 95 QASPER papers. The training results did not clear the protocol's joint-over-independent threshold on either benchmark.

The cross-encoder was pretrained for query-passage relevance. The joint arm scores the question against the concatenation of the selected prefix and each next candidate. This tests whether the selector can use the other evidence. Logical compatibility, contradiction handling, and Jev decisions require separate evidence. Every five-paragraph arm uses the same output budget. The foreign-prefix arm also matches the joint arm's number of model evaluations. The model saw the first 80 wordpieces per paragraph, while the metrics use the full selected paragraphs.

## Replay

The source project commit is `9dc173e6c73febdfb0e7d18483685bfad68041a2`. Run the following commands from this directory with the archived `followups/ice-inputs` and `followups/answer-results` directories present. The tested system has Python 3.12 and NumPy 1.26.4. The program checks model file hashes before inference.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install numpy==1.26.4 onnxruntime==1.23.2 tokenizers==0.21.4
$model = 'https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2/resolve/81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc'
New-Item -ItemType Directory -Force model | Out-Null
curl.exe -fLsS "$model/onnx/model_quint8_avx2.onnx" -o model/model.onnx
curl.exe -fLsS "$model/tokenizer.json" -o model/tokenizer.json
.venv/Scripts/python.exe select_evidence.py
.venv/Scripts/python.exe evaluate.py
```

`inference.json` identifies the input files and counts all 14,000 model evaluations. The two decision files preserve candidate IDs and all logits at every step. `evaluate.py` reconstructs the decisions from those scores and checks each question's bypass and full-pool retrieval metrics against the archived run. `summary.json` contains paired comparisons and `*_metrics.jsonl` contains the question-level values.
