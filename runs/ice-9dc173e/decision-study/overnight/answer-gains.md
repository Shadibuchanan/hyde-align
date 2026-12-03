# What happened to answers when Jev recovered missing evidence?

These paired Gemma outcomes compare the retriever’s first five with Jev’s five. Coverage describes whether the context contains an annotated support set. Each row conditions on both selectors’ observed outcomes and is descriptive.

| Cohort | Dataset | Coverage, first five → Jev | Questions | Mean F1, first → Jev | Exact matches, first → Jev | F1 wins / losses / ties |
|---|---|---|---:|---:|---:|---:|
| confirmation | musique | complete → complete | 18 | 17.0% → 15.9% | 0 → 0 | 3 / 4 / 11 |
| confirmation | musique | incomplete → complete | 16 | 4.3% → 23.7% | 0 → 2 | 8 / 0 / 8 |
| confirmation | musique | incomplete → incomplete | 26 | 7.2% → 4.9% | 1 → 0 | 5 / 5 / 16 |
| confirmation | qasper | complete → complete | 23 | 32.2% → 34.3% | 2 → 2 | 7 / 4 / 12 |
| confirmation | qasper | incomplete → complete | 13 | 18.5% → 43.0% | 0 → 2 | 6 / 2 / 5 |
| confirmation | qasper | incomplete → incomplete | 24 | 14.4% → 16.7% | 1 → 2 | 6 / 8 / 10 |
| dev | musique | complete → complete | 11 | 23.7% → 27.0% | 1 → 1 | 2 / 4 / 5 |
| dev | musique | incomplete → complete | 17 | 4.9% → 14.1% | 0 → 0 | 11 / 2 / 4 |
| dev | musique | incomplete → incomplete | 32 | 4.2% → 4.3% | 0 → 0 | 4 / 2 / 26 |
| dev | qasper | complete → complete | 26 | 51.9% → 55.8% | 7 → 7 | 7 / 3 / 16 |
| dev | qasper | incomplete → complete | 7 | 30.6% → 44.2% | 1 → 1 | 3 / 2 / 2 |
| dev | qasper | incomplete → incomplete | 27 | 29.5% → 28.6% | 5 → 4 | 6 / 3 / 18 |

A score tie can include two different answers with the same token F1. These counts do not identify what would happen if only one gold passage were changed. The [gold-assisted repair](oracle/summary.json) is a separate intervention.
