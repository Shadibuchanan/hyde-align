import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from .data import digest
from .retrieval import Candidate, RetrievalInput

def answer_type(answer):
    if answer['unanswerable']:
        return 'unanswerable'
    if answer['extractive_spans']:
        return 'extractive'
    if answer['free_form_answer']:
        return 'abstractive'
    return 'boolean'

def answer_text(answer):
    category = answer_type(answer)
    if category == 'extractive':
        return ', '.join(answer['extractive_spans'])
    if category == 'abstractive':
        return answer['free_form_answer']
    if category == 'boolean':
        return 'Yes' if answer['yes_no'] else 'No'
    return 'Unanswerable'

def find_paragraph(evidence, paragraphs):
    text = evidence
    caption = text.startswith('FLOAT SELECTED: ')
    if caption:
        text = text[len('FLOAT SELECTED: '):]
    for p in paragraphs:
        if p['is_caption'] == caption and p['paragraph_text'] == text:
            return (p['idx'], caption)
    normalized_text = ' '.join(text.split())
    for p in paragraphs:
        if p['is_caption'] == caption and ' '.join(p['paragraph_text'].split()) == normalized_text:
            return (p['idx'], caption)
    return (None, caption)

def load_records(path):
    corpus = json.loads(Path(path).read_text(encoding='utf-8'))
    records = []
    statistics_by_reason = Counter()
    for document_id, paper_data in corpus.items():
        paragraphs = []
        for section_data in paper_data['full_text']:
            for text in section_data['paragraphs']:
                if text.strip():
                    paragraphs.append({'idx': len(paragraphs), 'paragraph_text': text, 'title': section_data['section_name'], 'is_caption': False})
        for visual in paper_data['figures_and_tables']:
            if visual['caption'].strip():
                paragraphs.append({'idx': len(paragraphs), 'paragraph_text': visual['caption'], 'title': visual['file'], 'is_caption': True})
        for question_data in paper_data['qas']:
            statistics_by_reason['questions'] += 1
            support_groups, answer_references, answer_categories = ([], [], [])
            for annotation_data in question_data['answers']:
                answer = annotation_data['answer']
                if answer['unanswerable']:
                    statistics_by_reason['unanswerable_annotations'] += 1
                    continue
                answer_references.append(answer_text(answer))
                matched_evidence = [find_paragraph(e, paragraphs) for e in answer['evidence']]
                if not matched_evidence:
                    statistics_by_reason['no_evidence_annotations'] += 1
                elif any((idx is None for idx, caption in matched_evidence)):
                    statistics_by_reason['unmatched_evidence_annotations'] += 1
                elif any((caption for idx, caption in matched_evidence)):
                    statistics_by_reason['figure_table_annotations'] += 1
                else:
                    support_groups.append(sorted({idx for idx, caption in matched_evidence}))
                    answer_categories.append(answer_type(answer))
            if not support_groups:
                statistics_by_reason['excluded_questions'] += 1
                continue
            all_support_ids = {idx for s in support_groups for idx in s}
            records.append({'id': question_data['question_id'], 'paper_id': document_id, 'question': question_data['question'], 'answer_type': answer_categories[0], 'answers': answer_references, 'gold_sets': support_groups, 'paragraphs': [dict(p, is_supporting=p['idx'] in all_support_ids) for p in paragraphs]})
    statistics_by_reason['eligible_questions'] = len(records)
    audit_report = dict(statistics_by_reason)
    audit_report['eligible_answer_types'] = dict(Counter((r['answer_type'] for r in records)))
    return (records, audit_report)

def source_identity(path):
    input_bytes = Path(path).read_bytes()
    return {'release': 'QASPER v0.3', 'filename': Path(path).name, 'download_url': 'https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz', 'sha256': hashlib.sha256(input_bytes).hexdigest()}

def sample(records, seed, size):
    ordered_records = sorted(records, key=lambda r: r['id'])
    return random.Random(seed).sample(ordered_records, size)

def freeze_manifest(records, source, seed, size):
    sampled_records = sample(records, seed, size)
    return {'benchmark': 'qasper', 'source': source, 'seed': seed, 'size': size, 'selected_ids': [r['id'] for r in sampled_records], 'answer_types': dict(Counter((r['answer_type'] for r in sampled_records))), 'selected_content_sha256': {r['id']: digest(r) for r in sampled_records}}

def validate_manifest(manifest, records, source):
    if manifest['source']['sha256'] != source['sha256']:
        raise ValueError('the input file hash does not match the one saved in the manifest')
    if manifest['selected_ids'] != [r['id'] for r in sample(records, manifest['seed'], manifest['size'])]:
        raise ValueError('the saved question IDs do not match the seed in the manifest')
    record_index = {r['id']: r for r in records}
    for qid in manifest['selected_ids']:
        if manifest['selected_content_sha256'][qid] != digest(record_index[qid]):
            raise ValueError(f'the saved content hash does not match question {qid}')

def inference_view(row):
    return RetrievalInput(row['id'], row['question'], tuple((Candidate(p['idx'], f"qasper:{row['paper_id']}:p{p['idx']}", p['paragraph_text']) for p in row['paragraphs'])))
