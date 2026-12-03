"""Compare the previously frozen full student and BGE on the same fresh questions."""
from cohort import HERE,DS,digest,read,write
from analysis import interval,metrics


def main():
    bge_file=HERE/'bge_scores.jsonl';student_file=HERE.parent/'student/fresh-selections.jsonl'
    rows={(ds,r['question_id']):r for ds in DS for r in read(HERE/(ds+'.jsonl'))}
    bge={(r['dataset'],r['qid']):r['indices'] for r in read(bge_file)}
    student={(r['dataset'],r['qid']):r['arms']['full'] for r in read(student_file)}
    assert student.keys()=={k for k,r in rows.items() if len(r['context'])==10} and bge.keys()==rows.keys()
    summary={'inputs':{'bge_scores_sha256':digest(bge_file),'student_selections_sha256':digest(student_file)}}
    for ds in DS:
        keys=sorted(k for k in student if k[0]==ds);subset=[rows[k] for k in keys]
        pairs=[(metrics(rows[k],student[k]),metrics(rows[k],bge[k])) for k in keys]
        summary[ds]={m:interval(subset,[float(a[m])-float(b[m]) for a,b in pairs]) for m in ('complete','recall')}
    write(HERE/'student-minus-bge.json',summary)

if __name__=='__main__':main()
