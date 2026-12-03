"""Paired change in complete evidence at equal context budget, with cluster intervals."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def main():
    names=["dev/musique","confirmation/musique","dev/qasper","confirmation/qasper"]
    labels=["MuSiQue · first cohort","MuSiQue · confirmation","QASPER · first cohort","QASPER · confirmation"]
    fig,ax=plt.subplots(figsize=(7.6,4.1))
    fig.subplots_adjust(left=.28,right=.95,top=.76,bottom=.23)
    ax.axvline(0,color="#68737a",lw=1,ls="--")
    for folder,legend,offset,color,marker in (("rerank","MS MARCO MiniLM",.15,"#11675f","o"),("bge","BGE-base",-.15,"#865511","s")):
        result=json.loads((HERE/folder/"summary.json").read_bytes())
        for j,name in enumerate(names):
            row=result[name]["paired"]["jev_minus_reranker"]["complete"]
            point=100*row["delta"]
            lo,hi=[100*v for v in row["ci95"]]
            ax.errorbar(point,3-j+offset,xerr=[[point-lo],[hi-point]],fmt=marker,capsize=3,lw=1.8,ms=5,
                        color=color,label=legend if j==0 else None)
    ax.set_yticks([3,2,1,0],labels)
    ax.set_ylim(-.5,3.5)
    ax.set_xlim(-6,47)
    ax.set_xlabel("Change in complete evidence (Jev minus comparator, percentage points)")
    fig.text(.035,.925,"Does Jev keep more complete supporting evidence?",fontweight="bold",fontsize=13)
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),frameon=False,ncol=2,fontsize=9,borderaxespad=0)
    ax.spines[["right","top","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.grid(axis="x",alpha=.16)
    fig.text(.015,.025,"60 questions per row. Each selector kept five of ten paragraphs. Bars show paired 95% cluster-bootstrap intervals.",fontsize=8,color="#42494c")
    fig.savefig(HERE/"evidence-comparison.png",dpi=190)
    plt.close(fig)
    answer=json.loads((HERE/"reader-size/summary.json").read_bytes())
    assert answer["status"]=="complete"
    fig,ax=plt.subplots(figsize=(7.6,3.45))
    fig.subplots_adjust(left=.17,right=.96,top=.73,bottom=.28)
    fig.text(.035,.92,"Did Jev's evidence improve the final answer?",fontweight="bold",fontsize=13)
    ax.axvline(0,color="#68737a",lw=1,ls="--")
    for size,delta_y,color,marker in (("1.5B",.13,"#49657d","o"),("3B",-.13,"#a05a37","s")):
        for j,ds in enumerate(("musique","qasper")):
            arm=answer["strata"][ds][size]
            assert arm["balanced_pairs"]==60
            effect=arm["paired"]["f1"]
            point=100*effect["delta"]
            low,high=(100*x for x in effect["ci95"])
            ax.errorbar(point,1-j+delta_y,xerr=[[point-low],[high-point]],fmt=marker,color=color,
                        lw=2,capsize=3.5,ms=5,label=f"Qwen {size} reader" if j==0 else None)
    ax.set_yticks([1,0],["MuSiQue","QASPER"])
    ax.set_ylim(-.45,1.45)
    ax.set_xlim(-9,20)
    ax.set_xlabel("Difference in mean answer F1 (Jev minus BGE, percentage points)")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.02),frameon=False,ncol=2,fontsize=9,borderaxespad=0)
    ax.spines[["right","top","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.grid(axis="x",alpha=.16)
    fig.text(.035,.045,"60 confirmation questions per dataset. Each method chose five of the same ten passages.",fontsize=8,color="#42494c")
    fig.text(.035,.007,"Bars show paired 95% intervals from resampling question families or papers.",fontsize=8,color="#42494c")
    fig.savefig(HERE/"answers-comparison.png",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    main()
