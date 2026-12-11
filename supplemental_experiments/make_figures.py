"""Plot the completed supplemental measurements without rerunning models."""
import json
from pathlib import Path
from common import PROJECT, csv_write
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    base=Path(__file__).resolve().parent/"results"
    replay=PROJECT/json.loads((base/"latest_replay.json").read_text())["directory"]
    topk=PROJECT/json.loads((base/"latest_topk.json").read_text())["directory"]
    r=pd.read_csv(replay/"comparison.csv")
    a=r[r.length_group=="all"]
    fig,ax=plt.subplots(figsize=(6,3.5))
    ax.bar(a.method.str.upper(),a.chunk_p95_ms,color=["#297f91","#df8a40"])
    ax.set(ylabel="Synchronized chunk compute p95 (ms)",title="Recorded-signal cached replay on Mac MPS")
    for x,y in enumerate(a.chunk_p95_ms):ax.text(x,y,f"{y:.2f}",ha="center",va="bottom")
    ax.text(.02,.96,"80 ms nominal arrival interval; neural stage only",transform=ax.transAxes,va="top",fontsize=9)
    ax.set_ylim(0,max(a.chunk_p95_ms)*1.4);fig.tight_layout();fig.savefig(replay/"replay_latency.png",dpi=180);plt.close(fig)
    k=pd.read_csv(topk/"comparison.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for method in ["no_neural","qwen","opt"]:
        d=k[k.method==method].sort_values("top_k")
        axes[0].plot(d.top_k,d.wer*100,"o-",label=method)
        if method!="no_neural":axes[1].plot(d.top_k,d.reranking_ms_p50,"o-",label=method)
    axes[0].set(xlabel="Candidate count K",ylabel="Evaluation WER (%)",title="Fixed original scores; 1,160 trials")
    axes[1].set(xlabel="Candidate count K",ylabel="Actual reranking p50 (ms)",title="Fresh paired MPS timing; 30 trials")
    for ax in axes:ax.set_xticks([1,5,10]);ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(topk/"topk_accuracy_cost.png",dpi=180);plt.close(fig)
    print("Saved figures:",replay/"replay_latency.png",topk/"topk_accuracy_cost.png",sep="\n")

if __name__=="__main__":main()
