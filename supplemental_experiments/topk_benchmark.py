"""Actually score K=1,5,10 prefixes on MPS; pair timing with fixed-score validation WER."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from common import PROJECT,LLM,atomic_json,csv_write,device_for,length_sample,memory,output_dir,provenance,register,release,sha256,sync,trial_id
from experiment_common import MODELS,choose,load_candidates
from analyze_results import evaluate
from score_candidates import Scorer


def load_local(method,device,dtype):
    from transformers import AutoTokenizer,AutoModelForCausalLM
    path=PROJECT/"models"/method
    if not path.is_dir(): raise FileNotFoundError(f"Missing project-local model weights: {path}")
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,
        torch_dtype=dtype,low_cpu_mem_usage=True,device_map={"":str(device)},attn_implementation="eager",
        use_safetensors=method=="qwen").eval()
    if getattr(model.config,"tie_word_embeddings",False):model.tie_weights()
    return model,tokenizer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="mps",choices=["mps","cpu","cuda","auto"])
    p.add_argument("--precision",default="bfloat16",choices=["float32","float16","bfloat16"])
    p.add_argument("--trials",type=int,default=30)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--methods",nargs="+",choices=["qwen","opt"],default=["qwen","opt"])
    p.add_argument("--output-dir")
    args=p.parse_args()
    if args.repeats<1 or args.batch_size<1:p.error("Positive repeats and batch size required")
    torch.set_num_threads(4);torch.manual_seed(661)
    device=device_for(args.device);dtype=getattr(torch,args.precision)
    out=output_dir("topk",device,args.output_dir)
    frozen=load_candidates(PROJECT/"onegram_reranking_1426/candidates.json")
    split=json.loads((LLM/"prepared/split.json").read_text())
    assert sha256(PROJECT/"onegram_reranking_1426/candidates.json")==split["candidate_sha256"]
    evaluation=[r for r in frozen["trials"] if split["assignments"][trial_id(r)]=="evaluation"]
    chosen=length_sample([r for r in evaluation if len(r["candidates"])>=10],args.trials,
                        lambda r:max(len(c["text"].split()) for c in r["candidates"]))
    existing=json.loads((LLM/"results/full_validation/remote/comparison/comparison.json").read_text())
    reported={(r["method"],r["top_k"]):r for r in existing["rows"]}
    model_manifest=json.loads((PROJECT/"models/manifest.json").read_text())
    revisions=json.loads((LLM/"inputs/model_revisions.json").read_text())
    for m in args.methods:assert model_manifest[m]["revision"]==revisions[m]
    config={"device":str(device),"precision":args.precision,"batch_size":args.batch_size,
        "repeats":args.repeats,"trials":[trial_id(r) for r in chosen],"top_k":[1,5,10],
        "candidate_sha256":split["candidate_sha256"],"model_revisions":revisions,
        "source_sha256":sha256(Path(__file__)),"scorer_sha256":sha256(LLM/"score_candidates.py")}
    if (out/"manifest.json").exists():
        previous=json.loads((out/"manifest.json").read_text())
        if previous["configuration"]!=config:raise ValueError("Resume configuration differs; choose a new directory")
    else:
        atomic_json(out/"manifest.json",{"configuration":config,"provenance":provenance(),
            "sampling":"Length quantiles of max candidate word count; 30 evaluation trials with ten candidates; same trial IDs for all K and methods.",
            "accuracy_scope":"Recomputed WER on all 1160 evaluation trials from the original BF16 TPU score caches; weights chosen on 266 development trials only.",
            "timing_scope":"Actual fresh prefix scoring, including tokenization, padding, transfer, forward, score transfer and selection; excludes load and explicit warmup. No upstream neural/candidate generation.",
            "timing_aggregation":"Median and p95 across per-trial median-of-repeat wall times.",
            "notes":["New MPS timings do not replace the historical same-TPU primary comparison.",
                     "The 30-trial timing subset is not a new accuracy test. Accuracy uses all original evaluation trials.",
                     "Sample fresh selections and cached selections are compared to expose backend/precision differences.",
                     "The batch dimension stays padded to the same size for K=1,5,10, matching the original scorer."]})
    caches={}
    accuracy=[]
    for method in ["no_neural","qwen","opt"]:
        if method!="no_neural":
            path=LLM/f"results/full_validation/remote/scores/{method}_scores.jsonl"
            caches[method]={r["trial_id"]:r for r in map(json.loads,path.read_text().splitlines())}
        for k in [1,5,10]:
            row=reported[method,k];actual=evaluate(evaluation,frozen["summary"]["acoustic_scale"],row["alpha"],caches.get(method),k)
            assert actual["word_edits"]==row["word_edits"] and actual["wer"]==row["wer"]
            accuracy.append({"method":method,"top_k":k,"alpha":row["alpha"],**actual})
    csv_write(out/"accuracy_all_evaluation.csv",accuracy)
    events_path=out/"timings.jsonl"
    events=[json.loads(l) for l in events_path.read_text().splitlines()] if events_path.exists() else []
    completed={(e["method"],e["trial_id"],e["top_k"],e["repeat"]) for e in events}
    scale=frozen["summary"]["acoustic_scale"]
    with events_path.open("a",encoding="utf-8") as log:
        for method in ["no_neural",*args.methods]:
            needed=any((method,trial_id(r),k,rep) not in completed for r in chosen for k in [1,5,10] for rep in range(args.repeats))
            if not needed:continue
            if method!="no_neural":
                print(f"Loading local {MODELS[method]} on {device} in {args.precision}",flush=True)
                t=perf_counter();model,tokenizer=load_local(method,device,dtype);sync(device)
                load_seconds=perf_counter()-t
                scorer=Scorer(model,tokenizer,device,args.batch_size,[32,64,128,256],warmups=2)
                warm_start=perf_counter();representatives={}
                for r in chosen:
                    for c in r["candidates"]:
                        ids=tokenizer(c["text"].lower(),add_special_tokens=False)["input_ids"]
                        width=next(b for b in scorer.buckets if b>=len(ids)+1)
                        representatives.setdefault(width,c["text"])
                for text in representatives.values():scorer.score([text])
                sync(device)
                atomic_json(out/f"{method}_runtime.json",{"model":MODELS[method],"revision":revisions[method],
                    "load_seconds":load_seconds,"excluded_warmup_seconds":perf_counter()-warm_start,
                    "parameter_storage_mib":sum(x.numel()*x.element_size() for x in model.parameters())/2**20,
                    "parameter_count":sum(x.numel() for x in model.parameters()),**memory(device)})
            for i,row in enumerate(chosen):
                ident=trial_id(row)
                for rep in range(args.repeats):
                    order=np.random.default_rng(661+i*args.repeats+rep).permutation([1,5,10]).tolist()
                    for k in order:
                        key=(method,ident,k,rep)
                        if key in completed:continue
                        alpha=reported[method,k]["alpha"]
                        if method=="no_neural":
                            t=perf_counter()
                            for _ in range(100):prediction,_=choose(row,scale,0,None,k)
                            elapsed=(perf_counter()-t)/100
                            scores=None;warmup=0.0;difference=0.0;agree=True;tokens=0
                        else:
                            sync(device);t=perf_counter()
                            scores,timing=scorer.score([c["text"] for c in row["candidates"][:k]])
                            prediction,_=choose(row,scale,alpha,scores,k)
                            sync(device);elapsed=perf_counter()-t
                            warmup=timing["warmup_compile_seconds"]
                            assert warmup==0,"Unexpected timed warmup; prewarm all buckets first"
                            assert len(scores)==k and np.isfinite(scores).all()
                            old=caches[method][ident]["neural_scores"][:k]
                            difference=max(abs(a-b) for a,b in zip(scores,old))
                            old_prediction,_=choose(row,scale,alpha,old,k);agree=prediction==old_prediction
                            tokens=timing["text_tokens"]
                        event={"method":method,"trial_id":ident,"top_k":k,"repeat":rep,
                            "wall_ms":elapsed*1000,"actual_scored_candidates":0 if method=="no_neural" else len(scores),
                            "text_tokens":tokens,"prediction":prediction,"selection_matches_frozen":agree,
                            "max_neural_score_delta_from_frozen":difference,"warmup_seconds_in_timing":warmup}
                        if method!="no_neural":event["neural_scores"]=scores
                        log.write(json.dumps(event,allow_nan=False)+"\n");log.flush();events.append(event);completed.add(key)
                if (i+1)%5==0 or i+1==len(chosen):
                    print(f"{method}: {i+1}/{len(chosen)} paired timing trials",flush=True)
                    atomic_json(out/"status.json",{"state":"running","method":method,"trials_done":i+1})
            if method!="no_neural":del scorer,model,tokenizer;release(device)
    summary=[]
    for accuracy_row in accuracy:
        method,k=accuracy_row["method"],accuracy_row["top_k"]
        rows=[e for e in events if e["method"]==method and e["top_k"]==k]
        if len(rows)!=len(chosen)*args.repeats:continue
        per_trial=defaultdict(list)
        for e in rows:per_trial[e["trial_id"]].append(e["wall_ms"])
        medians=[float(np.median(v)) for v in per_trial.values()]
        summary.append({**accuracy_row,"timing_trials":len(per_trial),"repeats":args.repeats,
            "timing_device":"cpu" if method=="no_neural" else str(device),
            "timing_precision":None if method=="no_neural" else args.precision,
            "reranking_ms_p50":float(np.median(medians)),"reranking_ms_p95":float(np.quantile(medians,.95)),
            "selection_agreement_with_frozen":sum(e["selection_matches_frozen"] for e in rows)/len(rows),
            "max_neural_score_delta_from_frozen":max(e["max_neural_score_delta_from_frozen"] for e in rows)})
    csv_write(out/"comparison.csv",summary)
    complete=len(summary)==9
    atomic_json(out/"summary.json",{"state":"complete" if complete else "partial","rows":summary,
        "accuracy_trials":len(evaluation),"timing_trials":len(chosen),"candidates_actually_rescored":True})
    atomic_json(out/"status.json",{"state":"complete" if complete else "partial"})
    if complete:register("topk",out)
    print("Saved Top-K results:",out,flush=True)


if __name__=="__main__":main()
