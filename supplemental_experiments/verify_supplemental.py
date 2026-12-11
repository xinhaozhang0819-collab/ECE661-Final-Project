"""Independently check completed supplemental records without loading any model."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from common import PROJECT,LLM,atomic_json,sha256,trial_id
from experiment_common import load_candidates
from analyze_results import evaluate


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def main():
    base=Path(__file__).resolve().parent/"results"
    replay=PROJECT/json.loads((base/"latest_replay.json").read_text())["directory"]
    topk=PROJECT/json.loads((base/"latest_topk.json").read_text())["directory"]
    rm=json.loads((replay/"manifest.json").read_text())
    rs=json.loads((replay/"summary.json").read_text())
    checks=json.loads((replay/"checks.json").read_text())
    assert rs["state"]=="complete"
    for method,c in checks.items():
        assert c["passed"] and c["future_input_check_passed"]
        assert {x["chunk_frames"] for x in c["parity_checks"]}=={1,4,17,51}
    chunks=read_csv(replay/"chunk_metrics.csv");trials=read_csv(replay/"trial_metrics.csv")
    expected={trial_id(r):r["input_frames"] for r in rm["trials"]}
    nrepeat=rm["arguments"]["repeats"]
    assert len(trials)==len(expected)*nrepeat*2
    for method in ["tcn","gru"]:
        seen={(r["trial_id"],int(r["repeat"])) for r in trials if r["method"]==method}
        assert seen=={(ident,repeat) for ident in expected for repeat in range(nrepeat)}
        for tr in [r for r in trials if r["method"]==method]:
            cc=[r for r in chunks if r["method"]==method and r["trial_id"]==tr["trial_id"] and r["repeat"]==tr["repeat"]]
            assert sum(int(r["frames"]) for r in cc)==expected[tr["trial_id"]]
            assert abs(sum(float(r["compute_ms"]) for r in cc)-float(tr["compute_ms"]))<1e-6
        c=[r for r in chunks if r["method"]==method]
        result=next(r for r in rs["rows"] if r["method"]==method and r["length_group"]=="all")
        assert result["chunks"]==len(c)
        assert abs(result["chunk_p95_ms"]-np.quantile([float(r["compute_ms"]) for r in c],.95))<1e-9
        assert abs(result["queued_deadline_miss_fraction"]-sum(r["queued_deadline_miss"]=="True" for r in c)/len(c))<1e-12
    config=json.loads((topk/"manifest.json").read_text())["configuration"]
    summary=json.loads((topk/"summary.json").read_text())
    assert summary["state"]=="complete" and len(summary["rows"])==9
    events=[json.loads(l) for l in (topk/"timings.jsonl").read_text().splitlines()]
    keys={(r["method"],r["trial_id"],r["top_k"],r["repeat"]) for r in events}
    assert len(keys)==len(events)==len(config["trials"])*config["repeats"]*3*3
    assert keys=={(m,t,k,r) for m in ["no_neural","qwen","opt"] for t in config["trials"] for k in [1,5,10] for r in range(config["repeats"])}
    for event in events:
        assert event["wall_ms"]>0 and event["warmup_seconds_in_timing"]==0
        if event["method"]!="no_neural":
            assert event["actual_scored_candidates"]==event["top_k"]==len(event["neural_scores"])
            assert np.isfinite(event["neural_scores"]).all()
    frozen=load_candidates(PROJECT/"onegram_reranking_1426/candidates.json")
    assert sha256(PROJECT/"onegram_reranking_1426/candidates.json")==config["candidate_sha256"]
    split=json.loads((LLM/"prepared/split.json").read_text())
    assert all(split["assignments"][t]=="evaluation" for t in config["trials"])
    evaluation=[r for r in frozen["trials"] if split["assignments"][trial_id(r)]=="evaluation"]
    caches={}
    for method in ["qwen","opt"]:
        path=LLM/f"results/full_validation/remote/scores/{method}_scores.jsonl"
        caches[method]={r["trial_id"]:r for r in map(json.loads,path.read_text().splitlines())}
    for row in summary["rows"]:
        actual=evaluate(evaluation,frozen["summary"]["acoustic_scale"],row["alpha"],caches.get(row["method"]),row["top_k"])
        for k in ["word_edits","reference_words","wer","oracle_wer"]:assert actual[k]==row[k]
        selected=[r for r in events if r["method"]==row["method"] and r["top_k"]==row["top_k"]]
        grouped=defaultdict(list)
        for r in selected:grouped[r["trial_id"]].append(r["wall_ms"])
        assert abs(float(np.median([np.median(x) for x in grouped.values()]))-row["reranking_ms_p50"])<1e-9
    result={"passed":True,"replay_trials_per_model":len(expected),"replay_repeats":nrepeat,
        "replay_chunks_total":len(chunks),"replay_trial_records":len(trials),
        "topk_timing_trials":len(config["trials"]),"topk_repeats":config["repeats"],
        "topk_timing_records":len(events),"topk_actual_neural_candidates_scored":sum(r["actual_scored_candidates"] for r in events),
        "accuracy_evaluation_trials":len(evaluation),"accuracy_rows_recomputed":9,
        "all_outputs_inside_project":replay.is_relative_to(PROJECT) and topk.is_relative_to(PROJECT)}
    atomic_json(base/"verification.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
