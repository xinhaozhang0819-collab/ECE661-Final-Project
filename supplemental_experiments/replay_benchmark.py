"""Matched FP32 cached GRU/TCN replay of recorded validation inputs. No training."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from common import PROJECT, atomic_json, csv_write, device_for, import_tcn, length_sample, memory, output_dir, provenance, register, release, sha256, sync, trial_id


class CachedGRU:
    """Cache valid smoothing, strided patches and recurrent state without looking ahead."""
    def __init__(self, wrapper, tcn):
        self.wrapper,self.model,self.tcn=wrapper,wrapper.original,tcn
    def new_stream(self): return {"raw":None,"patch":None,"hidden":None}
    def stream_chunk(self,x,day,state):
        m=self.model
        raw=x if state["raw"] is None else torch.cat((state["raw"],x),1)
        k=len(self.tcn.gaussian_kernel())
        if raw.shape[1]<k:
            state["raw"]=raw;return None
        smoothed=self.tcn.smooth_valid(raw)
        state["raw"]=raw[:,-(k-1):].detach()
        weights=m.day_weights[day][None]
        bias=m.day_biases[day][None]
        adapted=m.day_layer_activation(torch.einsum("btd,bdk->btk",smoothed,weights)+bias)
        if m.input_dropout>0: adapted=m.day_layer_dropout(adapted)
        patches=adapted if state["patch"] is None else torch.cat((state["patch"],adapted),1)
        if patches.shape[1]<m.patch_size:
            state["patch"]=patches;return None
        unfolded=patches.unfold(1,m.patch_size,m.patch_stride).permute(0,1,3,2)
        flat=unfolded.reshape(unfolded.shape[0],unfolded.shape[1],-1)
        state["patch"]=patches[:,flat.shape[1]*m.patch_stride:].detach()
        h=state["hidden"]
        if h is None: h=m.h0.expand(m.n_layers,x.shape[0],m.n_units).contiguous()
        z,state["hidden"]=m.gru(flat,h)
        state["hidden"]=state["hidden"].detach()
        return m.out(z)


def replay_once(streamer,x,day,device,chunk_frames,record=False):
    state=streamer.new_stream();outputs=[];timings=[];finish=0.0;first_output=None
    for first in range(0,len(x),chunk_frames):
        chunk=x[first:first+chunk_frames]
        sync(device);start=perf_counter()
        z=streamer.stream_chunk(chunk[None].to(device),day,state)
        sync(device);elapsed=perf_counter()-start
        arrival=(first+len(chunk))*.02
        finish=max(arrival,finish)+elapsed
        if z is not None:
            outputs.append(z)
            if first_output is None: first_output=arrival
        if record:
            timings.append({"chunk_index":first//chunk_frames,"frames":len(chunk),
                "compute_ms":elapsed*1000,"arrival_interval_ms":len(chunk)*20,
                "compute_over_interval":elapsed>len(chunk)*.02,
                "queued_response_ms":(finish-arrival)*1000,
                "queued_deadline_miss":finish>arrival+len(chunk)*.02,
                "output_steps":0 if z is None else z.shape[1]})
    if not outputs: raise ValueError("Trial too short to emit any output")
    return torch.cat(outputs,1),timings,first_output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="mps",choices=["mps","cpu","cuda","auto"])
    p.add_argument("--trials",type=int,default=30)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--chunk-frames",type=int,default=4)
    p.add_argument("--output-dir")
    args=p.parse_args()
    if args.repeats<1 or args.chunk_frames<1: p.error("Positive repeats and chunk size required")
    torch.set_num_threads(4);torch.manual_seed(661)
    device=device_for(args.device);out=output_dir("replay",device,args.output_dir)
    if (out/"summary.json").exists(): raise FileExistsError("Choose a new output directory; completed results are preserved.")
    tcn=import_tcn()
    weights=torch.load(PROJECT/"TCN/tcn_inference_weights.pt",map_location="cpu",weights_only=True)
    cfg=tcn.Config(**weights["config"]);sessions=weights["sessions"]
    records=tcn.index_split(PROJECT/"hdf5_data_final",sessions,"val")
    refs=json.loads((PROJECT/"onegram_reranking_1426/validation_trials.json").read_text())["trials"]
    by_id={trial_id(r):r for r in refs}
    assert len(records)==len(refs)==1426
    for row in records:
        ref=by_id[trial_id(row)]
        assert row["input_frames"]==ref["input_frames"] and row["reference_phoneme_ids"]==ref["reference_phoneme_ids"]
    chosen=length_sample(records,args.trials,lambda r:r["input_frames"])
    q=np.quantile([r["input_frames"] for r in records],[1/3,2/3])
    for row in chosen:
        row["length_group"]="short" if row["input_frames"]<=q[0] else ("medium" if row["input_frames"]<=q[1] else "long")
    dataset=tcn.Trials(chosen)
    examples=[dataset[i] for i in range(len(chosen))]
    manifest={"arguments":vars(args),"device":str(device),"precision":"float32","batch_size":1,
        "frame_ms":20,"sampling":"30 deterministic length quantiles by default, including shortest and longest; no accuracy-based selection",
        "trials":[{k:r[k] for k in ["session","block","trial","input_frames","length_group"]} for r in chosen],
        "recording_sessions":len({r["session"] for r in chosen}),
        "length_group_threshold_frames":q.tolist(),"provenance":provenance(),
        "checkpoint_sha256":sha256(PROJECT/"TCN/tcn_inference_weights.pt"),
        "timing_scope":"raw chunk transfer + valid smoothing + day adaptation + cached neural forward + device synchronization; HDF5 I/O and text decoding excluded",
        "simulation":"offline recorded-signal replay with logical arrival times; no wall-clock sleeping",
        "preprocessing_wait_ms":(len(tcn.gaussian_kernel())-1+cfg.patch_size)*20,
        "limitations":["Neural-stage computational feasibility only; candidate generation and LMs are not included.",
                       "Same validation set as prior experiments; this is not an independent accuracy test.",
                       "MPS counters are samples, not a continuous peak-memory measurement."]}
    atomic_json(out/"manifest.json",manifest)
    all_chunks=[];trial_rows=[];checks={};summaries=[]
    with torch.inference_mode():
        for method in ["tcn","gru"]:
            if method=="tcn":
                model=tcn.TCNDecoder(len(sessions),cfg);model.load_state_dict(weights["model_state_dict"],strict=True)
                model=model.to(device).eval();streamer=model
            else:
                model,gru_args=tcn.load_gru(PROJECT/"t15_pretrained_rnn_baseline",device)
                assert gru_args["dataset"]["sessions"]==sessions
                streamer=CachedGRU(model,tcn)
            warm_start=perf_counter();check_rows=[]
            # Check caches across several chunk sizes before accepting any timing.
            for j in sorted(set([0,len(examples)//2,len(examples)-1])):
                x,_,day,_=examples[j]
                x=x[:min(len(x),256)]  # full-length parity is also checked on every measured trial
                full=model(x[None].to(device),torch.tensor([day],device=device));sync(device)
                for chunk_size in [1,4,17,51]:
                    streamed,_,_=replay_once(streamer,x,day,device,chunk_size)
                    torch.testing.assert_close(full,streamed,rtol=1e-3,atol=1e-3)
                    check_rows.append({"trial_id":trial_id(chosen[j]),"chunk_frames":chunk_size,
                        "input_frames":len(x),"max_abs_error":float((streamed-full).abs().max()),
                        "same_greedy_phonemes":tcn.decode_ctc(full[0])==tcn.decode_ctc(streamed[0])})
                # Changing future frames must not change outputs timestamped before the change.
                cut=len(x)//2
                altered=x.clone();altered[cut:]+=torch.randn_like(altered[cut:])*.5
                other=model(altered[None].to(device),torch.tensor([day],device=device));sync(device)
                count=int(np.sum(tcn.output_end_frames(full.shape[1],cfg)<cut))
                assert count>0
                torch.testing.assert_close(full[:,:count],other[:,:count],rtol=1e-5,atol=1e-5)
            checks[method]={"passed":True,"parity_checks":check_rows,"future_input_check_passed":True,
                            "excluded_warmup_and_preflight_seconds":perf_counter()-warm_start}
            atomic_json(out/"checks.json",checks)
            method_chunks=[]
            for i,(record,example) in enumerate(zip(chosen,examples)):
                x,_,day,_=example
                for repeat in range(args.repeats):
                    streamed,chunks,first=replay_once(streamer,x,day,device,args.chunk_frames,True)
                    full=model(x[None].to(device),torch.tensor([day],device=device));sync(device)
                    torch.testing.assert_close(full,streamed,rtol=1e-3,atol=1e-3)
                    for row in chunks:
                        row.update(method=method,trial_id=trial_id(record),repeat=repeat,length_group=record["length_group"])
                    all_chunks.extend(chunks);method_chunks.extend(chunks)
                    comp=sum(c["compute_ms"] for c in chunks)
                    trial_rows.append({"method":method,"trial_id":trial_id(record),"repeat":repeat,
                        "length_group":record["length_group"],"input_frames":len(x),"signal_seconds":len(x)*.02,
                        "compute_ms":comp,"compute_to_signal_ratio":comp/(len(x)*20),
                        "first_output_arrival_ms":first*1000,
                        "max_full_stream_error":float((streamed-full).abs().max()),
                        "same_greedy_phonemes":tcn.decode_ctc(full[0])==tcn.decode_ctc(streamed[0]),
                        "deadline_misses":sum(c["queued_deadline_miss"] for c in chunks)})
                if (i+1)%5==0 or i+1==len(chosen):
                    print(f"{method}: {i+1}/{len(chosen)} trials, {args.repeats} repeats",flush=True)
                    csv_write(out/"trial_metrics.csv",trial_rows)
                    atomic_json(out/"status.json",{"state":"running","method":method,"trials_done":i+1})
            for group in ["all","short","medium","long"]:
                c=[r for r in method_chunks if group=="all" or r["length_group"]==group]
                tr=[r for r in trial_rows if r["method"]==method and (group=="all" or r["length_group"]==group)]
                if not c:continue
                summaries.append({"method":method,"length_group":group,"trials":len({r["trial_id"] for r in tr}),
                    "repeats":args.repeats,"chunks":len(c),
                    "chunk_p50_ms":float(np.median([r["compute_ms"] for r in c])),
                    "chunk_p95_ms":float(np.quantile([r["compute_ms"] for r in c],.95)),
                    "chunk_max_ms":max(r["compute_ms"] for r in c),
                    "compute_to_signal_ratio":sum(r["compute_ms"] for r in tr)/(sum(r["signal_seconds"] for r in tr)*1000),
                    "compute_over_interval_fraction":sum(r["compute_over_interval"] for r in c)/len(c),
                    "queued_deadline_miss_fraction":sum(r["queued_deadline_miss"] for r in c)/len(c),
                    "queued_response_p95_ms":float(np.quantile([r["queued_response_ms"] for r in c],.95)),
                    "first_output_arrival_ms":min(r["first_output_arrival_ms"] for r in tr),
                    "all_greedy_predictions_match":all(r["same_greedy_phonemes"] for r in tr),
                    **memory(device)})
            del full,other,streamed,streamer,model;release(device)
    csv_write(out/"chunk_metrics.csv",all_chunks);csv_write(out/"trial_metrics.csv",trial_rows)
    csv_write(out/"comparison.csv",summaries)
    atomic_json(out/"summary.json",{"state":"complete","rows":summaries,"manifest":"manifest.json","checks":"checks.json"})
    atomic_json(out/"status.json",{"state":"complete"});register("replay",out)
    print("Saved replay results:",out,flush=True)


if __name__=="__main__": main()
