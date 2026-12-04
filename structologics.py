"""Official CLI: autonomous generation, verified rollouts, actor-critic and evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time
import torch
from torch.distributions import Categorical
from torch.nn import functional as F
from lean_interact import LeanREPLConfig, LocalProject
from math_environment import Environment, generate, actions, Task
from research_model import Policy

def tasks(args, epoch):
    if args.tasks:
        with open(args.tasks,encoding="utf8") as f:
            return [Task(**json.loads(line)) for line in f if line.strip()]
    # Disjoint seed namespaces; evaluation never trains.
    base = args.seed + (epoch * args.count if args.command=="train" else 2**40)
    return [generate(base+i,args.depth) for i in range(args.count)]

def rollout(envs, batch, model, args, pool):
    states = list(pool.map(lambda p:p[0].start(p[1]),zip(envs,batch)))
    active = list(range(len(batch)))
    records = [[] for _ in batch]
    wins = [False]*len(batch)
    steps = [0]*len(batch)
    invalid = [0]*len(batch)
    start = time.perf_counter()
    for _ in range(args.horizon):
        if not active: break
        obs = [states[i] for i in active]
        choices = [actions(s) for s in obs]
        logits,values = model(obs,choices)
        dists = [Categorical(logits=l if args.policy=="neural" else torch.zeros_like(l)) for l in logits]
        picks = [d.sample() for d in dists]
        selected = [a[p.item()] for a,p in zip(choices,picks)]
        results = list(pool.map(lambda p: p[0].step(p[1]),[(envs[i],a) for i,a in zip(active,selected)]))
        pending = []
        for j,(i,(state,won,valid)) in enumerate(zip(active,results)):
            steps[i]+=1
            invalid[i]+=int(not valid)
            records[i].append((dists[j].log_prob(picks[j]),values[j],dists[j].entropy()))
            states[i]=state
            wins[i]=won
            if state and not won: pending.append(i)
        active=pending
    logs = [{"name":t.name,"statement":t.statement,"proved":w,"proof_length":len(e.history) if w else None,"steps":s,"invalid":v,"proof":e.history if w else None} for t,w,s,v,e in zip(batch,wins,steps,invalid,envs)]
    return records,wins,logs,time.perf_counter()-start

def main():
    p=argparse.ArgumentParser(prog="structologics")
    p.add_argument("command",choices=["train","eval","smoke"])
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--lean-version",default="v4.19.0")
    p.add_argument("--lean-project",type=Path,help="Built Lake project compatible with the benchmark")
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--recurrence",type=int,default=2)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--count",type=int,default=32)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--depth",type=int,default=1)
    p.add_argument("--horizon",type=int,default=24)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--entropy",type=float,default=.01)
    p.add_argument("--discount",type=float,default=.99)
    p.add_argument("--policy",choices=["neural","uniform"],default="neural")
    p.add_argument("--tasks",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output",type=Path,default=Path("runs/default"))
    args=p.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.output.mkdir(parents=True,exist_ok=True)
    model=Policy(args.width,args.heads,args.recurrence).to(args.device)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint,map_location=args.device,weights_only=True))
    model.train(args.command=="train")
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    config=LeanREPLConfig(project=LocalProject(directory=str(args.lean_project.resolve()))) if args.lean_project else LeanREPLConfig(lean_version=args.lean_version)
    if args.command=="smoke":
        env=Environment(config)
        state=env.start(Task("∀ P : Prop, P → P"))
        for a in ("intro","intro","assumption"):
            state,won,valid=env.step(a)
        if not won: raise RuntimeError("Lean certificate replay failed")
        logits,v=model(["P : Prop\n⊢ P"],[["assumption","intro"]])
        print(json.dumps({"verified":won,"device":str(v.device),"parameters":sum(x.numel() for x in model.parameters())}))
        return
    if args.command=="train" and args.tasks:
        p.error("external datasets are evaluation-only in the autonomous track")
    if args.command=="train" and args.policy!="neural":
        p.error("training requires neural policy")
    envs=[Environment(config) for _ in range(args.workers)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for ep in range(args.epochs if args.command=="train" else 1):
            data=tasks(args,ep)
            all_logs=[]; elapsed=0
            for k in range(0,len(data),len(envs)):
                batch=data[k:k+len(envs)]
                with torch.set_grad_enabled(args.command=="train"):
                    rec,win,logs,dt=rollout(envs[:len(batch)],batch,model,args,pool)
                    if args.command=="train":
                        terms=[]
                        for history,success in zip(rec,win):
                            for j,(logp,v,entropy) in enumerate(history):
                                target=v.new_tensor(float(success)*args.discount**(len(history)-1-j))
                                terms.append(-logp*(target-v.detach().sigmoid())+F.binary_cross_entropy_with_logits(v,target)-args.entropy*entropy)
                        opt.zero_grad(set_to_none=True)
                        torch.stack(terms).mean().backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                        opt.step()
                all_logs.extend(logs);elapsed+=dt
            metric={"epoch":ep,"count":len(all_logs),"success_rate":sum(x["proved"] for x in all_logs)/len(all_logs),"actions_per_second":sum(x["steps"] for x in all_logs)/max(elapsed,1e-9),"invalid_rate":sum(x["invalid"] for x in all_logs)/max(sum(x["steps"] for x in all_logs),1),"rollout_seconds":elapsed}
            metric["proofs_per_second"]=sum(x["proved"] for x in all_logs)/max(elapsed,1e-9)
            metric["device"]=str(args.device)
            metric["peak_cuda_bytes"]=torch.cuda.max_memory_allocated(args.device) if str(args.device).startswith("cuda") else None
            metric["mean_success_proof_length"]=sum(x["proof_length"] or 0 for x in all_logs)/max(sum(x["proved"] for x in all_logs),1)
            print(json.dumps(metric),flush=True)
            with (args.output/"metrics.jsonl").open("a",encoding="utf8") as f: f.write(json.dumps(metric)+"\n")
            with (args.output/"attempts.jsonl").open("a",encoding="utf8") as f:
                for row in all_logs: f.write(json.dumps(row,ensure_ascii=False)+"\n")
            if args.command=="train": torch.save(model.state_dict(),args.output/"model.pt")

if __name__=="__main__": main()
