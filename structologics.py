"""Official training/evaluation CLI. No pretrained model or external training corpus."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from runtime_paths import configure_cache, default_cache
import random
import time

def append(path,rows):
    with path.open("a",encoding="utf8") as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+"\n")

def summary(rows,elapsed):
    from collections import Counter
    n=len(rows)
    counts=Counter(r["status"] for r in rows)
    reasons=Counter(r.get("stop_reason") or r["status"] for r in rows)
    wins=sum(r["solved"] for r in rows)
    p=wins/n
    z=1.959963984540054
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    margin=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    actions=sum(r["steps"] for r in rows)
    families={}
    for r in rows:
        f=families.setdefault(r["family"],dict(count=0,solved=0))
        f["count"]+=1
        f["solved"]+=int(r["solved"])
    for f in families.values():f["success_rate"]=f["solved"]/f["count"]
    return dict(count=n,solved=wins,proved=counts["proved"],refuted=counts["refuted"],
                constructed=counts["constructed"],success_rate=p,
                wilson95=[max(0.,center-margin),min(1.,center+margin)],
                coverage=(n-counts["environment_error"]-counts["rejected"])/n,
                rejected=counts["rejected"],environment_errors=counts["environment_error"],
                widen_steps=sum(r["widen_steps"] for r in rows),
                retrieval_pages=sum(r["retrieval_pages"] for r in rows),
                stop_reasons=dict(reasons),families=families,
                invalid_rate=sum(r["invalid"] for r in rows)/max(1,actions),
                actions_per_second=actions/max(elapsed,1e-9),
                solves_per_second=wins/max(elapsed,1e-9),
                proofs_per_second=counts["proved"]/max(elapsed,1e-9),
                mean_success_proof_length=sum(r["proof_length"] or 0 for r in rows)/max(1,wins),
                mean_attempt_seconds=sum(r["seconds"] for r in rows)/n,wall_seconds=elapsed,
                library_reuses=sum(r["library_reuse"] for r in rows))

def main():
    p=argparse.ArgumentParser(prog="structologics")
    p.add_argument("command",choices=["smoke","pretrain","structure-eval","catalog","train","eval","research","export","publish"])
    p.add_argument("--device",default="cuda")
    p.add_argument("--component",choices=["all","lean","network"],default="all",help="Select smoke-test component")
    p.add_argument("--lean-version",default="v4.19.0")
    p.add_argument("--cache",type=Path,default=default_cache())
    p.add_argument("--lean-timeout",type=float,default=30,help="Timeout for a single Lean request")
    p.add_argument("--lean-project",type=Path)
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--ff",type=int,help="Feed-forward width; defaults to four times model width")
    p.add_argument("--recurrence",type=int,help="Shared reasoning steps; defaults to checkpoint value or 2")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--count",type=int,default=32)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--bootstrap-epochs",type=int,default=1,help="Generated, kernel-verified proof-program curriculum before unassisted search")
    p.add_argument("--depth",type=int,default=2)
    p.add_argument("--auto-curriculum",action="store_true",help="Generate and adapt the curriculum from unassisted outcomes, actual conjectures and certified knowledge; --epochs 0 runs continuously")
    p.add_argument("--family",choices=["logic","arithmetic","construction","object","refutation","mixed","research"],default="mixed")
    p.add_argument("--horizon",type=int,default=128,help="Maximum attempted expansions per task")
    p.add_argument("--seconds",type=float,default=60,help="Search deadline per task; in-flight Lean call may finish later")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--exploration",type=float,default=.1)
    p.add_argument("--policy",choices=["neural","uniform"],default="neural")
    p.add_argument("--strategy",choices=["frontier","sample"],default="frontier",help="Deterministic search or genuine sampled actor trajectories")
    p.add_argument("--tasks",type=Path)
    p.add_argument("--statement",help="Formal Lean proposition or type for research")
    p.add_argument("--intent",choices=["prove","refute","construct"],default="prove",
                   help="Prove a proposition, prove its negation, or construct an inhabitant")
    p.add_argument("--header",type=Path,help="Trusted Lean imports and theory context for research or catalog")
    p.add_argument("--catalog",type=Path,help="Native declaration catalog database")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--curriculum-from",type=Path,help="Start a new network at the requested dimensions using a saved course, knowledge and witnessed history; do not load old weights or optimizer")
    p.add_argument("--history",type=Path,action="append",help="Explicit relocated event history; repeat for each source")
    p.add_argument("--library",type=Path)
    p.add_argument("--premises",type=int,default=32,help="Premises per activation page (zero disables retrieval)")
    p.add_argument("--no-library",action="store_true")
    p.add_argument("--output",type=Path,default=Path("runs/default"))
    p.add_argument("--train-batch",type=int,default=64)
    p.add_argument("--validation-count",type=int,default=128)
    p.add_argument("--max-arity",type=int,default=2)
    p.add_argument("--support-count",type=int,default=2)
    p.add_argument("--query-count",type=int,default=2)
    p.add_argument("--model-dir",type=Path,help="Exported SafeTensors model directory")
    p.add_argument("--repo",help="Hugging Face namespace/model repository")
    p.add_argument("--public",action="store_true",help="Explicitly publish publicly")
    args=p.parse_args()
    args.cache=configure_cache(args.cache)
    if args.command in ("export","publish"):
        if not args.checkpoint:p.error("export and publish require --checkpoint")
        if args.command=="publish" and not args.repo:p.error("publish requires --repo")
        from model_artifact import export_checkpoint,publish
        metadata=export_checkpoint(args.checkpoint,args.output)
        print(json.dumps(metadata),flush=True)
        if args.command=="publish":
            print(json.dumps(publish(args.output,args.repo,args.public)),flush=True)
        return
    if sum(x is not None for x in (args.checkpoint,args.model_dir,args.curriculum_from))>1:
        p.error("choose one weight or curriculum source")
    if args.curriculum_from and (args.command!="train" or not args.auto_curriculum):
        p.error("--curriculum-from requires autonomous training")
    if args.command=="pretrain" and min(args.epochs,args.count,args.depth,args.max_arity,args.validation_count,args.support_count,args.query_count)<1:
        p.error("pretraining requires positive counts, depth and arity")
    if args.auto_curriculum and args.command!="train":p.error("automatic curriculum belongs to train")
    if args.command=="train" and args.epochs<0:p.error("epochs must be nonnegative")
    if args.command=="train" and args.epochs==0 and not args.auto_curriculum:p.error("continuous training requires --auto-curriculum")
    if args.command=="train" and (args.tasks or args.policy!="neural"):p.error("train uses autonomous tasks and neural policy")
    if args.command=="research" and bool(args.statement)==bool(args.tasks):p.error("research requires exactly one of --statement or --tasks")
    if args.statement and args.command!="research":p.error("--statement belongs to research")
    if args.intent!="prove" and not args.statement:p.error("--intent requires --statement; JSONL tasks carry their own intent")
    if args.header and args.command not in ("research","catalog"):p.error("--header belongs to research or catalog")
    if args.command=="research" and args.header and not args.statement:p.error("--header requires --statement")
    if (args.ff is not None and args.ff<1) or args.width<1 or args.heads<1 or args.width%args.heads or (args.recurrence is not None and args.recurrence<1):p.error("invalid network dimensions")
    if args.workers<1 or args.count<1 or args.horizon<1 or args.train_batch<1 or args.seconds<=0 or args.premises<0:p.error("positive budgets required")
    if args.command in ("catalog","train","eval","research") or (args.command=="smoke" and args.component!="network"):
        from math_environment import Task,Library,Environment,generate
        from lean_interact import LeanREPLConfig,LocalProject
        import shutil
        toolchain=(args.lean_project/"lean-toolchain").read_text(encoding="utf8").strip() if args.lean_project else "leanprover/lean4:"+args.lean_version
        os.environ["ELAN_TOOLCHAIN"]=toolchain
        elan=Path.home()/".elan"/"bin"
        lake=shutil.which("lake") or str(elan/("lake.exe" if os.name=="nt" else "lake"))
        # Do not create a separate environment authority; use upstream LeanInteract.
        if args.lean_project:
            config=LeanREPLConfig(project=LocalProject(directory=args.lean_project.resolve(),lake_path=lake,auto_build=False),lake_path=lake,cache_dir=args.cache/"repl")
        else:
            config=LeanREPLConfig(lean_version=args.lean_version,lake_path=lake,cache_dir=args.cache/"repl")
        if args.command=="catalog":
            from catalog import export_catalog
            header=args.header.read_text(encoding="utf8") if args.header else ""
            env=Environment(config,args.lean_timeout)
            try:
                print(json.dumps(export_catalog(env,header,toolchain,args.output)),flush=True)
            finally:
                env.close()
            return
        if args.command=="smoke":
            env=Environment(config,args.lean_timeout)
            try:
                state=env.start(Task("∀ P : Prop, P → P"))
                assert env.expand(state,"rfl")== (None,False)
                from structural_core import Program
                term=Program().emit("emit local 1")
                for a in ("intro P","intro h","refine "+term.render()):
                    state,won=env.expand(state,a)
                assert won
                proof=state.path
                state=env.start(Task("True"))
                probe=Program(kind="probe").emit("emit constant True")
                state,won=env.expand(state,probe.submission(state.graph,len(state.path)))
                assert state is not None and not won
                state,won=env.expand(state,"all_goals exact True.intro")
                assert won and env.questions
                generated_question=env.questions[-1]
                question_state=env.start(generated_question)
                _,won=env.expand(question_state,"exact True.intro")
                assert won
                state=env.start(Task("True"))
                term=Program(kind="discovery").emit("emit constant True.intro")
                state,won=env.expand(state,term.submission(state.graph,len(state.path)))
                assert state is not None and env.questions
                discovery=env.questions[-1]
                state=env.start(discovery)
                _,won=env.expand(state,discovery.witness[0])
                assert won
                print(json.dumps({"generated_witness_task":discovery.statement,"generated_question":generated_question.statement,"lean_verified":True,"proof":proof,"native_probe":True,"probe_proof":state.path}),flush=True)
            finally: env.close()
            if args.component=="lean":return
    import torch
    from torch.nn import functional as F
    from research_model import Policy
    from structural_core import sample_graph
    if args.device=="cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable; use --device cpu explicitly for diagnostics")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    source=args.checkpoint or args.curriculum_from
    checkpoint=torch.load(source,map_location="cpu",weights_only=True) if source else None
    if args.curriculum_from:
        checkpoint.pop("model")
        checkpoint.pop("optimizer")
        history=checkpoint["training"]
        history["model_generation"]=history.get("model_generation",0)+1
        history["source_arch"]=checkpoint["arch"]
        history["structure_updates"]=history["policy_updates"]=0
        history["stage"]="untrained"
    exported=json.loads((args.model_dir/"config.json").read_text(encoding="utf8")) if args.model_dir else None
    arch=checkpoint["arch"] if args.checkpoint else (exported["arch"] if exported else dict(width=args.width,recurrence=2,heads=args.heads,ff=args.ff or 4*args.width))
    arch=dict(arch)
    if args.recurrence is not None:arch["recurrence"]=args.recurrence
    model=Policy(**arch).to(args.device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,fused=args.device.startswith("cuda"))
    seen=set(checkpoint["seen"]) if checkpoint else set()
    if args.checkpoint:
        model.load_state_dict(checkpoint["model"])
        if args.command in ("train","pretrain"):
            opt.load_state_dict(checkpoint["optimizer"])
            for group in opt.param_groups:group["lr"]=args.lr
    if args.model_dir:
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(args.model_dir/"model.safetensors")))
    if args.command=="pretrain":
        from learning import pretrain
        pretrain(model,opt,args,arch,checkpoint)
        return
    if args.command=="structure-eval":
        if not (args.checkpoint or args.model_dir):p.error("structure-eval requires model weights")
        from learning import measure,measure_choices,measure_derivations,measure_groups
        seed=-(1<<62)+(args.seed<<32)
        result=dict(phase="independent_synthetic_evaluation",seed=args.seed,
                    structure=measure(model,args,seed,args.depth,args.max_arity),
                    construction=measure_choices(model,args,seed-args.validation_count,
                                                 args.depth,args.max_arity),
                    derivation=measure_derivations(model,args,seed-(1<<40),args.depth,args.max_arity),
                    uniform_derivation=measure_derivations(None,args,seed-(1<<40),args.depth,args.max_arity),
                    induction=measure_groups(model,args,seed-(1<<41),args.depth,args.max_arity),
                    arch=arch)
        args.output.mkdir(parents=True,exist_ok=True)
        append(args.output/"metrics.jsonl",[result])
        print(json.dumps(result),flush=True)
        return
    if args.command=="smoke":
        from structural_core import Program
        graph=sample_graph()
        program=Program.operator()
        for action in ("emit bind","emit union","emit domain 0","emit domain 1",
                       "emit map_bound 0","emit map_bound 0","emit source_bound 0"):
            program=program.emit(action)
        graph=program.observe(graph,install=True)
        logits,v,frames=model([graph],[["assumption","intro h"]],return_frames=True)
        logits,v,_=model([graph],[["assumption","intro h"]],frames=frames,recurrence=1,return_frames=True)
        _,_,prediction,target=model([sample_graph()],[[]],completion=True)
        loss=logits[0].sum()+v.sum()+F.cross_entropy(prediction.float(),target)
        loss.backward()
        opt.step()
        if args.device.startswith("cuda"):torch.cuda.synchronize()
        print(json.dumps({"device":str(v.device),"parameters":sum(x.numel() for x in model.parameters()),"backward":True,"optimizer_step":True,"structure_completion":True,"ordered_joint_operator":True,"persistent_recurrence":True,"loss_finite":bool(torch.isfinite(logits[0]).all().item()),"torch":torch.__version__}))
        return
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/"metrics.jsonl").exists():p.error("choose a fresh run directory")
    from search import run_batch
    from learning import structure_batch,on_policy_update,train_witnesses,EventHistory,synthetic_update
    from catalog import Catalog
    if args.auto_curriculum and checkpoint and args.library is None and not args.no_library:
        source=checkpoint.get("training",{}).get("library_source")
        if source:args.library=Path(source)
    if args.auto_curriculum and checkpoint and args.catalog is None:
        source=checkpoint.get("training",{}).get("catalog_source")
        if source:args.catalog=Path(source)
    lib=Library(args.library,Catalog(args.catalog) if args.catalog else None)
    if lib.catalog and lib.catalog.metadata["toolchain"]!=toolchain:
        lib.close()
        p.error("catalog must use the same Lean toolchain")
    seen.update(lib.entries)
    if args.command in ("eval","research") and not (args.checkpoint or args.model_dir) and args.policy=="neural":p.error("eval and research require model weights for neural policy")
    (args.output/"config.json").write_text(json.dumps({**vars(args),"arch":arch,"torch":torch.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None},default=str,indent=2),encoding="utf8")
    training=dict((checkpoint or {}).get("training", (exported or {}).get("training", {})))
    structure_updates=training.get("structure_updates",0)
    policy_updates=training.get("policy_updates",0)
    formal_proofs=training.get("formal_proofs",0)
    replay_episodes=training.get("replay_episodes",0)
    event_path=args.output/"events.jsonl"
    sources=(args.history or training.get("event_sources",[])) if args.command=="train" else []
    args.model_generation=training.get("model_generation",0)
    history=EventHistory([*sources,event_path]) if args.command=="train" else None
    curriculum=None
    if args.auto_curriculum:
        from curriculum import Curriculum
        curriculum=Curriculum(args.seed,training.get("curriculum"),lib.catalog.metadata["header"] if lib.catalog else "")
    envs=[]
    try:
        envs=[Environment(config,args.lean_timeout) for _ in range(args.workers)]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            cursor=args.seed if args.command=="train" else args.seed+2**40
            from itertools import count
            from collections import deque
            epochs=count() if curriculum and args.epochs==0 else range(args.epochs if args.command=="train" else 1)
            for epoch in epochs:
                args.teacher=args.command=="train" and args.strategy=="frontier" and epoch<args.bootstrap_epochs
                if curriculum:
                    if lib.catalog and "native_curriculum" not in curriculum.pending:
                        names,curriculum.catalog_cursor=lib.catalog.curriculum_names(args.seed,curriculum.catalog_cursor,len(envs))
                        futures=[pool.submit(env.seed_question,name,curriculum.header,curriculum.catalog_cursor+i)
                                 for i,(env,name) in enumerate(zip(envs,names))]
                        for future in futures:curriculum.offer(future.result(),seen)
                    data,coordinates=curriculum.take(args.count,lib,seen,args.no_library)
                    args.teacher=False
                    round_keys={t.key for t in data}
                elif args.statement:
                    header=args.header.read_text(encoding="utf8") if args.header else ""
                    data=[Task(args.statement,imports=header,name="human_problem",intent=args.intent)]
                elif args.tasks:
                    data=[Task(**json.loads(l)) for l in args.tasks.read_text(encoding="utf8").splitlines() if l.strip()]
                else:
                    data=lib.take_abstractions(seen,args.count) if args.command=="train" and not args.no_library else []
                    local={task.key for task in data}
                    # Exact statement disjointness, not a claim of semantic disjointness.
                    limit=args.count*1000
                    for _ in range(limit):
                        if len(data)>=args.count:break
                        families={"mixed":("logic","arithmetic","construction"),
                                  "research":("logic","arithmetic","construction","object","refutation")}
                        choices=families.get(args.family,(args.family,))
                        family=choices[cursor%len(choices)]
                        task=generate(cursor,args.depth,family,args.max_arity);cursor+=1
                        if task.key not in seen and task.key not in local:
                            data.append(task);local.add(task.key)
                        if len(data)==args.count:break
                    if len(data)!=args.count:raise RuntimeError("generated task space exhausted; increase depth or change family")
                start=time.perf_counter();rows=[];recovery=[];synthetic=[]
                initial_bytes=sum(f.stat().st_size for f in args.output.iterdir() if f.is_file())
                if args.device.startswith("cuda"):torch.cuda.reset_peak_memory_stats(args.device)
                work=deque((data[k:k+args.workers],args.teacher) for k in range(0,len(data),args.workers))
                while work:
                    active,guided=work.popleft()
                    args.teacher=guided
                    model.eval()
                    args.actor_version=structure_updates+policy_updates
                    searches=run_batch(envs[:len(active)],active,model,args,pool,lib)
                    results=[s.result() for s in searches]
                    if args.command=="research":
                        from math_environment import export_discovery
                        for s,result in zip(searches,results):
                            if s.proof is not None:
                                result["certificate"]=str(export_discovery(s.task,s.proof,s.env.lemmas,args.output))
                    if curriculum and guided:
                        recovery.extend(results)
                        append(args.output/"recovery.jsonl",results)
                    else:
                        rows.extend(results)
                        append(args.output/"attempts.jsonl",results)
                    if curriculum and guided:
                        for search in searches:curriculum.offer(search.env.questions,seen,round_keys)
                    if curriculum and not guided:
                        curriculum.observe(searches,coordinates,seen,round_keys)
                        if args.strategy=="frontier":
                            failed=[s.task for s in searches if not s.proof and s.task.witness and not s.error and not s.rejection]
                            if failed:work.append((failed,True))
                    historical=history.sample(len(active)) if history else []
                    append(event_path,(row for s in searches for row in s.event_rows()))
                    if history:
                        history.refresh(event_path)
                        replay_episodes+=sum(r[0]=="value" for r in historical)
                    if args.command=="train":
                        model.train()
                        # Dense self-supervision on all observed structures, even failed searches.
                        if args.strategy=="sample":
                            policy_updates+=on_policy_update(model,opt,searches,args)
                        observed=[(d.observation,d.candidates) for s in searches for d in s.decisions]
                        random.shuffle(observed)
                        for i in range(0,len(observed),args.train_batch):
                            batch=observed[i:i+args.train_batch]
                            result=structure_batch(model,[g for g,c in batch],[c for g,c in batch])
                            if result is None:continue
                            loss,_,_=result
                            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                            structure_updates+=1
                        policy_updates+=train_witnesses(model,opt,searches,args,historical)
                        if curriculum and not guided:
                            specs=curriculum.synthetic_specs(active,coordinates)
                            for i in range(0,len(specs),args.train_batch):
                                stats=synthetic_update(model,opt,args,specs[i:i+args.train_batch])
                                synthetic.append(stats)
                                structure_updates+=1
                        for s in searches:
                            formal_proofs+=int(s.proof is not None)
                            seen.add(s.task.key)
                            if s.proof and not args.no_library:lib.add(s.task,s.proof,s.root.graph)
                    if curriculum:
                        import psutil
                        # All native branch handles are dead at this boundary.
                        # Retire the largest owned workers only if another
                        # resident batch would exceed available physical RAM.
                        resident=sorted(((e.server.get_memory_usage(),i,e) for i,e in enumerate(envs)),reverse=True)
                        total=sum(m for m,_,_ in resident)*1024**2
                        available=psutil.virtual_memory().available
                        for mb,_,env in resident:
                            if total<=available:break
                            env.close()
                            env.bases.clear()
                            total-=mb*1024**2
                            available+=mb*1024**2
                metric=summary(rows,time.perf_counter()-start)
                if args.tasks:
                    manifest_path=args.tasks.with_suffix(".manifest.json")
                    if manifest_path.exists():
                        manifest=json.loads(manifest_path.read_text(encoding="utf8"))
                        total=manifest["total"]
                        metric.update(benchmark=manifest["dataset"],benchmark_revision=manifest["revision"],
                                      benchmark_split=manifest["split"],benchmark_total=total,
                                      benchmark_exported=manifest["exported"],
                                      benchmark_input_coverage=len(rows)/total,
                                      benchmark_solve_rate=metric["solved"]/total)
                metric.update(epoch=epoch,phase="auto_curriculum" if curriculum else "bootstrap" if args.teacher else "search",thought_steps=sum(r["thought_steps"] for r in rows),construction_steps=sum(r["construction_steps"] for r in rows),operator_installs=sum(r["operator_installs"] for r in rows),probes=sum(r["probes"] for r in rows),refutation_probes=sum(r["refutation_probes"] for r in rows),discoveries=sum(r["discoveries"] for r in rows),teacher_steps=sum(r["teacher_steps"] for r in rows),exact_steps=sum(r["exact_steps"] for r in rows),neural_states=sum(r["neural_states"] for r in rows),library_size=len(lib.entries),abstraction_candidates=len(lib.patterns),seen=len(seen),peak_cuda_bytes=torch.cuda.max_memory_allocated(args.device) if args.device.startswith("cuda") else None)
                metric["model_generation"]=args.model_generation
                metric["parameters"]=sum(p.numel() for p in model.parameters())
                metric["replay_episodes"]=replay_episodes
                if curriculum:
                    metric["curriculum"]=curriculum.report()
                    metric["guided_recovery"]={"attempted":len(recovery),"solved":sum(r["solved"] for r in recovery)}
                    metric["synthetic_curriculum"]={"groups":sum(r["groups"] for r in synthetic),
                        "group_loss":sum(r["group_loss"]*r["groups"] for r in synthetic)/max(1,sum(r["groups"] for r in synthetic)),
                        "masked_edges":sum(r["masked"] for r in synthetic)}
                metric.update(abstraction_attempted=sum(r["family"]=="abstraction" for r in rows),
                              abstraction_proved=sum(r["family"]=="abstraction" and r["solved"] for r in rows))
                append(args.output/"metrics.jsonl",[metric])
                print(json.dumps(metric),flush=True)
                if args.command=="train":
                    lib.save(args.output/"library.jsonl")
                    training.update(stage="formal_search" if policy_updates else training.get("stage","untrained"),
                                    structure_updates=structure_updates,policy_updates=policy_updates,
                                    formal_proofs=formal_proofs,formal_evidence=metric,
                                    event_sources=[str(p) for p in history.paths],replay_episodes=replay_episodes)
                    if curriculum:
                        training.update(curriculum=curriculum.snapshot(),library_source=str((args.output/"library.jsonl").resolve()) if not args.no_library else None,
                                        catalog_source=str(args.catalog.resolve()) if args.catalog else None)
                    pending_checkpoint=args.output/"model.pending"
                    torch.save(dict(arch=arch,model=model.state_dict(),optimizer=opt.state_dict(),
                                    seen=sorted(seen),training=training),pending_checkpoint)
                    pending_checkpoint.replace(args.output/"model.pt")
                    if curriculum and args.epochs==0:
                        import shutil
                        grown=sum(f.stat().st_size for f in args.output.iterdir() if f.is_file())-initial_bytes
                        if shutil.disk_usage(args.output).free<=max(grown, (args.output/"model.pt").stat().st_size):
                            print(json.dumps({"stop_reason":"insufficient_disk_for_next_round","round":curriculum.round}),flush=True)
                            break
    finally:
        for e in envs:e.close()
        lib.close()

if __name__=="__main__":main()
