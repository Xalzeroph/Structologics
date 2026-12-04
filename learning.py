"""Native structural self-supervision, independent of Lean availability.

The synthetic stream is a well-typed, finite, many-sorted term algebra. It
contains no human proof trajectories and claims no Lean certificate. It shares
the exact Graph representation and RSLN parameters with formal search.
"""
import json
import random
import time

import torch
from torch.nn import functional as F

from structural_core import Builder
from construction import Derivation, generate as generate_problem


def generate_structure(seed, compositions, max_arity):
    rng = random.Random(seed)
    b = Builder()
    type_count = rng.randint(2, max_arity+2)
    types = [b.add("const", f"T{rng.getrandbits(96):024x}") for _ in range(type_count)]
    pools = [[] for _ in types]
    locals_, names, functions = [], [], []
    records = []

    def local(typ):
        i = len(locals_)
        name, ident = f"x{i}", f"v{i}"
        locals_.append(b.add("local", name+":"+ident, (typ,)))
        names.append(name)
        return b.add("fvar", ident)

    for i, typ in enumerate(types):
        pools[i].append(local(typ))

    # Each function is a typed declaration; generated terms are only formed
    # by applying it to terms of the corresponding domain types.
    for _ in range(max(type_count, compositions)):
        inputs = tuple(rng.randrange(type_count) for _ in range(rng.randint(1, max_arity)))
        output = rng.randrange(type_count)
        typ = types[output]
        for index in reversed(inputs):
            typ = b.add("forall", "anonymous:default", (types[index], typ))
        functions.append((local(typ), inputs, output))

    for _ in range(compositions):
        function, inputs, output = rng.choice(functions)
        term = function
        for index in inputs:
            term = b.add("app", children=(term, rng.choice(pools[index])))
        pools[output].append(term)
        records.append(b.add("typed_term", children=(types[output], term)))
    root = b.add("structure", children=tuple(records+locals_))
    return b.graph((root,), names)


def structure_batch(model, graphs, candidates=None):
    if candidates is None:
        candidates = [[] for _ in graphs]
    _, _, prediction, target = model(graphs, candidates, completion=True)
    if prediction is None:
        return None
    loss = F.cross_entropy(prediction.float(), target)
    correct = (prediction.argmax(-1) == target).sum().detach()
    return loss, correct, target.numel()


def measure(model, args, seed, depth, arity):
    model.eval()
    state = random.getstate()
    random.seed(seed)
    loss, correct, total = 0., 0, 0
    try:
        with torch.inference_mode():
            for start in range(0, args.validation_count, args.train_batch):
                graphs = [generate_structure(seed+i, depth, arity)
                          for i in range(start, min(start+args.train_batch, args.validation_count))]
                result = structure_batch(model, graphs)
                if result is None:
                    continue
                value, matches, count = result
                loss += value.item()*count
                correct += matches.item()
                total += count
    finally:
        random.setstate(state)
    return dict(count=total, loss=loss/total, accuracy=correct/total)


def pretrain(model, opt, args, arch, checkpoint):
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = args.output/"metrics.jsonl"
    if metrics.exists():
        raise ValueError("choose a fresh run directory")
    (args.output/"config.json").write_text(json.dumps({
        **vars(args), "arch": arch, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
        "training_stage": "synthetic_structure"
    }, default=str, indent=2), encoding="utf8")
    previous = checkpoint.get("training", {}) if checkpoint else {}
    updates = previous.get("structure_updates", 0)
    examples = previous.get("synthetic_examples", 0)
    construction_examples = previous.get("construction_examples", 0)
    masked_edges = previous.get("masked_edges", 0)
    offset = previous.get("synthetic_cursor", 0)
    # Held-out streams remain disjoint from nonnegative training sample IDs.
    def report(epoch, elapsed, train_loss=None, train_accuracy=None, construction_accuracy=None):
        row = dict(epoch=epoch, phase="synthetic_structure", seconds=elapsed,
                   train_loss=train_loss, train_accuracy=train_accuracy,
                   structure_updates=updates, synthetic_examples=examples,
                   construction_examples=construction_examples, masked_edges=masked_edges,
                   train_construction_accuracy=construction_accuracy,
                   choice_heldout=measure_choices(model, args, -(1 << 58), args.depth, args.max_arity),
                   choice_deeper=measure_choices(model, args, -(1 << 59), args.depth*2, args.max_arity+1),
                   heldout=measure(model, args, -(1 << 60), args.depth, args.max_arity),
                   deeper=measure(model, args, -(1 << 61), args.depth*2, args.max_arity+1),
                   peak_cuda_bytes=torch.cuda.max_memory_allocated(args.device)
                   if args.device.startswith("cuda") else None)
        with metrics.open("a", encoding="utf8") as f:
            f.write(json.dumps(row)+"\n")
        print(json.dumps(row), flush=True)
        return row

    report(-1, 0.)
    for epoch in range(args.epochs):
        start = time.perf_counter()
        model.train()
        loss_sum, correct, total, construction_correct = 0., 0, 0, 0
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(args.device)
        for i in range(0, args.count, args.train_batch):
            n = min(args.train_batch, args.count-i)
            seeds = [(args.seed << 32)+offset+epoch*args.count+i+j for j in range(n)]
            graphs = [generate_structure(seed, args.depth, args.max_arity) for seed in seeds]
            tasks = [generate_construction(seed, args.depth, args.max_arity) for seed in seeds]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=args.device.startswith("cuda") and torch.cuda.is_bf16_supported()):
                result = structure_batch(model, graphs)
                decision_loss, decision_correct, decision_count, _ = choice_batch(model, tasks)
            if result is None:
                continue
            loss, matches, count = result
            opt.zero_grad(set_to_none=True)
            (loss + decision_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            updates += 1
            examples += n
            masked_edges += count
            construction_examples += decision_count
            construction_correct += decision_correct.item()
            loss_sum += loss.item()*count
            correct += matches.item()
            total += count
        evidence = report(epoch, time.perf_counter()-start, loss_sum/total, correct/total,
                          construction_correct/(args.count))
        training = {**previous, "stage": "synthetic_structure",
                    "structure_updates": updates, "synthetic_examples": examples,
                    "construction_examples": construction_examples, "masked_edges": masked_edges,
                    "synthetic_cursor": offset+(epoch+1)*args.count,
                    "evidence": evidence}
        torch.save(dict(arch=arch, model=model.state_dict(), optimizer=opt.state_dict(),
                        seen=checkpoint["seen"] if checkpoint else [], training=training),
                   args.output/"model.pt")


def generate_construction(seed, compositions, max_arity):
    return generate_problem(seed, compositions, max_arity).task()


def choice_batch(model, tasks):
    from torch.nn.utils.rnn import pad_sequence

    logits, _ = model([task[0] for task in tasks], [task[1] for task in tasks])
    scores = pad_sequence([x.float() for x in logits], batch_first=True,
                          padding_value=-torch.inf)
    row = torch.tensor([i for i, task in enumerate(tasks) for _ in task[2]],
                       device=scores.device)
    col = torch.tensor([j for task in tasks for j in task[2]], device=scores.device)
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[row, col] = True
    # Multiple equally good constructions are accepted; no arbitrary unique
    # human proof trace is imposed as the target.
    loss = (scores.logsumexp(-1) -
            scores.masked_fill(~mask, -torch.inf).logsumexp(-1)).mean()
    correct = mask.gather(1, scores.argmax(-1, keepdim=True)).sum().detach()
    chance = (mask.sum(-1)/scores.isfinite().sum(-1)).mean().detach()
    return loss, correct, len(tasks), chance


def measure_choices(model, args, seed, depth, arity):
    model.eval()
    loss, correct, total, chance = 0., 0, 0, 0.
    with torch.inference_mode():
        for start in range(0, args.validation_count, args.train_batch):
            tasks = [generate_construction(seed+i, depth, arity)
                     for i in range(start, min(start+args.train_batch, args.validation_count))]
            value, matches, count, baseline = choice_batch(model, tasks)
            loss += value.item()*count
            correct += matches.item()
            chance += baseline.item()*count
            total += count
    return dict(count=total, loss=loss/total, accuracy=correct/total,
                uniform_accuracy=chance/total)

def measure_derivations(model, args, seed, depth, arity):
    """Evaluate complete selected-rule DAGs, not isolated teacher action labels."""
    rng = random.Random(seed)
    results = []
    if model is not None:
        model.eval()
    start = time.perf_counter()
    with torch.inference_mode():
        for first in range(0,args.validation_count,args.train_batch):
            states = [Derivation(generate_problem(seed+i,depth,arity))
                      for i in range(first,min(first+args.train_batch,args.validation_count))]
            active = list(states)
            while active:
                choices = [(s,s.next()) for s in active]
                active = [s for s,choice in choices if choice is not None]
                ready = [choice for _,choice in choices if choice is not None]
                if not ready:
                    break
                if model is None:
                    indices = [rng.randrange(len(ids)) for _,_,_,ids in ready]
                else:
                    logits,_ = model([g for _,g,_,_ in ready],
                                     [a for _,_,a,_ in ready])
                    indices = torch.stack([x.argmax() for x in logits]).cpu().tolist()
                for s,(goal,_,_,ids),index in zip(active,ready,indices):
                    s.choose(goal,ids[index])
            results.extend(s.result() for s in states)
    def aggregate(rows):
        count = len(rows)
        solved = sum(r["solved"] for r in rows)
        return dict(count=count,solved=solved,success_rate=solved/count if count else None,
                    optimal_rate=sum(r["optimal"] for r in rows)/count if count else None,
                    mean_rules=sum(r["selected"] for r in rows)/count if count else None,
                    mean_proof_height=sum(r["height"] or 0 for r in rows)/solved if solved else None)
    return dict(**aggregate(results),
                nontrivial=aggregate([r for r in results if r["reference_height"]>1]),
                seconds=time.perf_counter()-start)
