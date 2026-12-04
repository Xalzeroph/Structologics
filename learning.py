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
    offset = previous.get("synthetic_cursor", 0)
    # Held-out streams remain disjoint from nonnegative training sample IDs.
    def report(epoch, elapsed, train_loss=None, train_accuracy=None, construction_accuracy=None):
        row = dict(epoch=epoch, phase="synthetic_structure", seconds=elapsed,
                   train_loss=train_loss, train_accuracy=train_accuracy,
                   structure_updates=updates, synthetic_examples=examples,
                   construction_examples=construction_examples,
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
            examples += count
            construction_examples += decision_count
            construction_correct += decision_correct.item()
            loss_sum += loss.item()*count
            correct += matches.item()
            total += count
        evidence = report(epoch, time.perf_counter()-start, loss_sum/total, correct/total,
                          construction_correct/total)
        training = {**previous, "stage": "synthetic_structure",
                    "structure_updates": updates, "synthetic_examples": examples,
                    "construction_examples": construction_examples,
                    "synthetic_cursor": offset+(epoch+1)*args.count,
                    "evidence": evidence}
        torch.save(dict(arch=arch, model=model.state_dict(), optimizer=opt.state_dict(),
                        seen=checkpoint["seen"] if checkpoint else [], training=training),
                   args.output/"model.pt")


def generate_construction(seed, compositions, max_arity):
    """A synthetic typed construction task with a minimal proof-height teacher.

    Function declarations are assumptions, not imported mathematical truths.
    The agenda computes type reachability in this finite generated fragment.
    It never substitutes for Lean verification of an external proposition.
    """
    from collections import deque

    rng = random.Random(seed)
    b = Builder()
    n = compositions + max_arity + 2
    types = [b.add("const", f"T{rng.getrandbits(96):024x}") for _ in range(n)]
    order = list(range(n))
    rng.shuffle(order)
    base_count = rng.randint(1, max_arity)
    reachable_count = rng.randint(base_count+1, n-1)
    initial = order[:base_count]
    goal = order[reachable_count-1]
    rules = []
    for i in range(base_count, reachable_count):
        domains = tuple(order[rng.randrange(i)] for _ in range(rng.randint(1, max_arity)))
        rules.append((domains, order[i]))
    # Arbitrary additional rules include cyclic, disconnected and alternative
    # paths; the correct target is not encoded in the order of declarations.
    for _ in range(compositions):
        domains = tuple(rng.randrange(n) for _ in range(rng.randint(1, max_arity)))
        rules.append((domains, rng.randrange(n)))
    for _ in range(max_arity):
        domains = tuple(rng.randrange(n) for _ in range(rng.randint(1, max_arity)))
        rules.append((domains, goal))
    rng.shuffle(rules)

    # Breadth-first hypergraph closure: each type and incidence is visited once.
    # Since each edge has unit height cost, the first discovery gives minimum
    # construction height (repeated premises may use the same available term).
    waiting = [[] for _ in types]
    remaining = []
    for i, (domains, _) in enumerate(rules):
        distinct = set(domains)
        remaining.append(len(distinct))
        for x in distinct:
            waiting[x].append(i)
    distance = {i: 0 for i in initial}
    queue = deque(initial)
    while queue:
        x = queue.popleft()
        for i in waiting[x]:
            remaining[i] -= 1
            if remaining[i] == 0:
                _, output = rules[i]
                if output not in distance:
                    distance[output] = distance[x]+1
                    queue.append(output)

    locals_, names, candidates, costs = [], [], [], []
    for i in initial:
        name = f"x{len(names)}"
        names.append(name)
        locals_.append(b.add("local", name+":"+name, (types[i],)))
    for domains, output in rules:
        name = f"f{len(names)}"
        names.append(name)
        typ = types[output]
        for index in reversed(domains):
            typ = b.add("forall", "anonymous:default", (types[index], typ))
        locals_.append(b.add("local", name+":"+name, (typ,)))
        if output == goal:
            candidates.append("apply "+name)
            costs.append(1+max(distance.get(x, float("inf")) for x in domains))
    rng.shuffle(locals_)
    root = b.add("goal", children=(types[goal], *locals_))
    best = min(costs)
    indices = tuple(i for i, cost in enumerate(costs) if cost == best)
    return b.graph((root,), names), tuple(candidates), indices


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
