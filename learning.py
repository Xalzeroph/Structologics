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
from construction import Derivation, induction_group, generate as generate_problem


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


def synthetic_update(model, opt, args, specifications):
    """One shared synthetic learning operation for fixed and adaptive courses."""
    graphs, problems, groups = [], [], []
    for seed, depth, arity in specifications:
        graphs.append(generate_structure(seed,depth,arity))
        problem=generate_problem(seed,depth,arity)
        problems.append(problem)
        groups.append(induction_group(problem,seed,args.support_count,args.query_count))
    tasks=[problem.task() for problem in problems]
    model.train()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                        enabled=args.device.startswith("cuda") and torch.cuda.is_bf16_supported()):
        result=structure_batch(model,graphs)
        decision_loss, decision_correct, decision_count, _=choice_batch(model,tasks)
        group_loss, group_correct, group_count=group_batch(model,groups)
        terms=[decision_loss*decision_count,group_loss*group_count]
        count=0
        if result is not None:
            loss,matches,count=result
            terms.append(loss*count)
        else:
            loss=decision_loss.new_zeros(())
            matches=decision_correct.new_zeros(())
        objective=torch.stack(terms).sum()/(count+decision_count+group_count)
    opt.zero_grad(set_to_none=True)
    objective.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.step()
    return dict(masked=count, structure_loss=loss.detach().item(), structure_correct=matches.item(),
                construction_count=decision_count,construction_correct=decision_correct.item(),
                groups=group_count,group_loss=group_loss.detach().item(),group_correct=group_correct.item())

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
    induction_groups = previous.get("induction_groups", 0)
    masked_edges = previous.get("masked_edges", 0)
    offset = previous.get("synthetic_cursor", 0)
    # Held-out streams remain disjoint from nonnegative training sample IDs.
    def report(epoch, elapsed, train_loss=None, train_accuracy=None, construction_accuracy=None):
        row = dict(epoch=epoch, phase="synthetic_structure", seconds=elapsed,
                   train_loss=train_loss, train_accuracy=train_accuracy,
                   structure_updates=updates, synthetic_examples=examples,
                   construction_examples=construction_examples, masked_edges=masked_edges,
                   induction_groups=induction_groups, group_heldout=measure_groups(model,args,-(1<<57),args.depth,args.max_arity),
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
            result=synthetic_update(model,opt,args,[(seed,args.depth,args.max_arity) for seed in seeds])
            updates += 1
            examples += n
            masked_edges += result["masked"]
            construction_examples += result["construction_count"]
            induction_groups += result["groups"]
            construction_correct += result["construction_correct"]
            loss_sum += result["structure_loss"]*result["masked"]
            correct += result["structure_correct"]
            total += result["masked"]
        evidence = report(epoch, time.perf_counter()-start, loss_sum/total, correct/total,
                          construction_correct/(args.count))
        training = {**previous, "stage": "synthetic_structure",
                    "structure_updates": updates, "synthetic_examples": examples,
                    "construction_examples": construction_examples, "masked_edges": masked_edges,
                    "induction_groups": induction_groups,
                    "synthetic_cursor": offset+(epoch+1)*args.count,
                    "evidence": evidence}
        torch.save(dict(arch=arch, model=model.state_dict(), optimizer=opt.state_dict(),
                        seen=checkpoint["seen"] if checkpoint else [], training=training),
                   args.output/"model.pt")


def generate_construction(seed, compositions, max_arity):
    return generate_problem(seed, compositions, max_arity).task()


def choice_mass(model, tasks):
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
    log_mass = scores.masked_fill(~mask, -torch.inf).logsumexp(-1) - scores.logsumexp(-1)
    correct = mask.gather(1, scores.argmax(-1, keepdim=True)).squeeze(1).detach()
    chance = (mask.sum(-1)/scores.isfinite().sum(-1)).detach()
    return log_mass, correct, chance


def choice_batch(model, tasks):
    mass, correct, chance = choice_mass(model, tasks)
    return -mass.mean(), correct.sum(), len(tasks), chance.mean()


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


def replay_decisions(model, decisions):
    """Reconstruct each observed prefix once under the *current* weights."""
    from collections import defaultdict

    levels, depth = defaultdict(list), {}
    for decision in decisions:
        pending, current = [], decision
        while current is not None and current not in depth:
            pending.append(current)
            current = current.prefix.decision if current.prefix else None
        level = depth[current] if current is not None else -1
        for current in reversed(pending):
            level += 1
            depth[current] = level
            levels[level].append(current)
    outputs = {}
    for level in sorted(levels):
        batch = levels[level]
        prior = [outputs[d.prefix.decision][2] if d.prefix else None for d in batch]
        logits, values, frames = model(
            [d.observation for d in batch], [d.candidates for d in batch],
            recurrence=1, frames=prior, return_frames=True)
        outputs.update((d, (l, v, f)) for d, l, v, f in zip(batch, logits, values, frames))
    return outputs


def on_policy_update(model, opt, searches, args):
    """One genuine actor-version update, before any supervised optimizer step."""
    from search import mixed_log_probs

    episodes = [s for s in searches if s.sampled and not s.error]
    if not episodes:
        return 0
    decisions = [t.decision for s in episodes for t in s.sampled]
    out = replay_decisions(model, decisions)
    probs = dict(zip(decisions, mixed_log_probs([out[d][0] for d in decisions], args.exploration)))
    losses = []
    for s in episodes:
        outcome = float(s.proof is not None)
        score, values = [], []
        for t in s.sampled:
            d = t.decision
            value = out[d][1].float()
            baseline = value.sigmoid().detach()
            score.append(-(outcome-baseline)*probs[d][t.index])
            values.append(F.binary_cross_entropy_with_logits(value, value.new_tensor(outcome)))
        # Complete sampled trajectory score; value target is per observed decision.
        losses.append(torch.stack(score).sum() + torch.stack(values).mean())
    opt.zero_grad(set_to_none=True)
    torch.stack(losses).mean().backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    opt.step()
    return 1


def train_witnesses(model, opt, searches, args, historical=()):
    """One explicit record mixture, with whole certified traces as units.

    Deterministic frontier discoveries are supervised, never on-policy data.
    """
    records = list(historical)
    for search in searches:
        if search.winner:
            records.append(("witness", search.winner.path(), None))
        for example in search.examples:
            if example.solved is not None:
                records.append(("value", example.decision, example.solved))
            if example.rejected:
                records.append(("reject", example.decision, example.rejected))
    random.shuffle(records)
    updates = 0
    for start in range(0, len(records), args.train_batch):
        batch = records[start:start+args.train_batch]
        decisions = [d for kind, obj, _ in batch
                     for d in ([t.decision for t in obj] if kind == "witness" else [obj])]
        out = replay_decisions(model, decisions)
        losses = []
        for kind, obj, target in batch:
            if kind == "witness":
                trace_mass=-torch.stack([
                    out[t.decision][0].float().log_softmax(0)[t.index] for t in obj]).sum()
                values=torch.stack([out[t.decision][1].float() for t in obj])
                losses.append(trace_mass+F.softplus(-values).mean())
            elif kind == "value":
                value = out[obj][1].float()
                losses.append(F.binary_cross_entropy_with_logits(value, value.new_tensor(target)))
            else:
                logits = out[obj][0].float()
                mask = torch.ones_like(logits, dtype=torch.bool)
                mask[list(target)] = False
                losses.append(logits.logsumexp(0)-logits[mask].logsumexp(0))
        opt.zero_grad(set_to_none=True)
        torch.stack(losses).mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        updates += 1
    return updates


def group_batch(model, groups):
    """Known joint mass: one law is shared by every held-out application.

    Validity comes from the finite construction algebra, not a learned score.
    The conditional application sees the instantiated method, not its support.
    """
    logits, _ = model([g.observation for g in groups], [g.candidates for g in groups])
    applications = [task for g in groups for law in g.applications for task in law]
    masses, _, _ = choice_mass(model, applications)
    offset, losses, matches = 0, [], []
    for group, scores in zip(groups, logits):
        logq = scores.float().log_softmax(0)
        joint = []
        for index, law in zip(group.valid, group.applications):
            joint.append(logq[index] + masses[offset:offset+len(law)].sum())
            offset += len(law)
        losses.append(-torch.stack(joint).logsumexp(0))
        valid = scores.new_tensor(group.valid, dtype=torch.long)
        matches.append((valid == scores.argmax()).any().detach())
    return torch.stack(losses).mean(), torch.stack(matches).sum(), len(groups)


def make_group(seed, depth, arity, args):
    return induction_group(generate_problem(seed, depth, arity), seed,
                           args.support_count, args.query_count)


def measure_groups(model, args, seed, depth, arity):
    model.eval()
    loss, correct, total = 0., 0, 0
    with torch.inference_mode():
        for start in range(0, args.validation_count, args.train_batch):
            groups = [make_group(seed+i, depth, arity, args)
                      for i in range(start, min(start+args.train_batch,args.validation_count))]
            value, matches, count = group_batch(model, groups)
            loss += value.item()*count
            correct += matches.item()
            total += count
    return dict(count=total, joint_loss=loss/total, law_accuracy=correct/total)


class EventHistory:
    """A derived byte-offset index into the single durable search event log.

    Only selected historical episodes are materialized; stale trajectories
    provide witnessed supervision, never current-policy score gradients.
    """
    def __init__(self, paths):
        from pathlib import Path
        self.paths = tuple(dict.fromkeys(Path(p).resolve() for p in paths))
        self.offsets = {p: 0 for p in self.paths}
        self.episodes = []
        for path in self.paths:
            self.refresh(path)

    def refresh(self, path):
        from pathlib import Path
        path = Path(path).resolve()
        if not path.exists():
            return
        with path.open("rb") as f:
            start = self.offsets[path]
            f.seek(start)
            for line in iter(f.readline, b""):
                if json.loads(line)["type"] == "terminal":
                    end = f.tell()
                    self.episodes.append((path, start, end))
                    self.offsets[path] = start = end

    def sample(self, count):
        records = []
        for path, start, end in random.sample(self.episodes, min(count, len(self.episodes))):
            with path.open("rb") as f:
                f.seek(start)
                rows = [json.loads(line) for line in f.read(end-start).splitlines()]
            records.extend(self.records(rows))
        return records

    @staticmethod
    def records(rows):
        from structural_core import Graph
        from search import Decision, Trace

        graphs, decisions, traces, bad = {}, {}, {}, {}
        from collections import defaultdict
        outcomes = defaultdict(list)
        for r in rows:
            if r["type"]=="outcome":outcomes[r["decision"]].append(r)
        for row in rows:
            kind = row["type"]
            if kind == "observation":
                graphs[row["id"]] = Graph.from_wire(row["graph"])
            elif kind == "decision":
                prefix = traces[tuple(row["parent"])] if row["parent"] is not None else None
                d = Decision(row["id"], graphs[row["observation"]], tuple(row["candidates"]),
                             prefix, None, tuple(row["proposal_logp"]),
                             row["value"], row["score_seconds"])
                decisions[d.id] = d
                for outcome in outcomes[d.id]:
                    index=outcome["index"]
                    if outcome is not None:
                        traces[d.id, index] = Trace(
                            d, index, (prefix.log_probability if prefix else 0.)+d.logp[index],
                            (prefix.work if prefix else 0.)+d.cost+outcome["seconds"])
                        if outcome["outcome"] == "rejected":
                            bad.setdefault(d.id, []).append(index)
        terminal = rows[-1]
        result = []
        if terminal["winner"] is not None:
            result.append(("witness", traces[tuple(terminal["winner"])].path(), None))
        if decisions and not terminal["error"]:
            result.append(("value", decisions[0], float(terminal["solved"])))
        for i, rejected in bad.items():
            if len(rejected) < len(decisions[i].candidates):
                result.append(("reject", decisions[i], tuple(rejected)))
        return result
