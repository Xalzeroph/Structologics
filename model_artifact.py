"""Reproducible local weight export and explicit Hugging Face publication."""
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path


def export_checkpoint(checkpoint_path, output):
    import torch
    from safetensors.torch import save_file
    from research_model import Policy

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    arch = checkpoint["arch"]
    model = Policy(**arch)
    model.load_state_dict(checkpoint["model"])
    training = {key: value for key, value in checkpoint.get("training", {"stage": "unrecorded"}).items()
                if key != "event_sources"}
    output.mkdir(parents=True, exist_ok=True)
    weights = output/"model.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(weights), metadata={"format": "pt"})
    with weights.open("rb") as f:
        from hashlib import file_digest
        digest = file_digest(f, "sha256").hexdigest()
    config = {"architecture": "Structologics V19 contextual RSLN", "arch": arch,
              "package_version": version("structologics"),
              "parameters": sum(p.numel() for p in model.parameters()),
              "weight_sha256": digest, "training": training}
    (output/"config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    stage = training["stage"]
    card = f"""---
library_name: pytorch
tags:
- mathematical-reasoning
- graph-neural-network
- research
---

# Structologics RSLN

Structure-native mathematical research prototype.

- Training stage: **{stage}**
- Parameters: {config['parameters']:,}
- Source and architecture: https://github.com/Xalzeroph/Structologics
- Weight format: SafeTensors
- SHA-256: `{digest}`

The model is a recurrent contextual operator policy and structural completion model,
not a language model. It requires the matching Structologics implementation and
native mathematical graph input. A synthetic-structure checkpoint does not imply
Lean proof competence, autonomous mathematical discovery, or performance on
open mathematical problems. Formal correctness is the responsibility of the
Lean executor, never the neural score.

Training evidence is recorded in config.json. No benchmark performance is
claimed without actual formal evaluation.

## Load

Use the matching Structologics source version and the following Python interface.

```python
import json
from safetensors.torch import load_file
from research_model import Policy

with open("config.json", encoding="utf8") as f:
    model = Policy(**json.load(f)["arch"])
model.load_state_dict(load_file("model.safetensors"))
model.eval()
```
"""
    (output/"README.md").write_text(card, encoding="utf8")
    return config


def publish(output, repo, public=False):
    from huggingface_hub import HfApi, CommitOperationAdd

    api = HfApi()
    # Standard HF auth only; never read or print credential material.
    api.whoami()
    url = api.create_repo(repo_id=repo, repo_type="model", private=not public,
                          exist_ok=True)
    actual = api.model_info(repo)
    if not public and not actual.private:
        raise RuntimeError("existing repository is public; explicit --public required")
    files = ("model.safetensors", "config.json", "README.md")
    commit = api.create_commit(
        repo_id=repo, repo_type="model",
        operations=[CommitOperationAdd(path_in_repo=name,
                                       path_or_fileobj=str(output/name)) for name in files],
        commit_message="Publish Structologics research checkpoint")
    return {"repository": str(url), "commit": str(commit.oid),
            "private": actual.private}
