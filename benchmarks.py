"""Evaluation data ingestion, via the upstream Hugging Face datasets library."""
import argparse
import hashlib
import json
from pathlib import Path
from runtime_paths import configure_cache, default_cache
import re

def main():
    parser=argparse.ArgumentParser(prog="structologics-benchmark")
    parser.add_argument("--cache",type=Path,default=default_cache())
    parser.add_argument("--dataset",default="brando/minif2f-lean4")
    parser.add_argument("--revision",required=True,help="Immutable upstream commit for reproducibility")
    parser.add_argument("--split",required=True)
    parser.add_argument("--statement-field",default="formal_statement")
    parser.add_argument("--header-field",default="header")
    parser.add_argument("--id-field",default="id")
    parser.add_argument("--import-module",action="append",default=[],help="Explicitly replace upstream imports; preserve all other header commands and theorem binders")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    configure_cache(args.cache)
    from datasets import load_dataset
    data=load_dataset(args.dataset,revision=args.revision,split=args.split)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    rejected=[]
    headers={}
    count=0
    with args.output.open("w",encoding="utf8") as f:
        for row in data:
            name=str(row[args.id_field])
            text=row[args.statement_field].strip()
            # Preserve the complete binder telescope; only rename declaration and remove admission.
            m=re.fullmatch(r"theorem\s+[^\s(\[:]+\s*(.*?)\s*:=\s*(?:by\s+)?sorry\s*",text,re.S)
            if not m:
                rejected.append(name)
                continue
            original=row.get(args.header_field,"") or ""
            if original not in headers:
                header=original
                if args.import_module:
                    commands=[line for line in original.splitlines() if not re.match(r"^\s*import\s+",line)]
                    header="\n".join([*("import "+module for module in args.import_module),*commands])
                headers[original]=header
            row={"name":name,"statement":m.group(1),"imports":headers[original],"declaration":True}
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
            count+=1
    manifest={"dataset":args.dataset,"revision":args.revision,"split":args.split,"total":len(data),"exported":count,"unsupported":rejected,"header_adaptations":[{"original":a,"effective":b} for a,b in headers.items() if a!=b],"sha256":hashlib.sha256(args.output.read_bytes()).hexdigest()}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print(json.dumps(manifest))

if __name__=="__main__":
    main()
