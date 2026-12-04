"""Disk-backed index of native Lean declaration DAGs.

The catalog is a retrieval index, not a theorem checker or second environment.
Declaration names are routing keys; the neural model receives their structures.
"""
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
import json
from pathlib import Path
import sqlite3

from structural_core import Builder, Node, shape_digest, structural_label


@dataclass(frozen=True, slots=True)
class Premise:
    name: str
    graph: object


def create_catalog(native, database, header, toolchain):
    # Native export is append-only and children precede parents globally.
    # Construct the index in one pass, without copying all declaration graphs.
    heads, shapes, codomains = [], [], []
    count = 0
    with closing(sqlite3.connect(database)) as db, db:
        db.executescript("""
            CREATE TABLE nodes(id INTEGER PRIMARY KEY, kind TEXT, label TEXT, children TEXT);
            CREATE TABLE declarations(name TEXT PRIMARY KEY, type_id INTEGER,
                                      value_id INTEGER, head TEXT, shape BLOB);
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);
        """)
        with Path(native).open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                records = []
                for i, (kind, label, children) in enumerate(row["nodes"], row["start"]):
                    node = Node(kind,label,tuple(children))
                    shapes.append(shape_digest(node,shapes))
                    codomains.append(codomains[children[1]] if kind == "forall" else i)
                    if kind == "const":
                        head = structural_label(node)
                    elif kind == "app":
                        head = heads[children[0]]
                    elif kind == "forall":
                        head = heads[children[1]]
                    else:
                        head = kind
                    heads.append(head)
                    records.append((i, kind, label, json.dumps(children, separators=(",", ":"))))
                db.executemany("INSERT INTO nodes VALUES (?,?,?,?)", records)
                target=codomains[row["type"]]
                db.execute("INSERT INTO declarations VALUES (?,?,?,?,?)",
                           (row["name"], row["type"], row["value"], heads[target], shapes[target]))
                count += 1
        db.execute("CREATE INDEX declaration_shape ON declarations(head,shape,type_id)")
        db.execute("CREATE INDEX declaration_head ON declarations(head,type_id)")
        db.executemany("INSERT INTO metadata VALUES (?,?)",
                       (("header", header), ("toolchain", toolchain),
                        ("declarations", str(count)), ("nodes", str(len(heads)))))
    return {"declarations": count, "nodes": len(heads), "toolchain": toolchain}


class Catalog:
    def __init__(self, path):
        self.db = sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True)
        self.metadata = dict(self.db.execute("SELECT key,value FROM metadata"))
        self.active_graphs = {}

    def curriculum_names(self,seed,cursor,count):
        """Visit the existing native declaration index without a task corpus."""
        import math
        size=int(self.metadata["declarations"])
        if not size:
            return (),cursor
        stride=seed%size or 1
        while math.gcd(stride,size)!=1:
            stride+=1
        names=[]
        for index in range(cursor,min(cursor+count,size)):
            rowid=(seed+index*stride)%size+1
            row=self.db.execute("SELECT name FROM declarations WHERE rowid=? AND value_id IS NOT NULL",(rowid,)).fetchone()
            if row is not None:
                names.append(row[0])
        return tuple(names),min(cursor+count,size)
    def clear_active_graphs(self):
        self.active_graphs.clear()

    def close(self):
        self.clear_active_graphs()
        self.db.close()

    def graph(self, name, include_value=False):
        key=(name,include_value)
        if key in self.active_graphs:return self.active_graphs[key]
        row = self.db.execute("SELECT type_id,value_id FROM declarations WHERE name=?",
                              (name,)).fetchone()
        if row is None:
            raise KeyError(name)
        roots = [row[0]]
        if include_value and row[1] is not None:
            roots.append(row[1])
        # SQL performs DAG closure and deduplicates shared descendants.
        records = self.db.execute("""
            WITH RECURSIVE reach(id) AS (
                SELECT value FROM json_each(?)
                UNION
                SELECT edge.value FROM reach
                JOIN nodes ON nodes.id=reach.id, json_each(nodes.children) AS edge
            )
            SELECT nodes.id,kind,label,children FROM nodes JOIN reach ON nodes.id=reach.id
            ORDER BY nodes.id
        """, (json.dumps(roots),))
        b = Builder()
        mapping = {}
        for index, kind, label, children in records:
            mapping[index] = b.add(kind, label, tuple(mapping[c] for c in json.loads(children)))
        root = b.add("goal", children=tuple(mapping[i] for i in roots))
        graph=b.graph((root,))
        self.active_graphs[key]=graph
        return graph

    def iter_retrieve(self, graph, header):
        if header != self.metadata["header"] or not graph.roots:
            return
        target = graph.nodes[graph.roots[0]].children[0]
        _, target = graph.telescope(target)
        fingerprint=graph.shapes()[target]
        while graph.nodes[target].kind == "app":
            target = graph.nodes[target].children[0]
        node = graph.nodes[target]
        head = structural_label(node) if node.kind == "const" else node.kind
        for comparison in ("=", "!="):
            query=f"SELECT name FROM declarations WHERE head=? AND shape{comparison}? ORDER BY type_id"
            for name, in self.db.execute(query,(head,fingerprint)):
                yield Premise(name,self.graph(name))
    def retrieve(self,graph,header,limit):
        return tuple(islice(self.iter_retrieve(graph,header),limit))


def export_catalog(environment, header, toolchain, output):
    from lean_interact import Command
    from formal_core import LEAN_CORE, CATALOG_CORE
    from math_environment import errors

    output.mkdir(parents=True, exist_ok=True)
    native, database = output/"catalog.native.jsonl", output/"catalog.sqlite"
    if database.exists() or native.exists():
        raise ValueError("choose a fresh catalog output directory")
    base = environment.run(Command(cmd="import Lean\n"+header+"\n"+LEAN_CORE+"\n"+CATALOG_CORE))
    if errors(base):
        raise RuntimeError(str(base))
    cmd = "#sl_catalog "+json.dumps(native.resolve().as_posix(), ensure_ascii=False)
    response = environment.run(Command(cmd="set_option maxHeartbeats 0 in\n"+cmd,
                                       env=base.env))
    if errors(response):
        raise RuntimeError(str(response))
    if not any("SL_CATALOG_COMPLETE:" in m.data for m in response.messages):
        raise RuntimeError("native declaration export did not complete")
    result = create_catalog(native, database, header, toolchain)
    native.unlink()
    return {**result, "catalog": str(database)}
