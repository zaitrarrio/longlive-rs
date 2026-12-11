#!/usr/bin/env python3
"""Presigned plan for `longlive weights fetch --plan` (h3-rs has the same script).

    plan.py TREE[@REV] ... > plan.json          # every key under weights/TREE/[REV/]
    plan.py -v longlive2 --tree longlive-rs-nvfp4 > plan.json
    plan.py --table OTHER.tsv -v SOME-VARIANT > plan.json
    plan.py --hours 12 longlive-rs wan22-ti2v-5b > plan.json

Writes a JSON object of fv-weights keys to presigned GET URLs. Run it where
the R2 credentials are (scripts/vast/r2.py's env); a box gets only the plan,
never a key. The URLs are credentials: keep the file out of logs and repos.

With `-v VARIANT` / `--tree TREE[:GLOB,…]` (the arguments of `longlive weights
fetch`, other flags ignored) the trees come from the engine's table
(`--table`, default crates/longlive-cli/src/weights.tsv) at its R2 revisions; a
tree with no R2 copy is left to the Hub (named on stderr). Without them each
TREE[@REV] is listed whole: every revision folder unless @REV, and the
engine's table picks its pinned one. The boot scripts call `plan_for`.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, "..", "..", "crates", "longlive-cli", "src", "weights.tsv")
R2_PY = os.path.join(HERE, "..", "vast", "r2.py")


def read_table(path):
    """-> ({tree: r2 revision or None}, {variant: [tree, …]})."""
    trees, variants = {}, {}
    for line in open(path):
        w = [] if line.lstrip().startswith("#") else line.split()
        if not w:
            continue
        if w[0] == "tree" and len(w) >= 5:
            trees[w[1]] = None if w[4] == "-" else w[4]
        elif w[0] == "variant" and len(w) >= 3:
            variants[w[1]] = [x.split(":")[0] for x in w[2:]]
    return trees, variants


def wanted(table, args):
    """The trees `weights fetch ARGS` names: -v / --variant and -t / --tree."""
    trees, variants = read_table(table)
    out, i = [], 0
    while i < len(args):
        a = args[i]
        flag, _, val = a.partition("=")
        if flag in ("-v", "--variant", "-t", "--tree"):
            if not val:
                i += 1
                val = args[i] if i < len(args) else sys.exit(f"{flag} needs a value")
            if flag in ("-v", "--variant"):
                if val not in variants:
                    sys.exit(f"{table}: no variant {val} (have {', '.join(sorted(variants))})")
                out += variants[val]
            else:
                out.append(val.split(":")[0])
        i += 1
    for t in out:
        if t not in trees:
            sys.exit(f"{table}: no tree {t}")
    return [(t, trees[t]) for t in dict.fromkeys(out)]


def plan_for(s3, specs, hours=6, log=sys.stderr):
    """[(tree, rev or None)] -> {key: presigned GET URL}; rev None lists every revision."""
    plan = {}
    for tree, rev in specs:
        pre = f"weights/{tree}/" + (f"{rev}/" if rev else "")
        n = z = 0
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket="fv-weights", Prefix=pre):
            for o in page.get("Contents", []):
                plan[o["Key"]] = s3.generate_presigned_url(
                    "get_object", Params={"Bucket": "fv-weights", "Key": o["Key"]}, ExpiresIn=int(hours * 3600))
                n, z = n + 1, z + o["Size"]
        if not n:
            sys.exit(f"{tree}: nothing under {pre}")
        print(f"plan {tree}{'@' + rev if rev else ''}: {n} keys, {z / 1e9:.2f} GB", file=log)
    return plan


def table_plan(s3, table, args, hours=6, log=sys.stderr):
    """The plan for `weights fetch ARGS` against TABLE: its R2 trees at their revisions."""
    specs = wanted(table, args)
    for t, rev in specs:
        if rev is None:
            print(f"plan {t}: no R2 copy, fetched from the Hub on the box", file=log)
    return plan_for(s3, [(t, rev) for t, rev in specs if rev], hours, log)


if __name__ == "__main__":
    hours, table, args = 6, TABLE, sys.argv[1:]
    while args[:1] in (["--hours"], ["--table"]):
        if args[0] == "--hours":
            hours = float(args[1])
        else:
            table = args[1]
        args = args[2:]
    if not args:
        sys.exit(__doc__)
    exec(open(R2_PY).read())
    if any(a.split("=")[0] in ("-v", "--variant", "-t", "--tree") for a in args):
        plan = table_plan(s3, table, args, hours)  # noqa: F821 (r2.py defines s3)
    else:
        plan = plan_for(s3, [(t, r or None) for t, _, r in (a.partition("@") for a in args)], hours)  # noqa: F821
    json.dump(plan, sys.stdout, indent=0)
