"""Every text passed to tr() must be in engine/translations.json, in English and Portuguese, with the same {placeholders}.
Run by the build. Usage: python tests/check_translations.py [--list]"""
import ast, json, os, re, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); keys = {}
t = ast.parse(open(os.path.join(R, "app/ratposeid_gui.py"), encoding="utf-8").read())
for n in ast.walk(t):
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "tr" and n.args and isinstance(n.args[0], ast.Constant): keys.setdefault(n.args[0].value, 1)
    if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "opts":
        for e in n.value.elts: keys.setdefault(e.elts[0].value, 1)
    if isinstance(n, ast.For) and isinstance(n.iter, ast.Tuple) and isinstance(n.target, ast.Tuple) and [x.id for x in n.target.elts] == ["en", "es"]:
        for e in n.iter.elts: keys.setdefault(e.elts[1].value, 1)
if "--list" in sys.argv: print(json.dumps(list(keys), ensure_ascii=False, indent=0)); sys.exit()
T = json.load(open(os.path.join(R, "engine/translations.json"), encoding="utf-8")); ph = lambda s: sorted(re.findall(r"\{(\w+)", s)); bad = []
for k in keys:
    for l in ("en", "pt"):
        v = T.get(k, {}).get(l)
        if not v: bad.append(f"missing {l}: {k!r}")
        elif ph(v) != ph(k): bad.append(f"placeholders {l}: {k!r} -> {v!r}")
extra = [k for k in T if k not in keys]
if extra: print(f"{len(extra)} unused texts in translations.json:", *extra[:10], sep="\n  ")
if bad: print(*bad, sep="\n"); sys.exit(1)
print(f"translations ok: {len(keys)} texts")
