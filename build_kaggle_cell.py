"""Builds rashomon_circuits/kaggle_cell.py: one self-contained notebook cell that embeds every source file verbatim.

    python build_kaggle_cell.py
"""
import ast
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCES = sorted(
    [os.path.join("rashomon_circuits", f) for f in os.listdir(os.path.join(ROOT, "rashomon_circuits")) if f.endswith((".py", ".json")) and f != "kaggle_cell.py"]
) + [os.path.join("tests", "test_units.py")]


def literal(text: str) -> str:
    # readable raw triple-quoted literal when it round-trips exactly; repr() otherwise
    if "'''" not in text and not text.endswith("\\"):
        lit = "r'''" + text + "'''"
        try:
            if ast.literal_eval(lit) == text:
                return lit
        except Exception:
            pass
    return repr(text)


def main():
    parts = ["{"]
    for rel in SOURCES:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            text = f.read()
        parts.append(f"\n# {'=' * 30} {rel.replace(os.sep, '/')} {'=' * 30}\n{rel.replace(os.sep, '/')!r}: {literal(text)},")
    parts.append("\n}")
    with open(os.path.join(ROOT, "kaggle", "cell_template.py"), encoding="utf-8") as f:
        tpl = f.read()
    cell = tpl.replace("FILES = __FILES__", "FILES = " + "".join(parts))
    compile(cell, "kaggle_cell.py", "exec")   # syntax check
    out = os.path.join(ROOT, "rashomon_circuits", "kaggle_cell.py")
    with open(out, "w", encoding="utf-8") as f:
        f.write(cell)
    print(f"wrote {out}: {len(cell.splitlines())} lines, {len(SOURCES)} embedded files")
    # ready-to-paste cells for the faithfulness test, one per Kaggle session (two T4 lanes each)
    for i, vs in enumerate((["base", "int4_rtn"], ["nf4", "gptq4"]), 1):
        c = cell
        for old, new in (('RESUME_FROM     = ""', 'RESUME_FROM     = "/kaggle/input/YOUR-RC-OUT-DATASET/rc_out"'),
                         ('RUN_SMOKE_FIRST = True', 'RUN_SMOKE_FIRST = False'),
                         ('FAITH_VARIANTS  = []', f'FAITH_VARIANTS  = {vs!r}')):
            assert old in c, old
            c = c.replace(old, new, 1)
        compile(c, f"faith_session{i}.py", "exec")
        fp = os.path.join(ROOT, "kaggle", f"faith_session{i}.py")
        with open(fp, "w", encoding="utf-8") as f:
            f.write(c)
        print(f"wrote {fp}: FAITH_VARIANTS={vs}")
    # FP32 faithfulness cell (one session, T4 x2)
    c = cell
    for old, new in (('RESUME_FROM     = ""', 'RESUME_FROM     = "/kaggle/input/YOUR-RC-OUT-DATASET/rc_out"'),
                     ('RUN_SMOKE_FIRST = True', 'RUN_SMOKE_FIRST = False'),
                     ('FAITH32         = False', 'FAITH32         = True ')):
        assert old in c, old
        c = c.replace(old, new, 1)
    compile(c, "faith_fp32.py", "exec")
    fp = os.path.join(ROOT, "kaggle", "faith_fp32.py")
    with open(fp, "w", encoding="utf-8") as f:
        f.write(c)
    print(f"wrote {fp}: FAITH32=True")
    # same cell compressed (<1 MB), so the notebook can run unattended with "Save Version" -> "Save & Run All"
    import base64
    import zlib
    blob = base64.b64encode(zlib.compress(c.encode("utf-8"), 9)).decode()
    small = ("# Rashomon Circuits: FP32 faithfulness ablations (F-A). The full cell kaggle/faith_fp32.py, compressed so the\n"
             "# notebook stays under Kaggle's 1 MB limit for 'Save Version' -> 'Save & Run All (Commit)'.\n"
             "# Needs: GPU T4 x2, Internet on, HF_TOKEN secret, rc-out dataset attached. Output: rashomon_faith_fp32.zip\n"
             "import base64, zlib\n"
             f"_SRC = '{blob}'\n"
             "try:\n"
             "    exec(compile(zlib.decompress(base64.b64decode(_SRC)).decode('utf-8'), 'faith_fp32.py', 'exec'))\n"
             "except SystemExit:\n"
             "    pass\n")
    compile(small, "faith_fp32_small.py", "exec")
    fp = os.path.join(ROOT, "kaggle", "faith_fp32_small.py")
    with open(fp, "w", encoding="utf-8") as f:
        f.write(small)
    print(f"wrote {fp}: {len(small) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
