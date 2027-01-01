"""Runs parts of test_learned.py: run_learned.py 1,2 ENGINE MODEL WORK [OTHER]. Parts that need each other go together: 1,2  3,4  5,6,7,8  9,10,11,12."""
import pathlib, re, sys
wanted = sys.argv.pop(1).split(","); text = pathlib.Path(__file__).with_name("test_learned.py").read_text("utf-8")
pieces = re.split(r"(?m)^(?=# \d+\. )", text); last, end = pieces[-1].split('print(f"{pathlib', 1)
pieces[-1] = last; exec("".join([pieces[0]] + [p for p in pieces[1:] if re.match(r"# (\d+)", p)[1] in wanted]) + 'print(f"{pathlib' + end)
