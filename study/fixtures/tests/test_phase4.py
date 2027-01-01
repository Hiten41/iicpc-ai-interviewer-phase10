import json

from pathlib import Path

from unittest.mock import patch

import pytest

from engine.assessment import bounded_atoms, judge_claim, summarize

from engine.bundle import build

from engine.evidence import chunks_for

from engine.provenance import Ledger

from engine.semantics import compatible_claim, facts

from engine import claim_model

from types import SimpleNamespace

def label(q, answer, c):
    return summarize([judge_claim(q, a, [c], None, c) for a in bounded_atoms(answer)])

def function(src, path):
    return next(c for c in chunks_for("fixture", path, src) if c.function)

@pytest.mark.parametrize(
    "path,src,op",
    [
        ("calc.py", "def result(xs):\n    return min(xs)", "minimum"),
        (
            "calc.cpp",
            "#include <algorithm>\nint result(int x,int y){ return std::max(x,y); }",
            "maximum",
        ),
        ("calc.js", "function result(x,y){ return Math.min(x,y); }", "minimum"),
        ("calc.ts", "function result(x:number,y:number){ return Math.max(x,y); }", "maximum"),
        ("A.java", "class A { int result(int x,int y){ return Math.min(x,y); } }", "minimum"),
        ("calc.py", "def result(xs):\n    return sum(xs) / len(xs)", "average"),
        (
            "calc.py",
            "def result(xs):\n    value=1\n    for x in xs:\n        value *= x\n    return value",
            "product",
        ),
        ("calc.py", "def result(xs):\n    return sorted(xs)", "sort"),
        ("calc.py", "def result(xs):\n    return [x for x in xs if x > 0]", "filter"),
    ],
)
def test_return_value(path, src, op):
    c = function(src, path)
    assert any(f.returned and f.operation == op for f in facts(build(c)))

@pytest.mark.parametrize(
    "init,update,ret,expected",
    [
        ("Integer.MAX_VALUE", "value = Math.min(value,x);", "value", "minimum"),
        ("Integer.MIN_VALUE", "value = Math.max(value,x);", "value", "maximum"),
        ("0", "value += x;", "value", "sum"),
        ("Integer.MAX_VALUE", "if (x < value) value = x;", "value", "minimum"),
    ],
)
def test_counterfactual(init, update, ret, expected):
    src = (
        "class A {\n int sum(int[] xs){\n // Sum all values\n int value = "
        + init
        + ";\n for(int x : xs){\n "
        + update
        + "\n }\n return "
        + ret
        + ";\n }\n}"
    )
    c = function(src, "A.java")
    assert compatible_claim("What does sum return?", "It returns the minimum.", [c]).label == (
        "supported" if expected == "minimum" else "contradicted"
    )
    assert (
        compatible_claim("What does sum return?", f"It returns the {expected}.", [c]).label
        == "supported"
    )

def test_average_mutation():
    c = function("def result(xs):\n    return sum(xs) / len(xs)", "calc.py")
    assert label("What does result return?", "It takes the minimum.", c) == "contradicted"

@pytest.mark.parametrize(
    "path,src",
    [
        ("A.java", "class A { int min(int a,int b){return a+b;} }"),
        ("calc.py", "def result(min,xs):\n    return min(xs)"),
        ("calc.js", "function result(Math,x,y){return Math.min(x,y);}"),
        ("calc.py", "def result(xs,ys):\n    return sum(xs)/len(ys)"),
        ("calc.py", "def result(xs):\n    x=min(xs)\n    return xs"),
    ],
)
def test_unknown_return(path, src):
    assert (
        compatible_claim(
            "What does the result return?", "It returns the minimum.", [function(src, path)]
        ).label
        == "insufficient"
    )

def test_import_rebinding():
    from engine.bank import import_edges
    from engine.bindings import callees

    def run(prefix):
        chunks = chunks_for("r", "a.py", "def score(xs):\n    return min(xs)") + chunks_for(
            "r", "b.py", "from a import score\n" + prefix + "def wrapper(xs):\n    return score(xs)"
        )
        callees(chunks, import_edges(chunks))
        c = next(c for c in chunks if c.symbol == "wrapper")
        return compatible_claim("What does wrapper return?", "It returns the minimum.", [c])

    proven = run("")
    assert proven.label == "supported"
    assert {c.path for c in proven.inspected} == {"a.py", "b.py"}
    assert run("score = custom\n").label == "insufficient"

def test_control_and_container_observations():
    src = "def take(q, value):\n    if value is None:\n        return 0\n    q.append(value)\n    for x in q:\n        if x == value:\n            break\n    q.popleft()\n    return value"
    observations = facts(build(function(src, "queue.py")))
    assert any(f.operation == "branch" and f.start == 3 for f in observations)
    assert any(f.operation == "break_statement" and f.start == 7 for f in observations)
    assert {f.expression for f in observations if f.operation == "call"} == {
        "q.append(value)",
        "q.popleft()",
    }
    assert {
        f.operation
        for f in facts(
            build(function("def unpack(value):\n    return (value >> 2) & 15", "bits.py"))
        )
    } >= {"shift", "mask"}

@pytest.mark.parametrize(
    "src",
    [
        "def result(xs):\n    return sorted(xs, reverse=True)",
        "def result(xs,sorted):\n    return sorted(xs)",
    ],
)
def test_sort_direction_and_rebinding(src):
    c = function(src, "sort.py")
    assert (
        label("What does result return?", "It returns the values in ascending order.", c)
        == "insufficient"
    )

def test_increment_and_decrement():
    for sign, kind in [("+", "increment"), ("-", "decrement")]:
        c = function("def change(n):\n    n " + sign + "= 1\n    return n", "counter.py")
        assert any(f.operation == kind and f.target == "n" for f in facts(build(c)))
