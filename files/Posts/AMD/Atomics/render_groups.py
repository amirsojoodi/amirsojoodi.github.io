#!/usr/bin/env python3
"""Render, for one .s file, every group (as summarize_asm.py defines them)
together with the exact C++ source for every kernel in that group.

Usage: render_groups.py <file.cpp> <file.s>
Prints markdown-ready blocks: source for each kernel in the group, then the
one shared assembly body, labeled A, B, C, ...
"""
import os
import re
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_asm import extract, group, demangle  # noqa: E402


def extract_source(cpp_path):
    src = {}
    with open(cpp_path) as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        m = re.match(r"__global__ void (\w+)\(", lines[i])
        if m:
            name = m.group(1)
            start = i
            while not lines[i].rstrip() == "}":
                i += 1
            src[name] = "".join(lines[start:i + 1]).rstrip("\n")
        i += 1
    return src


def demangled_to_plain(name):
    # "hip_load_wg_relaxed(int*, int*)" -> "hip_load_wg_relaxed"
    return name.split("(")[0]


RELEVANT_RE = re.compile(
    r"global_atomic|global_load|global_store|global_inv|global_wb|"
    r"flat_atomic|buffer_inv|buffer_wbl2|scope:|th:TH_ATOMIC|s_wait"
)


def relevant_lines(body):
    return "\n".join(l for l in body.splitlines() if RELEVANT_RE.search(l))


def main():
    cpp_path, s_path = sys.argv[1], sys.argv[2]
    src = extract_source(cpp_path)
    kernels = extract(s_path)
    groups = group(kernels)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for idx, g in enumerate(groups.values()):
        letter = letters[idx]
        pretty_names = [demangled_to_plain(n) for n in demangle(g["names"])]
        hip_names = [n for n in pretty_names if n.startswith("hip_")]
        scoped_names = [n for n in pretty_names if n.startswith("scoped_")]
        rep = []
        if hip_names:
            rep.append(hip_names[0])
        if scoped_names:
            rep.append(scoped_names[0])
        others = [n for n in pretty_names if n not in rep]
        print(f"@@@GROUP {letter}@@@")
        print("@@@NAMES@@@ " + ", ".join(pretty_names))
        for n in rep:
            print("@@@SRC@@@")
            print(src.get(n, f"// source not found for {n}"))
        if others:
            print("@@@ALSO@@@ " + ", ".join(others))
        print("@@@ASM@@@")
        print(relevant_lines(g["body"]))
        print("@@@END@@@")


if __name__ == "__main__":
    main()
