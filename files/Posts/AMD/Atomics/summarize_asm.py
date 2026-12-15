#!/usr/bin/env python3
"""Group device-kernel bodies in a .s file by identical generated code.

Usage: summarize_asm.py <file.s> [<file2.s> ...]
Prints, per file, one block per distinct instruction sequence and the list
of (demangled) kernel names that produced it.
"""
import re
import subprocess
import sys
from collections import OrderedDict

LABEL_RE = re.compile(r"^_Z[A-Za-z0-9_]+:")


def demangle(names):
    if not names:
        return []
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True)
    return out.stdout.splitlines()


def extract(path):
    kernels = OrderedDict()  # name -> body (first occurrence only)
    seen = set()
    active = None
    body_lines = []
    in_amdgcn = False
    with open(path) as f:
        for line in f:
            if "__CLANG_OFFLOAD_BUNDLE____START__ hip-amdgcn" in line:
                in_amdgcn = True
                continue
            if "__CLANG_OFFLOAD_BUNDLE____END__ hip-amdgcn" in line:
                in_amdgcn = False
                continue
            if not in_amdgcn:
                continue
            m = LABEL_RE.match(line)
            if m:
                name = line.split(":", 1)[0]
                if name in seen:
                    active = None
                    continue
                seen.add(name)
                active = name
                body_lines = []
                continue
            if line.startswith(".Lfunc_end"):
                if active:
                    kernels[active] = "\n".join(body_lines)
                active = None
                continue
            if active and line.startswith("\t") and line.strip() and not line.startswith("\t;"):
                body_lines.append(line.rstrip())
    return kernels


LBB_RE = re.compile(r"\.LBB\d+_(\d+)")


def normalize(body):
    return LBB_RE.sub(r".LBB_\1", body)


def group(kernels):
    groups = OrderedDict()  # normalized-body -> {"names": [...], "body": raw}
    for name, body in kernels.items():
        key = normalize(body)
        if key not in groups:
            groups[key] = {"names": [], "body": body}
        groups[key]["names"].append(name)
    return groups


def main():
    for path in sys.argv[1:]:
        print(f"##### {path}")
        kernels = extract(path)
        groups = group(kernels)
        for g in groups.values():
            pretty_names = demangle(g["names"])
            print("--- group: " + ", ".join(pretty_names))
            print(g["body"])
            print()


if __name__ == "__main__":
    main()
