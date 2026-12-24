"""Inspect a method checkout without importing training code or submitting jobs."""
import argparse
import json
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def inspect_method(name, spec):
    files = [spec["entry"], *spec["related"]]
    for path in files:
        if not (ROOT / path).is_file():
            raise SystemExit(f"{name}: missing {path}")

    print(f"method/{name}  {spec['title']}")
    print(spec["description"])
    if spec.get("args"):
        command = [f"{k}={v}" for k, v in spec.get("env", {}).items()]
        command += ["python3", spec["entry"], *spec["args"]]
        print(shlex.join(command))
    else:
        print(spec["entry"])
        if "selector" in spec:
            print("    " + spec["selector"])
    for path in spec["related"]:
        print(f"  {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    methods = json.loads((ROOT / "methods.json").read_text(encoding="utf-8"))
    parser.add_argument("name", nargs="?", help="method name without the method/ prefix")
    parser.add_argument("--check", action="store_true", help="check listed paths and Python syntax")
    args = parser.parse_args()
    if args.name and args.name not in methods:
        parser.error(f"{args.name} is not part of this checkout")
    selected = [args.name] if args.name else list(methods)
    if args.check:
        files = set()
        for name in selected:
            spec = methods[name]
            for path in [spec["entry"], *spec["related"], *spec["files"]]:
                if not (ROOT / path).is_file():
                    raise SystemExit(f"{name}: missing {path}")
                files.add(path)
        sources = sorted(path for path in files if path.endswith(".py"))
        for path in sources:
            compile((ROOT / path).read_bytes(), path, "exec")
        print(f"OK: methods={len(selected)}, files={len(files)}, Python sources={len(sources)}")
    elif len(selected) == 1:
        inspect_method(selected[0], methods[selected[0]])
    else:
        for name in selected:
            print(f"{name:26} {methods[name]['title']}")


if __name__ == "__main__":
    main()
