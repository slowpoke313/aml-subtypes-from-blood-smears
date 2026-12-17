"""Write the settings of every experiment to configs/experimentNN.json.

    python tools/export_settings.py            # write configs/
    python tools/export_settings.py --check    # compare configs/ with the scripts

The values are read from the scripts themselves: the constants at the top of
each file and the defaults of its command-line options. The scripts do not
read configs/. To change a setting, use the command-line options.

A few defaults depend on the number of CPU threads (for example --n-jobs of
experiment30.py). They are exported for the 16 threads of the original
machine, so that the files do not depend on where this tool runs.
"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
CONFIGS = ROOT / "configs"
SCRIPTS = [f"experiment{n}" for n in (6, 14, 22, 23, 24, 25, 26, 27, 28, 29, 30)]
ORIGINAL_CPU_THREADS = 16
NOTE = ("Exported from the script by tools/export_settings.py. "
        "The script does not read this file.")


class ParserFound(Exception):
    pass


def plain(value):
    """JSON form of a constant; paths become relative to the repository."""
    if isinstance(value, Path):
        try:
            return value.relative_to(ROOT).as_posix()
        except ValueError:
            return value.as_posix()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((plain(v) for v in value), key=str)
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(type(value).__name__)


def constants(module):
    out = {}
    for name, value in vars(module).items():
        if not name.isupper() or name.startswith("_"):
            continue
        try:
            out[name] = plain(value)
        except TypeError:
            continue
    return out


def parser_of(module):
    """The script's own parser, caught before it reads the command line."""
    original = argparse.ArgumentParser.parse_args

    def catch(self, *args, **kwargs):
        raise ParserFound(self)

    argparse.ArgumentParser.parse_args = catch
    try:
        module.parse_args()
    except ParserFound as found:
        return found.args[0]
    finally:
        argparse.ArgumentParser.parse_args = original
    raise RuntimeError(f"{module.__name__}: parse_args() did not parse")


def options(parser):
    rows = []
    for action in parser._actions:
        if not action.option_strings or action.dest == "help":
            continue
        row = {"option": action.option_strings[0],
               "default": plain(action.default)}
        if action.choices:
            row["choices"] = plain(list(action.choices))
        if action.help and action.help != argparse.SUPPRESS:
            row["help"] = action.help
        rows.append(row)
    return rows


def settings(name):
    module = importlib.import_module(name)
    return {"script": f"experiments/{name}.py", "note": NOTE,
            "options": options(parser_of(module)),
            "constants": constants(module)}


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--check", action="store_true",
                     help="compare only, write nothing")
    args = cli.parse_args()
    os.cpu_count = lambda: ORIGINAL_CPU_THREADS
    sys.path.insert(0, str(EXPERIMENTS))
    CONFIGS.mkdir(exist_ok=True)
    different = []
    for name in SCRIPTS:
        text = json.dumps(settings(name), indent=2, ensure_ascii=False) + "\n"
        path = CONFIGS / f"{name}.json"
        if args.check:
            same = path.exists() and path.read_text(encoding="utf-8") == text
            print(f"{'same     ' if same else 'DIFFERENT'}  {path.name}")
            if not same:
                different.append(name)
        else:
            path.write_text(text, encoding="utf-8")
            print(f"wrote configs/{path.name}")
    if different:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
