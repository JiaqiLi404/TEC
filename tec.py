"""Evaluate visual token selectors and measure streaming efficiency."""

import argparse
import sys
from importlib import import_module

COMMANDS = {
    "run": "run_sweep",
    "summarize": "summarize",
    "paired": "paired",
    "latency": "bench_stream",
    "online": "online",
    "ovobench": "ovobench",
    "small-objects": "small_objects",
    "stamp-memory": "stamp_memory",
}


def main():
    parser = argparse.ArgumentParser(prog="python -m tec", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    command = parser.parse_args(sys.argv[1:2]).command
    sys.argv = [f"{parser.prog} {command}", *sys.argv[2:]]
    import_module(f"tools.tec.{COMMANDS[command]}").main()


if __name__ == "__main__":
    main()
