"""The loop that the experiments share: one record on disk for each target, method, and seed."""
from __future__ import annotations

import os
from typing import Callable, Sequence

import torch
from projorg import checkpointsdir

IGNORED = ["experiment_name", "targets", "methods", "seeds", "gpu_id", "phase"]
SEQUENCES = [("targets", str), ("methods", str), ("seeds", int)]


def device_of(args) -> torch.device:
    return torch.device(f"cuda:{args.gpu_id}" if args.gpu_id >= 0 and torch.cuda.is_available() else "cpu")


def path_of(args, target: str, method: str, seed: int) -> str:
    return os.path.join(checkpointsdir(args.experiment), f"{target}_{method}_{seed}.pt")


def train(args, run: Callable) -> None:
    """Saves ``run(args, target, method, seed, device)`` for the runs that are not on disk yet."""
    for target in args.targets:
        for method in args.methods:
            for seed in args.seeds:
                path = path_of(args, target, method, seed)
                if not os.path.exists(path):
                    record = run(args, target, method, seed, device_of(args))
                    torch.save(record, path + ".part")
                    os.replace(path + ".part", path)
                    print(f"{target}, {method}, seed {seed}: {record['summary']}")


def load_records(args, methods: Sequence[str] | None = None) -> dict[str, dict[str, list[dict]]]:
    """The records on disk by target and method, in the order of ``args.seeds``, without those that have none."""
    methods, found = methods or args.methods, {}
    for target in args.targets:
        for method in methods:
            paths = [path_of(args, target, method, seed) for seed in args.seeds]
            for path in filter(os.path.exists, paths):
                record = torch.load(path, map_location="cpu", weights_only=False)
                found.setdefault(target, {}).setdefault(method, []).append(record)
    if not found:
        raise SystemExit(f"No records of {', '.join(methods)} in {checkpointsdir(args.experiment)}")
    return found
