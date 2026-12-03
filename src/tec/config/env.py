"""Resolve dataset, checkpoint and output paths from a TOML profile."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
ENV_DIR = REPO_ROOT / "configs" / "tec" / "env"


@dataclass(frozen=True)
class Env:
    name: str
    data_root: Path
    model_root: Path
    artifact_root: Path
    runtime: dict = field(default_factory=dict)

    def run_dir(self, experiment: str, run: str) -> Path:
        path = self.artifact_root / "runs" / experiment / run
        path.mkdir(parents=True, exist_ok=True)
        return path

    def model_path(self, model: str) -> Path:
        return self.model_root / Path(model).expanduser()


def load_env(profile: str | os.PathLike | None = None) -> Env:
    """Load a named profile or a TOML file. Relative paths start at the profile's directory."""
    path = Path(profile or os.getenv("TEC_ENV") or os.getenv("SEMVID2_ENV") or "default").expanduser()
    if path.suffix != ".toml":
        private = ENV_DIR / f"{path}.local.toml"
        path = private if private.is_file() else ENV_DIR / f"{path}.toml"
    with path.open("rb") as stream:
        raw = tomllib.load(stream)

    def resolve(value):
        return (path.parent / Path(os.path.expandvars(value)).expanduser()).resolve()

    paths = {key: resolve(raw["paths"][key]) for key in ("data_root", "model_root", "artifact_root")}
    guard = raw.get("guard", {}).get("allowed_root")
    if guard and any(not location.is_relative_to(resolve(guard)) for location in paths.values()):
        raise ValueError(f"{path} contains a path outside its allowed root")
    return Env(raw.get("name", path.stem), **paths, runtime=raw.get("runtime", {}))
