"""Thin stdlib-only subprocess adapter for the `faminesight` JSON CLI."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_BINARY = Path(__file__).resolve().parent.parent / "target" / "release" / "faminesight"


class FamineSightClient:
    """Advisory-only subprocess wrapper around the `faminesight` CLI."""

    def __init__(self, binary_path: Path | str | None = None) -> None:
        self.binary_path = Path(binary_path) if binary_path is not None else DEFAULT_BINARY

    def _invoke(self, subcommand: str, payload: dict[str, Any]) -> dict[str, Any]:
        raw_in = json.dumps(payload, separators=(",", ":"))
        proc = subprocess.run(
            [str(self.binary_path), subcommand],
            input=raw_in,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"faminesight {subcommand} failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )
        try:
            result = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"invalid JSON response from faminesight {subcommand}: {exc}") from exc
        if not isinstance(result, dict):
            raise RuntimeError(
                f"expected JSON object response from faminesight {subcommand}, got {type(result).__name__}"
            )
        if result.get("advisory_only") is not True:
            raise RuntimeError("response missing required advisory_only=true invariant")
        return result

    def fuse(
        self,
        observations: list[dict[str, Any]],
        *,
        config: dict[str, Any] | None = None,
        threads: int = 0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"observations": observations, "threads": threads}
        if config is not None:
            payload["config"] = config
        return self._invoke("fuse", payload)

    def anomaly(
        self,
        points: list[list[float]],
        *,
        query: list[list[float]] | None = None,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"points": points}
        if query is not None:
            payload["query"] = query
        if config is not None:
            payload["config"] = config
        return self._invoke("anomaly", payload)

    def forecast(
        self,
        observations: list[dict[str, Any]],
        *,
        config: dict[str, Any] | None = None,
        threads: int = 0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"observations": observations, "threads": threads}
        if config is not None:
            payload["config"] = config
        return self._invoke("forecast", payload)

    def forecast_direct(
        self,
        train_x: list[list[float]],
        train_y: list[int],
        query_x: list[list[float]],
        *,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "train_x": train_x,
            "train_y": train_y,
            "query_x": query_x,
        }
        if config is not None:
            payload["config"] = config
        return self._invoke("forecast", payload)

    def bench(
        self,
        observations: list[dict[str, Any]],
        *,
        config: dict[str, Any] | None = None,
        threads: int = 0,
        include_outputs: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "observations": observations,
            "threads": threads,
            "include_outputs": include_outputs,
        }
        if config is not None:
            payload["config"] = config
        return self._invoke("bench", payload)
