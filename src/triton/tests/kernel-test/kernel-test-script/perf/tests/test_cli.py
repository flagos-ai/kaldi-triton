from __future__ import annotations

import pytest

from core.cli import build_common_parser


def _required_args() -> list[str]:
    return ["--platform", "nvidia", "--manifest", "smoke.yaml"]


def test_perf_arguments_are_available_to_kernel_runner() -> None:
    parser = build_common_parser("kernel", "test")
    args = parser.parse_args(
        [
            *_required_args(),
            "--perf-mode",
            "--perf-repeat",
            "5",
            "--perf-warmup",
            "0",
            "--perf-sizes",
            "128x128,1024x512",
            "--perf-profiler",
        ]
    )

    assert args.perf_mode is True
    assert args.perf_repeat == 5
    assert args.perf_warmup == 0
    assert args.perf_sizes == "128x128,1024x512"
    assert args.perf_profiler is True


@pytest.mark.parametrize(
    ("argument", "value"),
    [("--perf-repeat", "0"), ("--perf-warmup", "-1")],
)
def test_perf_arguments_reject_invalid_counts(argument: str, value: str) -> None:
    parser = build_common_parser("kernel", "test")
    with pytest.raises(SystemExit):
        parser.parse_args([*_required_args(), argument, value])
