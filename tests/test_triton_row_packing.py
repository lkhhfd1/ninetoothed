"""Tests for row packing of one-row-per-program Triton row-vector reductions."""

import pytest
import torch

import ninetoothed.language as ntl
from ninetoothed import Symbol, Tensor
from ninetoothed.compiler import make
from tests.utils import get_available_devices

WIDTH = Symbol("WIDTH", constexpr=True)


def _row_reduced_arrangement(x, out, WIDTH=WIDTH):
    return x.tile((1, WIDTH)), out.tile((1,))


def _row_arrangement(x, out, WIDTH=WIDTH):
    return x.tile((1, WIDTH)), out.tile((1, WIDTH))


def _row_sum(x, out):
    out = ntl.sum(x, axis=1)  # noqa: F841


def _row_softmax(x, out):
    maximum = ntl.max(x, axis=1)
    numerator = ntl.exp(x - maximum[:, None])
    out = numerator / ntl.sum(numerator, axis=1)[:, None]  # noqa: F841


def _compile(application, arrangement=_row_reduced_arrangement, tensors=None):
    return make(
        arrangement,
        application,
        (Tensor(2), Tensor(1)) if tensors is None else tensors,
        backend="triton",
        max_num_configs=1,
    )


def test_row_packing_emits_rows_loop():
    handle = _compile(_row_sum)
    source = handle._artifact.primary_source

    assert "ROWS: tl.constexpr" in source
    assert "offsets = tl.arange(0, BLOCK)[None, :]" in source
    assert (
        "nt_row_index = (tl.program_id(0) * ROWS + tl.arange(0, ROWS))[:, None]"
        in source
    )
    assert "axis=1, keep_dims=True" in source
    assert "max(1, min(8, 256 // block))" in source
    assert "max(1, min(4, 128 // block))" in source
    assert ">= 8192" in source
    assert ">= 2048 else 1" in source
    assert "warps = max(1, min(4, (rows * block) // 64))" in source
    assert "triton.cdiv(" in source


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("width", [32, 33])
def test_row_packing_runtime(device, width):
    sum_handle = _compile(_row_sum)
    softmax_handle = _compile(
        _row_softmax, arrangement=_row_arrangement, tensors=(Tensor(2), Tensor(2))
    )

    rows = 20003  # Not a multiple of the packed row count: exercises the tail.
    x = torch.randn((rows, width), device=device)

    output = torch.empty((rows,), device=device)
    sum_handle(x, output, WIDTH=width)
    torch.testing.assert_close(output, x.sum(dim=1), rtol=1e-4, atol=1e-4)

    normalized = torch.empty_like(x)
    softmax_handle(x, normalized, WIDTH=width)
    torch.testing.assert_close(
        normalized, torch.softmax(x, dim=1), rtol=1e-5, atol=1e-6
    )
