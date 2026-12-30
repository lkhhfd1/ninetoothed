"""Static checks for the opt-in block-local CSE pass (``ssa.local_cse``)."""

import re

import pytest

import ninetoothed.language as ntl
from ninetoothed import Symbol, Tensor
from ninetoothed.compiler.driver import DEFAULT_COMPILER, CompileRequest
from ninetoothed.compiler.local_cse import LocalCSE
from ninetoothed.compiler.passes import PipelineSpec, default_spec
from ninetoothed.frontend.python import from_application
from ninetoothed.ir import TensorSpec, ssa

CSE = "ssa.local_cse"
BM = Symbol("BLOCK_SIZE_M", meta=True)
BN = Symbol("BLOCK_SIZE_N", meta=True)
BK = Symbol("BLOCK_SIZE_K", meta=True)


def arrange_2d(x, out):
    return x.tile((1, 256)).tile((1, -1)), out.tile((1, 256)).tile((1, -1))


def arrange_gemm(lhs, rhs, output):
    out_tiled = output.tile((BM, BN))
    lhs_tiled = lhs.tile((BM, BK)).tile((1, -1)).expand((-1, out_tiled.shape[1]))
    lhs_tiled.dtype = lhs_tiled.dtype.squeeze(0)
    rhs_tiled = rhs.tile((BK, BN)).tile((-1, 1)).expand((out_tiled.shape[0], -1))
    rhs_tiled.dtype = rhs_tiled.dtype.squeeze(1)

    return lhs_tiled, rhs_tiled, out_tiled


def pointwise_duplicated_scale(x, out):
    for i in range(x.shape[0]):
        scale_a = x.shape[1] + 2
        scale_b = x.shape[1] + 2
        out[i] = x[i] * scale_a + scale_b


def reduction_duplicated_scale(x, out):
    accumulator = ntl.zeros(x.dtype.shape, dtype=ntl.float32)

    for i in range(x.shape[0]):
        scale_a = x.shape[1] + 3
        scale_b = x.shape[1] + 3
        accumulator += ntl.cast(x[i], ntl.float32) * (scale_a - scale_b)

    final = ntl.rsqrt(ntl.sum(accumulator) + 1e-5)

    for i in range(x.shape[0]):
        out[i] = x[i] * final


def linear_duplicated_scale(lhs, rhs, output):
    accumulator = ntl.zeros(output.shape, dtype=ntl.float32)

    for k in range(lhs.shape[0]):
        scale_a = output.shape[1] + 1
        scale_b = output.shape[1] + 1
        accumulator += ntl.dot(lhs[k], rhs[k]) * (scale_a - scale_b)

    output = accumulator.to(ntl.float16)


def pointwise_no_duplicate(x, out):
    for i in range(x.shape[0]):
        out[i] = x[i] * 2.0


T2 = (
    TensorSpec(ndim=2, shape=("m", "k"), dtype="float32", name="x"),
    TensorSpec(ndim=2, shape=("m", "k"), dtype="float32", name="out"),
)
T3 = (
    TensorSpec(ndim=2, shape=("m", "k"), dtype="float32", name="lhs"),
    TensorSpec(ndim=2, shape=("k", "n"), dtype="float32", name="rhs"),
    TensorSpec(ndim=2, shape=("m", "n"), dtype="float32", name="output"),
)


def _count_ops(program):
    total = 0

    def walk(block):
        nonlocal total

        for op in block.operations:
            total += 1

            for region in op.regions:
                walk(region)

    for block in program.blocks:
        walk(block)
    return total


DUP_CASES = [
    pytest.param(
        pointwise_duplicated_scale,
        arrange_2d,
        (Tensor(2, other=0), Tensor(2)),
        T2,
        id="pointwise",
    ),
    pytest.param(
        reduction_duplicated_scale,
        arrange_2d,
        (Tensor(2, other=0), Tensor(2)),
        T2,
        id="reduction",
    ),
    pytest.param(
        linear_duplicated_scale,
        arrange_gemm,
        (Tensor(2), Tensor(2), Tensor(2)),
        T3,
        id="linear",
    ),
]


@pytest.mark.parametrize("app,arrangement,tensors,specs", DUP_CASES)
def test_local_cse_removes_duplicates(app, arrangement, tensors, specs):
    program = from_application(app, specs, kind=app.__name__)
    before = _count_ops(program)

    optimized = LocalCSE().run(program, None)
    ssa.verify_program(optimized)

    assert optimized.metadata["local_cse"]["removed"] > 0
    after = _count_ops(optimized)
    assert after < before
    assert after == before - optimized.metadata["local_cse"]["removed"]


@pytest.mark.parametrize("app,arrangement,tensors,specs", DUP_CASES)
def test_local_cse_is_idempotent(app, arrangement, tensors, specs):
    program = from_application(app, specs, kind=app.__name__)

    once = LocalCSE().run(program, None)
    twice = LocalCSE().run(once, None)

    ssa.verify_program(twice)
    assert twice.metadata["local_cse"]["removed"] == 0
    assert _count_ops(twice) == _count_ops(once)


def test_local_cse_is_conservative_without_duplicates():
    program = from_application(pointwise_no_duplicate, T2, kind="no_duplicate")
    before = _count_ops(program)

    optimized = LocalCSE().run(program, None)
    ssa.verify_program(optimized)

    assert optimized.metadata["local_cse"]["removed"] == 0
    assert _count_ops(optimized) == before


def test_local_cse_runs_in_custom_pipeline():
    app = pointwise_duplicated_scale
    passes = list(default_spec("triton").passes)
    pipeline = PipelineSpec(
        passes=(passes[0], CSE, *passes[1:]),
        mode="custom",
        reason="test local CSE pipeline",
    )

    request = CompileRequest(
        arrangement=arrange_2d,
        application=app,
        tensors=(Tensor(2, other=0), Tensor(2)),
        backend="triton",
        pipeline=pipeline,
    )
    result = DEFAULT_COMPILER.compile(request)
    assert result.artifact.primary_source


def _emitted_assignment_count(app, arrangement, tensors, *, cse):
    passes = list(default_spec("triton").passes)
    pipeline = None

    if cse:
        pipeline = PipelineSpec(
            passes=(passes[0], CSE, *passes[1:]),
            mode="custom",
            reason="test local CSE emission",
        )

    request = CompileRequest(
        arrangement=arrangement,
        application=app,
        tensors=tensors,
        backend="triton",
        pipeline=pipeline,
    )
    source = DEFAULT_COMPILER.compile(request).artifact.primary_source

    return len(re.findall(r"^\s+\w+\s*=", source, re.MULTILINE))


@pytest.mark.parametrize("app,arrangement,tensors,specs", DUP_CASES)
def test_local_cse_reduces_emitted_assignments(app, arrangement, tensors, specs):
    base = _emitted_assignment_count(app, arrangement, tensors, cse=False)
    cse = _emitted_assignment_count(app, arrangement, tensors, cse=True)
    assert cse < base


T1 = (
    TensorSpec(ndim=1, shape=("m",), dtype="float32", name="x"),
    TensorSpec(ndim=1, shape=("m",), dtype="float32", name="out"),
)


def shared_index_store(x, out):
    for i in range(x.shape[0]):
        out[2 * i] = x[i]
        out[2 * i + 1] = x[i]


def test_local_cse_remaps_value_references_in_attrs():
    program = from_application(shared_index_store, T1, kind="shared_index")
    optimized = LocalCSE().run(program, None)

    ssa.verify_program(optimized)
    assert optimized.metadata["local_cse"]["removed"] > 0
