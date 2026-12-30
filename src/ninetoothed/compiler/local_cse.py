"""Block-local common subexpression elimination (CSE) for the generic SSA dialect.

The pass removes duplicate pure scalar/expression operations inside a block
and rewrites their uses to the first equivalent result.  It is deliberately
conservative:

* only region-free operations from the pure expression families (``arith.``,
  ``cmp.``, ``math.``, ``dtype.``, ``shape.``, ``index.`` and
  ``select.where``) are candidates;
* tensor-producing operations (``tensor.*``), reductions (``reduce.*``) and
  anything with memory effects or regions are left untouched, so no storage
  identity or aliasing can change;
* two operations are considered equivalent only when the opcode, substituted
  operands, structurally frozen attributes and result types all match exactly.

Because SSA names are unique and definitions dominate uses, replacing a
dropped result with an earlier equivalent value preserves semantics.  The pass
is a ``hardware_independent`` optimization and, like the LICM pass, is
opt-in (``default_enabled=False``).
"""

from collections.abc import Mapping
from dataclasses import replace

from ninetoothed.compiler.passes import HARDWARE_INDEPENDENT, Pass

_CANDIDATE_PREFIXES = ("arith.", "cmp.", "math.", "dtype.", "shape.", "index.")


def _is_candidate(operation):
    if operation.regions or not operation.results:
        return False

    if operation.opcode == "select.where":
        return True

    if not operation.opcode.startswith(_CANDIDATE_PREFIXES):
        return False

    # The ``math.rand`` opcode is nondeterministic and must never be merged.
    return operation.opcode != "math.rand"


def _canonical(value):
    """Return a hashable, order-independent structural key for an attribute."""
    if isinstance(value, Mapping):
        return ("map", tuple(sorted((str(k), _canonical(v)) for k, v in value.items())))

    if isinstance(value, (tuple, list)):
        return ("seq", tuple(_canonical(v) for v in value))

    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted(repr(_canonical(v)) for v in value)))

    return ("atom", repr(value))


def _value_key(value):
    return _canonical(value.type)


def _remap_value(value, remap):
    if isinstance(value, str):
        return remap.get(value, value)

    if isinstance(value, Mapping):
        return {key: _remap_value(item, remap) for key, item in value.items()}

    if isinstance(value, tuple):
        return tuple(_remap_value(item, remap) for item in value)

    if isinstance(value, list):
        return [_remap_value(item, remap) for item in value]

    return value


class LocalCSE(Pass):
    """Remove duplicate pure scalar/expression operations inside a block."""

    name = "ssa.local_cse"
    category = HARDWARE_INDEPENDENT
    phase = "optimization"
    default_enabled = False

    def run(self, program, context):
        del context

        removed = 0
        removed_values = []

        def rewrite_block(block, inherited):
            nonlocal removed

            remap = dict(inherited)
            table = {}
            operations = []

            for operation in block.operations:
                operands = tuple(remap.get(name, name) for name in operation.operands)
                attrs = _remap_value(operation.attrs, remap)

                if not _is_candidate(operation):
                    operations.append(
                        replace(
                            operation,
                            operands=operands,
                            attrs=attrs,
                            regions=tuple(
                                rewrite_block(region, remap)[0]
                                for region in operation.regions
                            ),
                        )
                    )
                    continue

                key = (
                    operation.opcode,
                    operands,
                    _canonical(attrs),
                    tuple(_value_key(result) for result in operation.results),
                )
                previous = table.get(key)

                if previous is not None and len(previous) == len(operation.results):
                    for dropped, kept in zip(operation.results, previous):
                        remap[dropped.name] = kept
                        removed_values.append(dropped.name)

                    removed += 1
                    continue

                table[key] = tuple(result.name for result in operation.results)
                operations.append(replace(operation, operands=operands, attrs=attrs))

            return replace(block, operations=tuple(operations)), remap

        blocks = []
        outputs = program.outputs

        for index, block in enumerate(program.blocks):
            new_block, remap = rewrite_block(block, {})
            blocks.append(new_block)

            if index == 0:
                outputs = tuple(
                    replace(value, name=remap.get(value.name, value.name))
                    for value in program.outputs
                )

        metadata = dict(program.metadata)
        metadata["local_cse"] = {
            "removed": removed,
            "values": tuple(removed_values),
        }

        return replace(
            program, blocks=tuple(blocks), outputs=outputs, metadata=metadata
        )
