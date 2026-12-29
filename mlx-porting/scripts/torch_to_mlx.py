"""Generate an MLX function from any torch module, and swap it under an unmodified torch pipeline.

Built on the MLX exporter of Hugging Face transformers (branch `exporters-mlx`), whose internals it imports: check
those imports first when the branch moves. See `references/generated-networks.md` for setup, limits and pitfalls.

    fn, program, seconds = convert(module.eval(), (x,))     # fn takes and returns mx.array
    swap(pipe.transformer, "transformer")                   # then call `pipe(...)` as usual
"""

import time

import mlx.core as mx
import torch
from torch.utils import _pytree as pytree
from transformers.exporters.exporter_mlx import _mlx_decompositions, _to_mlx_program
from transformers.exporters.mlx_fusions import fuse_for_mlx
from transformers.exporters.mlx_ops import MLX_OPS, MLXProgram, lower_graph, run_graph, to_mlx, to_torch

# Ops the exporter lacks go here, one line each. The export error names the missing one.
MLX_OPS.setdefault("aten.leaky_relu.default", lambda x, slope=0.01: mx.where(x > 0, x, x * slope))

STATS = {}
_OUTPUT = [None]  # a module global: torch.export restores the attributes a module sets while it is traced


def _refs(value):
    if isinstance(value, dict):
        if "__node__" in value:
            return {value["__node__"]}
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return set().union(*[_refs(item) for item in value]) if value else set()
    return set()


def fold(program):
    """Evaluate the input-independent nodes once on the CPU, which has the float64 that Metal lacks."""
    graph = program.graph
    known, constant, rest = set(graph["tensors"]), [], []
    for node in graph["nodes"]:
        if _refs(node["args"]) | _refs(node["kwargs"]) <= known:
            known.add(node["name"])
            constant.append(node)
        else:
            rest.append(node)
    used = set(graph["outputs"]).union(*[_refs(n["args"]) | _refs(n["kwargs"]) for n in rest])
    frontier = sorted({n["name"] for n in constant} & used)
    if not frontier:
        return program
    with mx.stream(mx.cpu):
        sub = lower_graph({**graph, "inputs": [], "nodes": constant, "outputs": frontier})
        values = dict(zip(frontier, run_graph(sub, program.weights)))
        arrays = {k: v for k, v in values.items() if isinstance(v, mx.array)}
        mx.eval(list(arrays.values()))
    # Host scalars become graph constants. No model tried so far produced one: check this path if yours does.
    scalars = {k: v for k, v in values.items() if k not in arrays}
    return MLXProgram(
        {
            **graph,
            "nodes": rest,
            "constants": {**graph["constants"], **scalars},
            "tensors": {**graph["tensors"], **{k: k for k in arrays}},
        },
        {**program.weights, **arrays},
    )


def convert(model, args=(), kwargs=None, dynamic_shapes=None, quantizer=None):
    """`(function on mx.array, program, seconds)`. `quantizer`: an exporter `MLXQuantizer`."""
    start = time.perf_counter()
    with torch.no_grad():
        exported = torch.export.export(model, args, kwargs or {}, strict=False, dynamic_shapes=dynamic_shapes)
    exported = exported.run_decompositions(_mlx_decompositions())
    state = {**exported.state_dict, **exported.constants}
    buffers = {
        spec.arg.name: state[spec.target]
        for spec in exported.graph_signature.input_specs
        if spec.target in state and isinstance(state[spec.target], torch.Tensor)
    }
    fuse_for_mlx(exported.graph, buffers)
    program, _ = _to_mlx_program(exported, {}, model)  # `model` names the weights, which the quantizer needs
    program = fold(program)
    if quantizer is not None:
        program = quantizer.quantize(program, {}, None)
    graph, weights = lower_graph(program.graph), program.weights

    def function(*arrays):
        return run_graph(graph, weights, *arrays)

    function = mx.compile(function) if program.graph["compiled"] else function
    return function, program, time.perf_counter() - start


class _TensorsOnly(torch.nn.Module):
    """The original forward as a function of its tensor arguments; every other argument is baked in."""

    def __init__(self, module, forward, spec, leaves):
        super().__init__()
        self.module, self.original, self.spec, self.leaves = module, forward, spec, leaves

    def forward(self, *tensors):
        tensors = iter(tensors)
        leaves = [next(tensors) if isinstance(leaf, torch.Tensor) else leaf for leaf in self.leaves]
        args, kwargs = pytree.tree_unflatten(leaves, self.spec)
        outputs, spec = pytree.tree_flatten(self.original(*args, **kwargs))
        _OUTPUT[0] = (spec, [None if isinstance(o, torch.Tensor) else (o,) for o in outputs])
        return tuple(o for o in outputs if isinstance(o, torch.Tensor))


def swap(module, name):
    """Run `module.forward` on MLX, exported on first use for each call signature (shapes, dtypes, constants)."""
    original, cache = module.forward, {}
    stats = STATS.setdefault(name, {"exports": 0, "calls": 0})

    def forward(*args, **kwargs):
        leaves, spec = pytree.tree_flatten((args, kwargs))
        tensors = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
        key = str(spec), tuple(
            (tuple(leaf.shape), leaf.dtype) if isinstance(leaf, torch.Tensor) else repr(leaf) for leaf in leaves
        )
        if key not in cache:
            module.forward = original
            try:
                wrapper = _TensorsOnly(module, original, spec, leaves)
                function, *_ = convert(wrapper, tuple(t.detach().clone() for t in tensors))
            finally:
                module.forward = forward
            cache[key] = function, _OUTPUT[0]
            stats["exports"] += 1
        function, (out_spec, constants) = cache[key]
        outputs = function(*[to_mlx(t.detach().contiguous()) for t in tensors])
        mx.eval(outputs)
        stats["calls"] += 1
        outputs = iter(outputs)
        return pytree.tree_unflatten([to_torch(next(outputs)).clone() if c is None else c[0] for c in constants], out_spec)

    module.forward = forward
    return module
