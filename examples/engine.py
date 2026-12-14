# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""File showcasing the TRTEngine class."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from trtutils import FLAGS, Buffer, MemoryLocation, TRTEngine


# This example shows how to use the TRTEngine class
# with a simple engine file
def main() -> None:
    """Run the example."""
    engine_path = Path(__file__).parent.parent / "data" / "engines" / "simple.engine"

    # backend="auto" picks async_v3 when available, otherwise async_v2.
    # CUDA graphs only apply to async_v3 and are captured automatically
    # once the same input shapes and addresses have been run twice.
    engine = TRTEngine(
        engine_path,
        backend="auto",
        warmup=True,
        pagelocked_mem=True,
        cuda_graph=True,
    )
    print(f"async_v3 available: {FLAGS.EXEC_ASYNC_V3}, graphs: {engine.cuda_graph_enabled}")
    print(f"inputs: {engine.input_names}, outputs: {engine.output_names}")

    # inputs are Buffers; get_random_input returns host Buffers
    rand_input = engine.get_random_input()
    outputs = engine.execute(rand_input)
    for output in outputs:
        print(output.shape)

    # Buffer.wrap views existing data without copying it:
    # C-contiguous numpy arrays, or CUDA arrays (CuPy, PyTorch, ...)
    # via __cuda_array_interface__
    data = [Buffer.wrap(np.ascontiguousarray(b.array)) for b in rand_input]
    outputs = engine.execute(data)

    # a mapping from input name to Buffer is safest when inputs share a shape and dtype
    named = {name: buf for name, buf in zip(engine.input_names, data)}
    outputs = engine.execute(named)

    # device Buffers are read by TensorRT in place
    device_data = [Buffer.from_array(b.array, MemoryLocation.DEVICE) for b in rand_input]
    outputs = engine.execute(device_data)
    print([output.shape for output in outputs])

    # no_copy returns the engine's own output memory, overwritten by the next execution
    outputs = engine.execute(device_data, no_copy=True)

    # replay the captured CUDA graph; this does not copy data or synchronize
    if engine.cuda_graph_enabled:
        engine.graph_exec(debug=True)


if __name__ == "__main__":
    main()
