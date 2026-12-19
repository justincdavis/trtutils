.. _engine_memory:

Engine Execution and Memory
===========================

This guide covers the options of :py:class:`~trtutils.TRTEngine` that control how an engine
runs and where its memory lives. ``ImageModel`` and the ``trtutils.models`` wrappers take
the same options and pass them to their engine. For the basics of ``Buffer`` inputs, see
:ref:`tutorials_basic`.

Backends
--------

``backend`` is ``"auto"`` (the default), ``"async_v3"`` or ``"async_v2"``. ``"auto"`` uses
``execute_async_v3`` when TensorRT has it and ``execute_async_v2`` otherwise. Asking for a
backend the installed TensorRT lacks raises ``ValueError``. ``trtutils.FLAGS.EXEC_ASYNC_V3``
and ``FLAGS.EXEC_ASYNC_V2`` report what is available, see :ref:`nvtx_flags`.

CUDA graphs
-----------

``cuda_graph`` is on by default and only takes effect with ``async_v3``. The engine captures
a CUDA graph for an input configuration (the shape and device address of every input) once
it has been executed twice at unchanged shapes, and replays it afterwards. Warmup
iterations count toward this. Ways to see it at work:

- ``engine.cuda_graph_enabled`` reads (and sets) whether graphs are used.
- ``engine.graph_exec()`` launches the graph of the most recent execution without any input
  or output transfers and without synchronizing, so it can sit inside a larger stream
  pipeline. It raises ``RuntimeError`` if no graph was captured.
- ``engine.raw_exec(inputs)`` enqueues the network and returns the outputs as device-side
  Buffers, overwritten by the next execution. It does not use the engine's graph unless
  ``graph=True``, so it can be recorded into an outer graph.

Preprocessing and postprocessing of image models run outside the graphs.

Dynamic shapes
--------------

The engine runs at the shape of the Buffers it is given. TensorRT redoes setup whenever the
input shapes of a context change, and a CUDA graph only replays while they stay the same. An
engine that cycles through a few shapes runs faster with ``shape_contexts=N``: it keeps one
execution context per distinct input shape (least recently used evicted), each with its own
graphs. Set ``N`` above the number of shapes in use, or the engine thrashes, since creating a
context takes about 65 ms. Before TensorRT 10 contexts cannot share an optimization profile,
so the option is ignored and one context serves every shape.

Host memory
-----------

- ``pagelocked_mem`` (default on) allocates host staging memory pinned, which makes transfers
  faster and asynchronous. ``ImageModel`` defaults it to on as well.
- ``unified_mem`` uses ``cudaHostAllocMapped`` so host and device share memory, for devices
  with unified memory such as Jetson. By default it is on for Jetson and off elsewhere; read
  ``engine.unified_mem`` for the result. See also :ref:`jetson_performance`.

Outputs
-------

``execute`` returns copies of the outputs. With ``no_copy=True`` it returns the engine's own
host memory, which is overwritten in place by the next inference; copy anything you keep.

Buffers
-------

Every input is a :py:class:`~trtutils.core.Buffer`. Pick the constructor by where the data is:

- ``Buffer.wrap(obj)``: zero-copy view of a C-contiguous NumPy array, or of anything exposing
  ``__cuda_array_interface__`` (CuPy, PyTorch, Numba). Non-contiguous arrays raise
  ``ValueError``.
- ``Buffer.from_array(array, location)``: copy into a new allocation; any strides.
- ``Buffer.empty(shape, dtype, location)``, ``Buffer.device(shape, dtype)`` and
  ``Buffer.host_mapped(shape, dtype)``: new uninitialized allocations. Host Buffers are
  pinned by default.
- ``Buffer.from_ptr(...)``: a view over memory someone else owns.

Device Buffers are bound in place with no copy; host Buffers are copied to the device first.
Use ``numpy()`` or ``array`` to read data back, and ``copy_from`` / ``copy_to`` to move
data between Buffers. ``MemoryLocation.HOST`` and ``MemoryLocation.DEVICE`` select the
memory space.

.. code-block:: python

    from trtutils import Buffer, MemoryLocation, TRTEngine

    engine = TRTEngine("model.engine", backend="async_v3", cuda_graph=True, shape_contexts=3)

    # upload once, reuse across calls: no per-call copy
    device_input = Buffer.from_array(frame, MemoryLocation.DEVICE)
    outputs = engine.execute({"images": device_input})

Inputs can be a sequence in ``engine.input_names`` order or a mapping from input name to
Buffer; a mapping is safer because TensorRT does not promise to keep the ONNX input order.
