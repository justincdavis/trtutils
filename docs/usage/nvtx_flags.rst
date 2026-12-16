.. _nvtx_flags:

NVTX Profiling and FLAGS
========================

NVTX
----

trtutils marks its work with NVTX ranges, which show up on the timeline of Nsight Systems.
The engine and the image models push ranges named like ``engine::init [name]``,
``image_model::preprocess [name]`` and ``image_model::run [name]``. Ranges are off by
default.

.. code-block:: python

    import trtutils

    trtutils.enable_nvtx()
    # ... create engines and run inference ...
    trtutils.disable_nvtx()

The ``--nvtx`` option of the CLI turns them on for any command, see :ref:`cli`. Ranges are
only pushed while ``FLAGS.NVTX_ENABLED`` is true, so enable NVTX before creating a model if
you want its ``init`` ranges.

For your own scopes, use the ``NVTX`` context manager. It pushes a range and turns trtutils
NVTX on for the duration of the block, restoring the previous state on exit:

.. code-block:: python

    from trtutils._nvtx import NVTX

    with NVTX("my pipeline"):
        detections = detector.end2end([image])

FLAGS
-----

``trtutils.FLAGS`` is a dataclass of capabilities detected when trtutils is imported. Read
it to branch on the platform. ``NVTX_ENABLED`` and ``JIT`` are switches, set through
``enable_nvtx`` and ``enable_jit``.

.. code-block:: python

    from trtutils import FLAGS

    if FLAGS.EXEC_ASYNC_V3:
        ...  # execute_async_v3 is available
    if FLAGS.TRT_VERSION >= (10, 0):
        ...

The main groups:

- CUDA: ``CUDA_VERSION`` (major, minor), ``CUDA_11``, ``CUDA_12``, ``CUDA_13``.
- TensorRT: ``TRT_VERSION`` (major, minor) and the capabilities of the installed version,
  such as ``EXEC_ASYNC_V3``, ``EXEC_ASYNC_V2``, ``STRONGLY_TYPED_SUPPORTED``,
  ``WEAK_TYPING``, ``INT8_CALIBRATION``, ``PROFILE_SHARING``, ``TRT_HAS_UINT8`` and
  ``TRT_HAS_INT64``. ``FLAGS.TRT_10`` marks the I/O tensor API and is also true on
  TensorRT 8.6; compare ``TRT_VERSION`` to gate on a version.
- System: ``IS_JETSON``, ``SM_VERSION`` (compute capability as an integer, 7.5 is 75),
  ``SM_ARCH``, ``IS_BLACKWELL`` (SM 10.0 or newer), ``DEVICE_NAME``, ``HAS_DLA`` and
  ``NUM_DLA_CORES``.
- Switches: ``NVTX_ENABLED``, and ``JIT`` with ``FOUND_NUMBA``.

The ``Flags`` class docstring in ``src/trtutils/_flags.py`` lists every field.

Layer-level profiling
---------------------

NVTX shows where host and GPU time goes across a pipeline. For per-layer engine timings use
:py:func:`trtutils.profiling.profile_engine`, and for engine throughput
:py:func:`trtutils.benchmark_engine`; both are also available from the CLI, see :ref:`cli`.
