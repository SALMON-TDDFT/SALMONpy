# External electronic response

`salmonpy.external_response` is an opt-in adapter interface for an independent
external electron solver at each material point. It uses the existing
`MaterialBinding` and `ResponseSession` dispatch in both checked and performance
modes. The initial implementation requires one SALMONpy rank per material group;
the worker's own threading and process model are adapter-specific.

## Physical and temporal contract

- Input is the three Cartesian components of velocity-gauge A/c in atomic units.
- Output is physical charge-current density in atomic units. Charge sign, cell
  volume, spin multiplicity and the diamagnetic contribution must be established
  by the solver adapter. There is no implicit polarization projection or J0
  subtraction.
- `InitialResponse(dt, last_step, time, current)` describes a worker initialized
  with zero A/c and its independently measured J0 at time zero.
- `EndpointRequest(step, start, end, A_start, A_end)` contains both endpoints.
  The adapter must implement and document the corresponding propagation and
  endpoint observation convention. `EndpointResponse` returns the interval
  identifier, both times and its accepted endpoint J. The current is available
  for the next field update.
- `Completion(step, exit_code)` must identify the final interval and successful
  worker termination. A final J is accepted only after completion is verified.

The interface rejects unexpected interval/time, nonfinite vectors and abnormal
completion. Failure closes and invalidates the state; accepted J and step remain
available for diagnosis, and the state cannot be advanced again. It does not
support restart, rollback, multiple ranks per material group or nonzero initial A.

## Implementing an adapter

Implement `ExternalWorker.initialize(timeout)`, `advance(request, timeout)`,
`finish(timeout)` and `close()`. Transport, timeout enforcement, process cleanup,
solver-specific units, verified executable and input preparation belong to that
adapter. The caller supplies a fresh independent worker for every point. The
factory must verify all fixed files and runtime dependencies and must arrange
proper scientific approval before any real execution.

```python
from salmonpy.external_response import bind_external

binding = bind_external(
    key="Si-external",
    identity=fixed_model_identity,
    backend_identity="my-adapter/1",
    worker_factory=connect_verified_worker,
    timeout=120.0,
)
```

`identity` identifies fixed model/input/runtime data; `backend_identity` identifies
the adapter's protocol version. Preparing the binding is side-effect-free.
The existing exciting sodium adapter uses these same response records and common
state validation while retaining its own executable/input verification and wire
protocol (see [exciting live connection](exciting-live-connection.md)).

For a new solver, validate its official reference, physical current convention,
zero-field and weak-field responses, prescribed-field versus endpoint exchange,
and then point feedback. The generic synthetic tests establish the host protocol
only. `salmonpy.coupling_energy` can subsequently compare saved field flux and
signed J·E work, with electronic total-energy comparison limited to compatible
energy functionals. No live Elk adapter or real multiprocess validation is
established by this interface.

For native GS provenance, runtime dependencies and ABI evidence, see
[External ground state and runtime records](external-records.md).
