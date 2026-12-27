"""Single-site compatibility example. Use salmonpy.aj_observations for new jobs."""
from salmonpy.aj_observations import (
    ObservationCSV, publish, publish_after_job, _FILES, _RECEIPT, shutil, main,
)


def record_si_step(response, writer, feedback_J, point=10):
    """Call on the material leader after a successful single-site HSE step.

    Supply the actual vector returned to the field, including any projection.
    """
    context = response.context
    if (context.group.role != "material" or context.solver_comm.rank != 0
            or tuple(context.group.point_ids) != (point,)
            or response._local_bindings[point].backend.reduction != "leader"):
        raise ValueError("expected the single-point material leader")
    state = response.states[point]
    if response.failed or state.steps != response.step_index:
        raise ValueError("unaccepted material step")
    writer.append(response.step_index, response._A[0], state.A, state.current, feedback_J)


if __name__ == "__main__":
    main()
