"""Package-authored errors, retaining the previous built-in catch families.

Operating-system, dependency and user-callback exceptions are not normalized.
An exception type alone does not guarantee that a whole coupled run rolled back.
"""

__all__ = ['SalmonpyError', 'InputError', 'InputTypeError', 'NumericalError',
           'RuntimeFailure', 'SnapshotError', 'SCFReviewRequired', 'failure_info']


class SalmonpyError(Exception):
    """Base for errors explicitly raised by SALMONpy's library APIs."""
    _failure_kind = "unknown"


class InputError(SalmonpyError, ValueError):
    """An input value or requested state transition is unsupported."""


class InputTypeError(InputError, TypeError):
    """An input has an unsupported Python type (also catchable as TypeError)."""


class NumericalError(SalmonpyError, FloatingPointError):
    """A numerical operation produced an invalid/nonfinite result."""


class RuntimeFailure(SalmonpyError, RuntimeError):
    """A runtime is unavailable, failed, or did not establish a valid result."""


class SnapshotError(InputError):
    """A snapshot is incompatible or invalid; restore leaves the state intact."""


class SCFReviewRequired(SalmonpyError, RuntimeError):
    """SCF ended unconverged; inspect retained data before continuing.

    result is the saved GroundStateResult or live NativeGSState (not closed).
    report_directory contains diagnostics, or None if report writing failed.
    """

    _failure_kind = "scf_review"

    def __init__(self, result, report_directory):
        self.result = result
        self.report_directory = report_directory
        location = str(report_directory) if report_directory is not None else str(result.directory)
        super().__init__('SCF not converged: automatic continuation paused. '
                         'Inspect residual history and threshold in ' + location +
                         '. Retained results/state remain available as exception.result; '
                         'do not bypass review automatically.')


# phase, scope, preservation, MPI agreement, possible recovery after review.
# None means no guarantee. These observations never authorize execution.
_FAILURES = {
    'unknown': ('unknown', 'unknown', None, None, 'stop'),
    'preflight': ('audit', 'proposal', None, None, 'correct_and_reaudit'),
    'unresolved': ('launch', 'attempt', None, None, 'reconcile'),
    'job_failed': ('execution', 'attempt', None, None, 'review_restart'),
    'input_rejected': ('step', 'electronic_backend', True, True, 'correct_and_retry_step'),
    'step_restored': ('step', 'electronic_backend', True, True, 'retry_step'),
    'step_failed': ('step', 'electronic_backend', None, None, 'stop'),
    'coupled_unverified': ('step', 'coupled', None, None, 'stop'),
    'coupled_restored': ('step', 'coupled', True, True, 'retry_step'),
    'coupled_rejected': ('step', 'coupled', True, True, 'review_targets'),
    'coupled_cleanup_failed': ('step', 'coupled', True, True, 'stop'),
    'coupled_rollback_failed': ('step', 'coupled', False, True, 'stop'),
    'coupled_release_failed': ('step', 'coupled', False, True, 'stop'),
    'restore_rejected': ('restore', 'local_holder', True, None, 'verify_snapshot'),
    'cleanup_failed': ('restore', 'local_holder', True, None, 'stop'),
    'scf_review': ('scf', 'result', None, None, 'review_scf'),
}


def _failure_info(kind):
    phase, scope, preserved, consistent, recovery = _FAILURES[kind]
    return dict(failure_class=kind, phase=phase, scope=scope, state_preserved=preserved,
                mpi_consistent=consistent, recovery=recovery, retry_authorized=False,
                researcher_confirmation_required=True)


def failure_info(error):
    """JSON guidance for the immediate failing component only.

    A restored backend cannot establish rollback of a coupled step. Never
    propagate a retry hint through exception chains or process boundaries.
    """
    return _failure_info(error._failure_kind if isinstance(error, SalmonpyError) else 'unknown')


def _step_error(error, kind):
    if isinstance(error, SalmonpyError):
        error._failure_kind = kind
    return error
