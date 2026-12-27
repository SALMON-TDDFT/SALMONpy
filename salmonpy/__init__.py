"""Composable optical/electronic calculation components, in atomic units.

Import named modules for their APIs; see salmonpy.api.PUBLIC_API. Importing the
package performs no native-library loading, compilation, MPI or network work.
"""
# Python -m imports the parent package before the example module and NumPy.
from time import monotonic as _monotonic
_package_started_at = _monotonic()

from ._version import __version__
from .errors import (SalmonpyError, InputError, InputTypeError, NumericalError,
                     RuntimeFailure, SnapshotError, SCFReviewRequired)
from .ld import LorentzDrude
from .critical_point import CPTerm, CPModelConfig, CriticalPoint
from .critical_point_fit import CPFitReport, fit_critical_point

__all__ = ['__version__', 'LorentzDrude', 'CPTerm', 'CPModelConfig', 'CriticalPoint', 'CPFitReport', 'fit_critical_point', 'SalmonpyError', 'InputError',
           'InputTypeError', 'NumericalError', 'RuntimeFailure', 'SnapshotError', 'SCFReviewRequired']
