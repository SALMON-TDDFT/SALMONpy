"""Saved-current spectrum overlays using the existing compiled FFT interface."""
import math
import numpy as np
from .errors import InputError


def spectrum_options(window, time_range, frequency_range):
    if window not in ('none', 'hann'):
        raise InputError('spectrum_window must be none or hann')
    ranges = []
    for value in (time_range, frequency_range):
        if value is None:
            ranges.append(None)
            continue
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(isinstance(item, bool) for item in value)):
            raise InputError('spectrum ranges require two finite ordered nonnegative values')
        try:
            bounds = list(map(float, value))
        except (TypeError, ValueError, OverflowError) as error:
            raise InputError('spectrum bounds must be finite numbers') from error
        if not all(math.isfinite(item) for item in bounds) or not 0 <= bounds[0] < bounds[1]:
            raise InputError('spectrum ranges require two finite ordered nonnegative values')
        ranges.append(bounds)
    return window, ranges[0], ranges[1]


def write_k_spectra(traces, output, window, time_range, frequency_range, *, material_id=None):
    from .analysis import spectrum
    usable = [(label, dt, np.asarray(current, dtype=float))
              for label, dt, current, norms, reference in traces
              if dt is not None and current is not None]
    if not usable:
        raise InputError('no complete current trace for spectra')
    dt = float(usable[0][1])
    count = len(usable[0][2])
    if not math.isfinite(dt) or dt <= 0 or count < 3:
        raise InputError('spectra need at least three samples and a finite positive dt')
    for label, other_dt, current in usable:
        if (not math.isclose(float(other_dt), dt, rel_tol=1e-12, abs_tol=0.)
                or current.shape != (count, 3)):
            raise InputError('k spectra require identical time grids; no resampling or implicit truncation')
    times = np.arange(count)*dt
    selected = np.ones(count, dtype=bool)
    if time_range is not None:
        if time_range[0] < times[0] or time_range[1] > times[-1]:
            raise InputError('requested spectrum time range is outside the saved traces')
        selected = (times >= time_range[0]) & (times <= time_range[1])
    times = times[selected]
    if len(times) < 3:
        raise InputError('spectrum time range contains fewer than three samples')
    transforms = []
    labels = []
    for label, unused_dt, current in usable:
        transformed = spectrum(times, current[selected], window=window,
                               time_unit='atomic_time', value_unit='current_a.u.')
        transforms.append(transformed.values)
        labels.append(label)
    omega = transformed.omega
    frequency_mask = np.ones(len(omega), dtype=bool)
    if frequency_range is not None:
        frequency_mask = (omega >= frequency_range[0]) & (omega <= frequency_range[1])
    if not np.any(frequency_mask):
        raise InputError('requested spectrum frequency range contains no sampled frequencies')
    omega = omega[frequency_mask]
    values = np.stack(transforms)[:, frequency_mask, :]
    np.savez_compressed(output/'current-spectra.npz', omega_au=omega, spectra=values,
                        labels=np.asarray(labels))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(13, 10))
    FigureCanvasAgg(figure)
    try:
        axes = figure.subplots(3, 2, sharex=True)
        amplitudes = np.abs(values)
        for component, name in enumerate('xyz'):
            for index, label in enumerate(labels):
                amplitude = amplitudes[index, :, component]
                axes[component, 0].plot(omega, amplitude, label=label)
                positive = amplitude > 0
                if np.any(positive):
                    axes[component, 1].plot(omega[positive], amplitude[positive], label=label)
            if axes[component, 1].lines:
                axes[component, 1].set_yscale('log')
            else:
                axes[component, 1].text(.5, .5, 'No positive amplitude', transform=axes[component, 1].transAxes, ha='center')
            for column in range(2):
                axes[component, column].set_ylabel('|j_' + name + '(omega)| (current a.u. x atomic time)')
                axes[component, column].grid(alpha=.25)
                if axes[component, column].lines:
                    axes[component, column].legend(fontsize='small')
        axes[0, 0].set_title('Current spectra: linear amplitude')
        axes[0, 1].set_title('Same spectra: logarithmic amplitude')
        for axis in axes[-1]:
            axis.set_xlabel('Angular frequency (a.u.)')
        figure.suptitle('Current spectra: '+str(material_id or 'unspecified material')+' | window='+window)
        figure.tight_layout()
        figure.savefig(output/'current-spectra.png', dpi=150)
    finally:
        figure.clear()
    return {
        'status': 'saved',
        'window': window,
        'requested_time_range_au': time_range,
        'actual_time_range_au': [float(times[0]), float(times[-1])],
        'requested_frequency_range_au': frequency_range,
        'samples': len(times),
        'frequency_samples': len(omega),
        'actual_frequency_range_au': [float(omega[0]), float(omega[-1])],
        'current_convention': 'as stored; no sign conversion',
        'labels': labels,
        'normalization': 'dt * sum; exp(+i omega t); no per-curve normalization',
        'observable': 'current signal spectrum, not dielectric function or conductivity',
        'background_subtracted': False,
        'numerical_backend': 'salmonpy.analysis.spectrum / compiled NumPy FFT',
    }
