"""Compare explicitly described series in saved research reports."""

import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, is_zipfile

import numpy as np

from . import session_notes as notes


def _json_key(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _reference(path, raw, label):
    return (f'[{label}]({path.as_uri()})  \n元ファイル　{path}  \n'
            f'サイズ　{len(raw)} bytes  \nSHA256　`{hashlib.sha256(raw).hexdigest()}`')


def _verified_bytes(path, digest, size=None):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest or (size is not None and len(raw) != size):
        raise ValueError(f'SHA256 or size mismatch: {path}')
    return raw


def _series(report_path, report, kind):
    conditions = report['recorded_conditions']
    results = report.get('results')
    declaration = conditions.get('session_series', {})
    spec = declaration.get(kind) if isinstance(declaration, dict) else None
    if not isinstance(spec, dict):
        raise ValueError(f'missing /recorded_conditions/session_series/{kind}')
    fields = ('axis', 'value', 'axis_quantity', 'axis_reference', 'quantity', 'component')
    for field in fields:
        if not isinstance(spec.get(field), str) or not spec[field].strip():
            raise ValueError(f'missing series {field}')
    arrays = results.get('arrays', {}) if isinstance(results, dict) else {}
    if not isinstance(arrays, dict):
        raise ValueError('missing results array mapping')
    axis, value = arrays.get(spec['axis']), arrays.get(spec['value'])
    for item in (axis, value):
        if (not isinstance(item, dict) or any(
                not isinstance(item.get(key), str) or not item[key].strip()
                for key in ('unit', 'artifact', 'array'))):
            raise ValueError('missing array name, artifact or unit')
    window = spec.get('analysis_window')
    if not isinstance(window, dict) or any(
            type(window.get(key)) not in (int, float) or not math.isfinite(window[key])
            for key in ('start', 'end')):
        raise ValueError('missing finite analysis window bounds')
    if (window['start'] >= window['end'] or not isinstance(window.get('unit'), str)
            or not window['unit'].strip() or not isinstance(window.get('reference'), str)
            or not window['reference'].strip()):
        raise ValueError('invalid analysis window bounds, unit or reference')
    processing = spec.get('processing')
    if kind == 'spectrum' and (not isinstance(processing, dict) or any(
            not isinstance(processing.get(key), str) or not processing[key].strip()
            for key in ('transform', 'window_function', 'normalization'))):
        raise ValueError('missing spectrum transform, window function or normalization')
    recorded = report.get('evidence_record')
    if not isinstance(recorded, str) or not recorded:
        raise ValueError('missing evidence record path')
    evidence_path = (report_path.parent / recorded).expanduser().resolve(strict=True)
    evidence_raw = _verified_bytes(evidence_path, report.get('manifest_sha256'))
    evidence = notes._read_comparison_json(evidence_path, evidence_raw)
    if (not isinstance(evidence, dict) or evidence.get('schema') != 'salmonpy.research-record/1'
            or _json_key(evidence.get('results')) != _json_key(results)
            or _json_key(evidence.get('conditions')) != _json_key(conditions)):
        raise ValueError('report series metadata differs from evidence record')
    artifacts = evidence.get('artifacts')
    if not isinstance(artifacts, dict):
        raise ValueError('missing evidence artifact mapping')
    references = [_reference(evidence_path, evidence_raw, '研究記録')]
    payloads = {}
    series = []
    for item in (axis, value):
        name = item['artifact']
        if name not in payloads:
            entry = artifacts.get(name)
            if (not isinstance(entry, dict) or not isinstance(entry.get('path'), str)
                    or type(entry.get('size_bytes')) is not int):
                raise ValueError(f'missing evidence artifact {name}')
            source = (evidence_path.parent / entry['path']).resolve(strict=True)
            raw = _verified_bytes(source, entry.get('sha256'), entry['size_bytes'])
            if source.suffix.lower() != '.npz' or not is_zipfile(BytesIO(raw)):
                raise ValueError(f'expected an NPZ data artifact: {source}')
            payloads[name] = raw
            references.append(_reference(source, raw, f'元データ {len(payloads)}'))
        with np.load(BytesIO(payloads[name]), allow_pickle=False) as archive:
            if item['array'] not in archive:
                raise ValueError(f"missing NPZ array {item['array']}")
            array = archive[item['array']]
        if (array.ndim != 1 or len(array) < 2 or array.dtype.kind not in 'fiu'
                or not np.all(np.isfinite(array))):
            raise ValueError(f"expected a finite real vector: {item['array']}")
        # Comparisons and plotted differences use float64. Reject lossy conversion.
        with np.errstate(over='ignore', invalid='ignore'):
            converted = array.astype(np.float64)
            exact = np.array_equal(converted.astype(array.dtype), array)
        if not np.all(np.isfinite(converted)) or not exact:
            raise ValueError(f"array cannot be represented exactly in float64: {item['array']}")
        series.append(converted)
    x, y = series
    if x.shape != y.shape or not np.all(x[1:] > x[:-1]):
        raise ValueError('axis and values must have equal lengths and a strictly increasing axis')
    metadata = {field: spec[field] for field in fields[2:]}
    metadata.update(axis_unit=axis['unit'], value_unit=value['unit'],
                    analysis_window=window, processing=processing)
    source_fields = {'axis': axis, 'value': value}
    return x, y, metadata, source_fields, references


def _plot(folder, kind, axis, before, after, delta, metadata):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    for name in ('overlay', 'difference'):
        figure = Figure(figsize=(7, 4), layout='constrained')
        FigureCanvasAgg(figure)
        plot = figure.subplots()
        plot.set_xlabel(f"{metadata['axis_quantity']} [{metadata['axis_unit']}]")
        ordinate = f"{metadata['quantity']} ({metadata['component']}) [{metadata['value_unit']}]"
        if name == 'overlay':
            plot.plot(axis, before, label='A')
            plot.plot(axis, after, label='B')
            plot.legend()
            plot.set_ylabel(ordinate)
        else:
            plot.plot(axis, delta)
            plot.axhline(0, color='0.5', linewidth=0.7)
            plot.set_ylabel(f'B − A · {ordinate}')
        target = folder / f'{kind}-{name}.png'
        figure.savefig(target, dpi=150)
        yield name, target


def append_series_comparison(note, before_path, after_path):
    """Append compatible figures and explicit reasons for omissions."""
    paths = [Path(p).expanduser().resolve(strict=True) for p in (before_path, after_path)]
    sources = [notes._comparison_source(path, label) for path, label in
               zip(paths, ('A  比較元の研究報告', 'B  比較先の研究報告'))]
    blocks = ['### 研究報告', *(reference for _, reference in sources)]
    success = 0
    with TemporaryDirectory() as folder:
        for kind in ('current', 'spectrum'):
            blocks.append(f'### {kind}')
            loaded = []
            for label, path, (report, _) in zip(('A', 'B'), paths, sources):
                try:
                    item = _series(path, report, kind)
                except (ValueError, OSError, BadZipFile, EOFError, OverflowError) as exc:
                    blocks.append(f'比較不可（{label}）　{notes._line(str(exc))}')
                    continue
                loaded.append(item)
                _, _, metadata, source_fields, references = item
                raw = json.dumps({'metadata': metadata, 'source_arrays': source_fields},
                                 ensure_ascii=False, indent=2)
                blocks.extend((f'解析条件・配列参照 {label}',
                               '\n'.join('    ' + line for line in raw.splitlines()), *references))
            if len(loaded) != 2:
                continue
            x, a, metadata, _, _ = loaded[0]
            x_after, b, after_metadata, _, _ = loaded[1]
            differences = [key for key in metadata
                           if _json_key(metadata[key]) != _json_key(after_metadata[key])]
            if differences:
                blocks.append('比較不可　解析条件が不一致 ' + ', '.join(differences))
                continue
            if not np.array_equal(x, x_after):
                blocks.append('比較不可　軸の標本点が不一致')
                continue
            with np.errstate(over='ignore', invalid='ignore'):
                delta = b - a
            if not np.all(np.isfinite(delta)):
                blocks.append('比較不可　差分を有限のfloat64で表現できない')
                continue
            try:
                figures = list(_plot(Path(folder), kind, x, a, b, delta, metadata))
            except ImportError:
                blocks.append('作図不可　Matplotlibが利用できない')
                continue
            except (OSError, ValueError) as exc:
                blocks.append(f'作図不可　{notes._line(str(exc))}')
                continue
            blocks.extend(notes.artifact_entry(note, target, caption=f'{kind} {name}',
                                              figure=True, generated=True)
                          for name, target in figures)
            success += 1
    body = '\n\n'.join(blocks)
    notes.append(note, 'result', '保存済み電流波形・スペクトルの比較', body,
                 basis='SHA256照合済みの研究記録と元データ')
    return body, success
