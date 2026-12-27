#!/usr/bin/env python3
"""Import explicit critical-point (CP) fit candidates into salmonpy/optical_data/catalog.json.

Usage: import_cp_candidates.py RECORD_DIR [--catalog PATH]

RECORD_DIR is the read-only comparison directory holding template_results.json,
slsqp_imweight_results.json, si_imweight_results.json and comparison.json. The catalog is
rewritten with the same formatting as before (indent=2, UTF-8, trailing newline); only each
material's 'cp_fits' list changes. Re-running is idempotent. Defaults (fits, recommended_fit)
are never touched.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

CATALOG = Path(__file__).resolve().parent.parent / 'salmonpy' / 'optical_data' / 'catalog.json'

# material id -> (candidate name, results file, selector, comparison.json label, description)
CANDIDATES = {
    'au-johnson-1972': ('drude+3cp-free-phase', 'template_results.json',
                        lambda m: [e for e in m if e['template'] == 'D+3CP free phase'],
                        'template D+3CP free phase', 'Drude + 3 CP terms, free phase'),
    'cu-johnson-1972': ('drude+3cp-free-phase', 'template_results.json',
                        lambda m: [e for e in m if e['template'] == 'D+3CP free phase'],
                        'template D+3CP free phase', 'Drude + 3 CP terms, free phase'),
    'ag-johnson-1972': ('cp8-im_rel', 'slsqp_imweight_results.json',
                        lambda m: [e for e in m if e['model'] == 'cp_slsqp_im_rel' and e['oscillators'] == 8],
                        'CP free, im_rel weight 8', '8 free CP terms (first is Drude), SLSQP, Im-relative weighting'),
    'si-aspnes-1983': ('cp6-im_rel', 'si_imweight_results.json',
                       lambda m: [e for e in m if e['model'] == 'cp_slsqp_im_rel N=6'],
                       'CP free, im_rel weight 6', '6 free CP terms, SLSQP, Im-relative weighting'),
    'tio2-siefke-2016': ('tl2-cp4', 'template_results.json',
                         lambda m: [e for e in m['poles'] if e['oscillators'] == 4],
                         'TL2 -> CP 4', 'Tauc-Lorentz (2 oscillators) approximated by 4 CP terms'),
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _parameters_sha256(parameters):
    return hashlib.sha256(json.dumps(parameters, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def build_candidate(material, directory, comparison):
    name, filename, select, label, description = CANDIDATES[material['id']]
    path = directory / filename
    record = json.loads(path.read_text(encoding='utf-8'))
    selected = select(record['materials'][material['id']])
    if len(selected) != 1:
        raise SystemExit(f"{material['id']}: expected exactly one source entry in {filename}, found {len(selected)}")
    entry = selected[0]
    rows = [r for r in comparison[material['id']] if r['candidate'] == label]
    if len(rows) != 1:
        raise SystemExit(f"{material['id']}: comparison.json label {label!r} found {len(rows)} times")
    row = rows[0]
    ranges = {json.dumps(f['parameters']['valid_frequency_range']) for f in material['fits'] if f['parameters']}
    if len(ranges) != 1:
        raise SystemExit(f"{material['id']}: ambiguous valid_frequency_range in existing fits")
    parameters = {
        'units': 'atomic_gaussian',
        'epsilon_infinity': float(entry['epsilon_infinity']),
        'terms': [{k: float(t[k]) for k in ('a', 'b', 'resonance', 'damping')} for t in entry['terms_au']],
        'valid_frequency_range': json.loads(next(iter(ranges))),
    }
    return {
        'name': name,
        'description': description,
        'units': parameters['units'],
        'epsilon_infinity': parameters['epsilon_infinity'],
        'terms': parameters['terms'],
        'valid_frequency_range': parameters['valid_frequency_range'],
        'report': {
            'parameters': row['parameters'],
            'rms': row['rms'],
            'pt': row['pt'],
            'im_rel_max': row['im_rel_max'],
            'passive': row['passive'],
            'min_imag': entry['min_im_eps_wide_1e-6_200au'],
            'rms_definition': 'relative RMS of complex epsilon, ||model-measured||/||measured|| over the fit band',
            'pt_definition': 'max |model-measured|/max(1,|measured|) over the fit band',
            'passivity_grid': 'log 1e-6..200 au',
            'warnings': ([f"optimizer status {entry['slsqp_status']} (not converged)"]
                         if entry.get('slsqp_status') not in (None, 0) else []),
        },
        'provenance': {
            'record_path': f'{directory.name}/{filename}',
            'record_entry': {k: entry[k] for k in ('template', 'model', 'oscillators', 'selected_start') if k in entry},
            'comparison_path': f'{directory.name}/comparison.json',
            'comparison_label': label,
            'script_sha256': record['script_sha256'],
            'results_sha256': _sha256(path),
            'comparison_sha256': _sha256(directory / 'comparison.json'),
        },
        'parameters_sha256': _parameters_sha256(parameters),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('record_dir', type=Path)
    ap.add_argument('--catalog', type=Path, default=CATALOG)
    args = ap.parse_args(argv)
    directory = args.record_dir.resolve()
    comparison = json.loads((directory / 'comparison.json').read_text(encoding='utf-8'))
    catalog = json.loads(args.catalog.read_text(encoding='utf-8'))
    for material in catalog['materials']:
        if material['id'] in CANDIDATES:
            material.pop('cp_fits', None)
            material['cp_fits'] = [build_candidate(material, directory, comparison)]
    args.catalog.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('imported CP candidates for', ', '.join(CANDIDATES))
    return 0


if __name__ == '__main__':
    sys.exit(main())
