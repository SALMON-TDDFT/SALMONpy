"""Inspect the bundled optical catalog and load a stored response offline."""
import argparse
import json

from salmonpy.optical_materials import (
    OpticalFrequencyTensorMaterial,
    list_materials,
    load_material,
)


def usage(row):
    """Show the entry points without loading coefficients or a native library."""
    entry_usage = row.get('usage', {})
    fdtd = entry_usage.get('fdtd', {})
    if 'fdtd_cp_fit' in row:
        fdtd_loader = 'material.fdtd_cp_model(axis)'
        fdtd_route = 'coordinate_grid_scalar_cp'
    elif fdtd.get('route') == 'sellmeier_tensor_ld':
        fdtd_loader = 'material.fdtd_ld_model(optic_axis=...)'
        fdtd_route = fdtd['route']
    else:
        fdtd_route = fdtd.get('route')
        fdtd_loader = 'material.model()' if fdtd_route else None
    bands = entry_usage.get('calibration_wavelength_nm')
    if bands is None and 'calibration_um' in row:
        bands = [round(1000 * value, 9) for value in row['calibration_um']]
    return {
        'material_id': row['id'],
        'frequency_loader': 'material.model()',
        'permittivity_api': 'permittivity_tensor(omega)' if 'tensor_fit' in row else 'permittivity(omega)',
        'fit_wavelength_nm': bands,
        'fdtd_loader': fdtd_loader,
        'fdtd_route': fdtd_route,
        'fdtd_verified_wavelength_nm': fdtd.get('validated_wavelength_nm'),
    }


def main():
    from salmonpy.config import _configure_cli_streams

    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--material', help='catalog material ID')
    parser.add_argument('--poles', type=int, help='load an explicitly selected LD order')
    parser.add_argument('--usage', action='store_true', help='show guidance without loading a model')
    args = parser.parse_args()
    if args.poles is not None and (args.material is None or args.usage):
        parser.error('--poles requires --material and model loading')
    rows = list_materials()
    if args.material is None:
        if args.usage:
            print(json.dumps([usage(row) for row in rows], indent=2, ensure_ascii=False))
        else:
            for row in rows:
                info = usage(row)
                print(row['id'], info['fit_wavelength_nm'], info['fdtd_route'] or 'frequency-domain only')
        return

    row = next((row for row in rows if row['id'] == args.material), None)
    if row is None:
        parser.error(f'unknown optical material: {args.material}')
    info = usage(row)
    if args.usage:
        print(json.dumps({'usage': info, 'metadata': row}, indent=2, ensure_ascii=False))
        return
    data = load_material(args.material)
    if isinstance(data, OpticalFrequencyTensorMaterial):
        if args.poles is not None:
            parser.error('--poles selects an LD model; use model() for this frequency-domain entry')
        _, report = data.model()
    else:
        _, report = data.model(poles=args.poles)
    print(json.dumps({'usage': info, 'metadata': data.metadata, 'fit_report': report},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
