"""Identity envelope for the mixed fixture; not a backend/initial-state factory."""
from salmonpy.config import _identifier
from salmonpy.errors import InputError
from salmonpy.point_runs import _identity


from salmonpy._coupled_checkpoint import digest_record


def sample_records(run_id,signature,points,bindings,*,constitutive,cell_ids,assembly=None,constitutive_records=None):
    """Explicit fixture model/input fingerprints, excluding output paths/budgets.

    General hosts supply their own material records through ResponseSession.
    These generated labels are sample defaults, not chemical identity claims.
    """
    _identifier(run_id,'run_id')
    labels=(dict(assembly.point_labels()) if assembly is not None
            else {p:'point-'+str(p) for p in points})
    assets=signature.get('assets',{})
    entries=[]
    for point in points:
        binding=bindings[point]
        if binding.material_record is not None:
            record=_identity(dict(binding.material_record))
        else:
            mid=binding.key
            if mid=='sbe-point':
                definition={'kind':mid,'model':signature['sbe_model'],'contract':'builtin endpoint charge/1'}
                initial={'material':definition,'preparation':'builtin ground occupation/1'}
                initial_id=mid+':ground'
            else:
                point_assets=(signature.get('hse_assets',assets) if mid=='hse-point' else
                    signature.get('standard_material_inputs',{}).get(mid,{}).get('assets',assets))
                point_inputs={n:sha for n,sha in point_assets.items() if not n.startswith('data_for_restart/') and not n.endswith('.json')}
                definition={'kind':mid,'inputs':point_inputs,
                    'engine':signature.get('fast_hse_backend') if mid=='hse-point' else signature['library']}
                initial={'assets':point_assets}
                initial_id=mid+':gs'
            record={'material_id':mid,'definition_digest':digest_record(definition),
                    'initial_state_id':initial_id,'initial_state_digest':digest_record(initial)}
        entries.append({'point_id':labels[point],**record})
    point_record={'schema':'salmonpy.point-run/1','run_id':run_id,'points':entries}
    materials={mid:{'material_id':mid,'definition_digest':digest_record(parameters),
                    'initial_state_id':mid+':zero','initial_state_digest':digest_record({'P':0,'J':0,'E':0})}
               for mid,parameters in constitutive.items()}
    for mid,record in (constitutive_records or {}).items():
        if record is not None:
            checked=_identity(dict(record))
            if checked['material_id']!=mid:
                raise InputError('constitutive material ID differs from configured ID')
            materials[mid]=checked
    return point_record,labels,{'materials':materials,'cell_ids':dict(cell_ids)}
