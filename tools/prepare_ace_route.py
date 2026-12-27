"""Generate a separate diagnostic copy of the coupled checkpoint module on stdout."""
from pathlib import Path
import sys


def instrument(source):
    def patch(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("unexpected checkpoint source: " + old)
        source = source.replace(old, new)

    patch("signature, *, restore=False, frames=None, protected=True, repartition=False):",
          "signature, *, diagnostic, restore=False, frames=None, protected=True, repartition=False):")
    patch("return _checkpoint(world, coupled, directory, signature, restore, frames, protected, repartition, scratch)",
          "return _checkpoint(world, coupled, directory, signature, restore, frames, protected, repartition, scratch, diagnostic)")
    patch("def _checkpoint(world, coupled, directory, signature, restore, frames, protected, repartition, scratch, *, scheduled=None):",
          "def _checkpoint(world, coupled, directory, signature, restore, frames, protected, repartition, scratch, diagnostic, *, scheduled=None):")
    patch("history=None,*,source_rank=None,", "history=None,*,diagnostic,source_rank=None,")
    patch("        current_identity=checkpoint_identity(coupled)",
          """        if restore is not True or protected is not True or repartition is not True:
            raise ValueError('ACE diagnostics require protected repartition')
        current_identity=checkpoint_identity(coupled)""")
    patch("_distributed_source(manifest, signature, world.rank)",
          "_repartition_source(manifest['signature'], signature, world.rank)")
    # The isolated diagnostic needs the original manifest bytes on every participant.
    patch("            manifest, manifest_id, shard, inventory = _distribute_manifest(world, root, repartition, signature, transport, r.context, scratch)",
          """            manifest, diagnostic_raw = _read_direct_manifest(root)
            manifest_id = hashlib.sha256(diagnostic_raw).hexdigest()
            _require_direct_index_files(manifest['files'], manifest['ranks'])
            shard = _ordered_files(manifest['files'])[world.rank::world.size]
            inventory = manifest['files'] if world.rank == 0 else None""")
    anchor = "        except Exception as exc:\n            error = str(exc) or type(exc).__name__\n        _agree_checkpoint(world, transport, error, manifest_id, summary=summary"
    patch(anchor, """            diagnostic.admit(world, manifest, diagnostic_raw, signature, electronic_shards, electronic_source_layouts)
            manifest_id = (manifest_id, diagnostic.policy)
""" + anchor)
    patch("        return _restore_protected(world,coupled,root,data,compatibility,verification,history,",
          """        with diagnostic:
            return _restore_protected(world,coupled,root,data,compatibility,verification,history,diagnostic=diagnostic,""")
    patch("            targets[point]=CheckpointTarget(participant['states'][str(point)],stage_restore=candidate.stage,",
          """            stage = candidate.stage
            if isinstance(candidate, NativeRestoreCandidate):
                stage = diagnostic.bind(world.rank, point, state, candidate, symbol)
            targets[point]=CheckpointTarget(participant['states'][str(point)],stage_restore=stage,""")
    patch("        holder=CheckpointState(field=field,states=r.states)",
          """        diagnostic.require_binding(world.rank)
        holder=CheckpointState(field=field,states=r.states)""")
    patch("    failures=world.allgather(publication_error)\n    if any(failures):",
          """    failures=world.allgather(publication_error)
    if any(failures):
        diagnostic.report['publication'] = 'unknown_or_partial'""")
    patch("    coupled.checkpoint_cleanup_errors=world.allgather(cleanup)\n    return step",
          """    coupled.checkpoint_cleanup_errors=world.allgather(cleanup)
    diagnostic.postcheck(world, r)
    return step""")
    source += """


def diagnose_ace_transfer(world, coupled, directory, diagnostic):
    signature = subcycled_signature(world, coupled, saving=False)
    return checkpoint(world, coupled, directory, signature, diagnostic=diagnostic,
                      restore=True, protected=True, repartition=True)
"""
    compile(source, "<diagnostic route>", "exec")
    return source


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "salmonpy/_coupled_checkpoint.py"
    sys.stdout.buffer.write(instrument(path.read_text(encoding="utf-8")).encode("utf-8"))
