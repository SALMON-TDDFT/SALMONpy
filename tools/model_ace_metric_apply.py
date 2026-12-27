"""Synthetic distributed ACE metric application. No solver or MPI imports."""
import json
import math
import struct


def layout(counts):
    if not counts or min(counts) < 0 or not sum(counts):
        raise ValueError('invalid orbital counts')
    p = len(counts)
    rows = math.isqrt(p)
    while p % rows:
        rows -= 1
    cols = p // rows
    block = min(32, max(1, sum(counts)//cols))
    owners = [r for r, count in enumerate(counts) for _ in range(count)]
    return rows, cols, block, owners


def selected_metric(peers, bands, targets, grids):
    """Production layout with already allocated Packed ACE grid buffers."""
    if (peers < 1 or bands < 1 or not targets or min(targets) < 0 or not grids
            or min(grids) < 0 or peers != len(targets)*len(grids)):
        raise ValueError('invalid metric communicator')
    rows = math.isqrt(peers)
    while peers % rows:
        rows -= 1
    cols = peers//rows
    block = min(32, max(1, bands//cols))
    blocks = (bands+block-1)//block
    paired = (peers > 1 and min(blocks, cols) <= 2 and min(blocks, rows) <= 2
              and min(grids) >= 2*bands and max(grids) <= (2**31-1)//2)
    panels = sum((t+1)//2 for t in targets) if paired else sum(targets)
    return dict(calls=2*panels, payload_bytes=4*(peers-1)*bands*sum(targets)*16,
                extra_scratch_bytes=0, eligible=paired)


def compare(counts, targets=None):
    """One spatial rank. Count collective invocations per participant, not packets."""
    rows, cols, block, owners = layout(counts)
    p, n = len(counts), len(owners)
    if targets is None:
        targets = counts
    if len(targets) != p or min(targets) < 0:
        raise ValueError('invalid target counts')
    nt = sum(targets)
    panels = sum((t+1)//2 for t in targets)
    # Group delivery selects the replica in the consumer's process column.
    # Direct delivery sends every process-column partial to the consumer.
    group_send, direct_send = [0]*p, [0]*p
    remote = 0
    for i, owner in enumerate(owners):
        row = i//block % rows
        group_send[row*cols+owner % cols] += 1
        remote += row != owner//cols
        for c in range(cols):
            direct_send[row*cols+c] += 1

    def cost(calls, words, work, peak=0):
        return dict(calls=calls, payload_bytes=16*nt*words,
                    scratch_bytes=work, peak_delivery_entries=peak)

    base = 4*n*16
    full = 4*(p-1)*n
    first = 2*(rows-1)*n
    # Conservative separate packed send/receive arrays including self slots.
    group_work = max(s+r for s, r in zip(group_send, counts))*16 + 16*p
    direct_work = max(s+cols*r for s, r in zip(direct_send, counts))*16 + 16*p
    return {
        'full': cost(2*nt, full, base),
        'pairs': cost(2*panels, full, base*(2 if any(t >= 2 for t in targets) else 1)),
        'groups': cost((2+bool(remote))*nt, first+2*(cols-1)*n+remote,
                       base+(group_work if remote else 0), max(counts) if remote else 0),
        'direct': cost(2*nt, first+(cols-1)*n+remote, base+direct_work, max(counts)*cols),
    }


def fold(parts):
    """Adjacent binary64 tree with an unpaired tail promoted unchanged."""
    while len(parts) > 1:
        parts = [parts[i]+parts[i+1] if i+1 < len(parts) else parts[i]
                 for i in range(0, len(parts), 2)]
    return parts[0]


def replay(matrix, vectors, counts, method, *, shift=False):
    """Replay both dependent products and logical transfers for one target panel."""
    rows, cols, block, owners = layout(counts)
    p, n = len(counts), len(owners)
    if method not in ('full', 'pairs', 'groups', 'direct'):
        raise ValueError('invalid method')
    if len(matrix) != n or any(len(row) != n for row in matrix):
        raise ValueError('bad matrix')
    if not vectors or any(len(v) != n for v in vectors):
        raise ValueError('bad targets')
    grouped = method in ('groups', 'direct')
    results, words, calls = [], 0, 0
    for start in range(0, len(vectors), 2 if method == 'pairs' else 1):
        panel = vectors[start:start+(2 if method == 'pairs' else 1)]
        calls += 2
        moved = False
        # Each rank owns a row-major BLACS tile. Keep local j then i order.
        inputs = [{(l, i): x for l, v in enumerate(panel) for i, x in enumerate(v)}
                  for _ in range(p)]
        for stage in (0, 1):
            partial = [[[0j]*n for _ in panel] for _ in range(p)]
            for j in range(n):
                for i in range(n):
                    rank = (i//block % rows)*cols+j//block % cols
                    for l in range(len(panel)):
                        if stage == 0:
                            partial[rank][l][j] += matrix[i][j].conjugate()*inputs[rank][l, i]
                        else:
                            partial[rank][l][i] += matrix[i][j]*inputs[rank][l, j]
            inputs = [{} for _ in range(p)]
            for i, owner in enumerate(owners):
                peers = list(range(p))
                if grouped:
                    if stage == 0:
                        peers = list(range(i//block % cols, p, cols))
                    else:
                        row = i//block % rows
                        peers = list(range(row*cols, (row+1)*cols))
                for l in range(len(panel)):
                    if stage == 1 and method == 'direct':
                        mailbox = {r: partial[r][l][i] for r in peers}
                        words += sum(r != owner for r in peers)
                        inputs[owner][l, i] = fold([mailbox[r] for r in sorted(mailbox)])
                        continue
                    parts = [partial[r][l][i] for r in peers]
                    if shift and len(panel) == 2:
                        parts = parts[1:]+parts[:1]
                    result = fold(parts)
                    words += 2*(len(peers)-1)
                    for r in peers:
                        inputs[r][l, i] = result
                    if stage == 1 and owner not in peers:
                        inputs[owner][l, i] = inputs[peers[owner % cols]][l, i]
                        moved = True
                        words += 1
        calls += moved
        results.extend([[inputs[r][l, i] for i, r in enumerate(owners)] for l in range(len(panel))])
    return results, calls, words*16

def probe(values):
    """Six ranks, 2 x 3 grid. Output 4 has its three partials on ranks 3,4,5."""
    counts = [2]*6
    a = [[0j]*12 for _ in range(12)]
    for j, x in zip((0, 4, 8), values):
        a[0][j] = complex(x, -x)
        a[4][j] = 1+0j
    targets = [[1+0j]+[0j]*11, [-1j]+[0j]*11]
    ref = replay(a, targets, counts, 'full')[0]
    exact = math.fsum(values)
    out = {}
    for key in ('full', 'pairs', 'pairs_shifted', 'groups', 'direct'):
        result = replay(a, targets, counts, key.split('_')[0], shift=key.endswith('shifted'))[0]
        changed = sum(struct.pack('dd', u.real, u.imag) != struct.pack('dd', v.real, v.imag)
                      for x, y in zip(ref, result) for u, v in zip(x, y))
        out[key] = dict(changed=changed, real=result[0][4].real,
                        abs_error=abs(result[0][4].real-exact))
    return out


if __name__ == '__main__':
    selected = {p: selected_metric(p, 512, [512//p]*p, [8192]) for p in (2, 4, 8, 64)}
    print(json.dumps(dict(selected=selected, balanced=compare([8]*64), uneven=compare([0, 3, 1, 0, 0, 7]),
                          ordinary=probe([0.1, 0.2, 0.3]),
                          reverse=probe([1., 2.0**54, -2.0**54]),
                          cancellation=probe([2.0**54, -2.0**54, 1.])), indent=2))
