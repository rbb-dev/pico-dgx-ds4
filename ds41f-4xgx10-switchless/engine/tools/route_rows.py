#!/usr/bin/env python3
"""Reads a DSGB10_ROUTE_DUMP file (model/impl.h RouteRec, one record a finished step, rank 0):
   u32 step, i32 R, i32 slot[MR], i32 pos[MR], i16 e[40][MR][6]
MR is the build's model::kMaxRows, 64, 96 or 128 (DSK_WIDE_ROWS), so the record's size is 8 + 488 MR bytes: 31,240 for a 64 build,
46,856 for a 96 build, 62,472 for a 128 build. The file holds no header, so MR is told by the file's size: the one of the three whose
record size divides it and whose first record has 0 < R <= MR. A file two sizes divide is refused: pass --rows.
Readers that took 64 rows as fixed
(mgllm/pico/routes_read.py, routes_rows.py, routes_check.py) import `read_records` from here.

  usage: route_rows.py FILE [--rows 64|96|128]  prints the row capacity, the records and the steps by row count
         route_rows.py --selftest
"""
import struct, sys

LAYERS, PICKS = 40, 6


def record_size(mr):
    return 8 + mr * 8 + LAYERS * mr * PICKS * 2


def find_capacity(data, rows=None):
    """MR of a dump: `rows` if given, else the capacity whose record size divides the file and whose first record is plausible."""
    cands = [rows] if rows else [64, 96, 128]
    ok = []
    for mr in cands:
        sz = record_size(mr)
        if len(data) < sz or len(data) % sz:
            continue
        step, r = struct.unpack_from('<Ii', data, 0)
        if 0 < r <= mr:
            ok.append(mr)
    if len(ok) == 1:
        return ok[0]
    raise SystemExit('route_rows: %d bytes: cannot tell the row capacity (candidates %s); pass --rows 64, 96 or 128' % (len(data), ok))


def read_records(data, rows=None):
    """Yields (step, R, slot[R], pos[R], e) with e[layer][row] = the row's six experts, for rows < R."""
    mr = find_capacity(data, rows)
    sz = record_size(mr)
    for off in range(0, len(data) - sz + 1, sz):
        step, r = struct.unpack_from('<Ii', data, off)
        if not 0 < r <= mr:
            continue
        slot = struct.unpack_from('<%di' % mr, data, off + 8)[:r]
        pos = struct.unpack_from('<%di' % mr, data, off + 8 + mr * 4)[:r]
        eo = off + 8 + mr * 8
        e = [[struct.unpack_from('<%dh' % PICKS, data, eo + ((l * mr) + k) * PICKS * 2) for k in range(r)] for l in range(LAYERS)]
        yield step, r, slot, pos, e


def selftest():
    def make(mr, rows_list):
        out = bytearray()
        for i, r in enumerate(rows_list):
            rec = bytearray(record_size(mr))
            struct.pack_into('<Ii', rec, 0, i, r)
            for k in range(mr):
                struct.pack_into('<i', rec, 8 + 4 * k, 100 * i + k)
                struct.pack_into('<i', rec, 8 + 4 * mr + 4 * k, 7000 + k)
            for l in range(LAYERS):
                for k in range(mr):
                    for j in range(PICKS):
                        struct.pack_into('<h', rec, 8 + 8 * mr + ((l * mr + k) * PICKS + j) * 2, (l + k + j) % 384)
            out += rec
        return bytes(out)
    bad = 0
    for mr, rows_list in ((64, [16, 64, 33]), (96, [80, 96, 65]), (96, [16, 17]), (128, [112, 128, 97])):
        d = make(mr, rows_list)
        got = list(read_records(d))
        ok = [g[1] for g in got] == rows_list and all(len(g[2]) == g[1] for g in got)
        ok = ok and got[0][4][3][5] == tuple((3 + 5 + j) % 384 for j in range(PICKS))
        if mr == 96 and rows_list[0] >= 65:
            ok = ok and got[1][2][95] == 100 + 95 and got[1][3][95] == 7000 + 95  # rows past 64 are read
        if mr == 128:
            ok = ok and got[1][2][127] == 100 + 127 and got[1][3][127] == 7000 + 127 and got[1][4][39][127] == tuple((39 + 127 + j) % 384 for j in range(PICKS))
        print('route_rows selftest: capacity %d, rows %s: %s' % (mr, rows_list, 'ok' if ok else 'FAIL'))
        bad += not ok
    # RED: a reader that takes 64 rows as fixed misreads a 96-row file (its size is not a multiple of a 64-row record)
    d96 = make(96, [96, 96])
    print('route_rows selftest: a 64-row reader on a 96 build file: %s' % ('divides (WRONG)' if len(d96) % record_size(64) == 0 else 'does not divide (the old readers drop it)'))
    bad += len(d96) % record_size(64) == 0
    return bad


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        sys.exit(1 if selftest() else 0)
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    data = open(sys.argv[1], 'rb').read()
    rows = int(sys.argv[sys.argv.index('--rows') + 1]) if '--rows' in sys.argv else None
    mr = find_capacity(data, rows)
    from collections import Counter
    c = Counter(r for _, r, _, _, _ in read_records(data, mr))
    print('row capacity %d, record %d bytes, %d records; steps by rows: %s' % (mr, record_size(mr), sum(c.values()), ', '.join('%d:%d' % kv for kv in sorted(c.items()))))
