#!/usr/bin/env python3
"""Synthetic input-format, prefix, vector-page and checkpoint contracts."""
import argparse
import array
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def write_fixture(root, dim, count=512):
    """Use the same rows and attributes for both encodings and every prefix."""
    root.mkdir()
    rows = [array.array('f', (math.sin(i * .17 + j * .013) + (i % 7) * .1
                             for j in range(dim))).tobytes() for i in range(count)]
    (root / 'base.bin').write_bytes(struct.pack('<II', count, dim) + b''.join(rows))
    (root / 'base.fvecs').write_bytes(
        b''.join(struct.pack('<I', dim) + row for row in rows))
    (root / 'attr').write_bytes(struct.pack('<' + 'i' * count, *reversed(range(count))))
    return rows


def invoke(args, log, timeout):
    result = subprocess.run(list(map(str, args)), capture_output=True, text=True, timeout=timeout)
    log.write_text(result.stdout + result.stderr)
    return result


def common_args(binary, fixture, page):
    return [binary, '--baseatt', fixture / 'attr', '--m', 32, '--efc', 64,
            '--o', 4, '--wp', 6, '--win_anchor', 'top', '--node_page_bytes', page,
            '--threads', 2, '--build_mem_gb', 1, '--resident_builder', 'left_stream',
            '--resident_batch', 16, '--wow_efc', 64, '--wow_thresh', 256,
            '--cluster_builder', 'wow', '--cluster_partition', 'vamana',
            '--cluster_K', 2, '--cluster_wow_efc', 64]


def check_vectors(out, rows, dim, page, count):
    meta = (out / 'meta').read_bytes()
    header = struct.unpack_from('<11Q', meta)
    assert (header[0], header[1], header[2], header[6], header[9]) == (count, dim, 6, count, page), header
    pos = 88 + header[10] * 8
    labels = struct.unpack_from('<' + 'Q' * count, meta, pos)
    pos += count * 12
    order = struct.unpack_from('<' + 'I' * count, meta, pos)
    graph = (out / 'graph').read_bytes()
    vectors = (out / 'graph.buildvecs').read_bytes()
    assert len(graph) == 8192 + count * page and len(vectors) == count * page
    for rank, node in enumerate(order):
        expected = rows[labels[node]]
        offset = 8192 + rank * page + 7 * (2 * 32 + 1) * 4
        assert graph[offset:offset + dim * 4] == expected
        assert vectors[rank * page:rank * page + dim * 4] == expected


def run(binary, root):
    cases = []
    for dim, page, encodings in [(1536, 8192, [('fvecs', 512), ('bin', 512), ('bin', 128)]),
                                  (3200, 16384, [('fvecs', 512)])]:
        fixture = root / str(dim)
        rows = write_fixture(fixture, dim)
        common = common_args(binary, fixture, page)
        for fmt, count in encodings:
            out = fixture / (fmt + str(count))
            out.mkdir()
            # The large-page case also exercises default fvecs/full-input selection.
            input_options = [] if dim == 3200 else ['--basevec_format', fmt, '--n_limit', count]
            args = list(map(str, [*common, '--basevec', fixture / ('base.' + fmt),
                                 *input_options,
                                 '--graph_file', out / 'graph', '--meta_file', out / 'meta',
                                 '--checkpoint_meta', out / 'checkpoint']))
            report = invoke(args + ['--build_mem_report'], out / 'report.log', 60)
            assert report.returncode == 0 and not (out / 'graph').exists(), report.stderr
            assert ('gather window %.2f MB/thread' % (page * 256 / 1048576)) in report.stderr
            build = invoke(args, out / 'build.log', 180)
            assert build.returncode == 0, build.stderr[-3000:]
            check_vectors(out, rows, dim, page, count)

            # A completed checkpoint must retain the derived vector-page layout.
            before = (out / 'graph').read_bytes()
            resume = invoke(args + ['--resume'], out / 'resume.log', 120)
            assert resume.returncode == 0, resume.stderr[-3000:]
            assert (out / 'graph').read_bytes() == before

            bad = list(args)
            bad[bad.index('--node_page_bytes') + 1] = '12288'
            bad[bad.index('--graph_file') + 1] = str(out / 'bad12')
            bad[bad.index('--meta_file') + 1] = str(out / 'bad12meta')
            rejected = invoke(bad, out / 'invalid_page.log', 30)
            assert rejected.returncode != 0 and not (out / 'bad12').exists()
            cases.append(dict(format=fmt, dim=dim, page_bytes=page, wp=6, vectors=count,
                              all_vectors_equal=True, resume_equal=True))

        if dim == 1536:
            malformed = [('truncated', struct.pack('<II', 512, dim) + rows[0]),
                         ('zero_n', struct.pack('<II', 0, dim)),
                         ('zero_dim', struct.pack('<II', 512, 0)),
                         ('short_header', b'1234'),
                         ('trailing', struct.pack('<II', 1, dim) + rows[0] + b'x')]
            for name, data in malformed:
                (fixture / name).write_bytes(data)
                args = [*common, '--basevec', fixture / name, '--basevec_format', 'bin',
                        '--graph_file', fixture / 'invalid_graph',
                        '--meta_file', fixture / 'invalid_meta', '--build_mem_report']
                rejected = invoke(args, fixture / (name + '.log'), 30)
                assert rejected.returncode != 0 and not (fixture / 'invalid_graph').exists(), name
    (root / 'summary.json').write_text(json.dumps(dict(status='passed', cases=cases, malformed=5), indent=2))
    print('INPUT_GEOMETRY_CLI_PASS', json.dumps(cases), 'malformed=5')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output:
        args.output.mkdir()
        run(args.binary.resolve(), args.output.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix='input_geometry_', dir=os.getcwd()) as directory:
            run(args.binary.resolve(), Path(directory))
