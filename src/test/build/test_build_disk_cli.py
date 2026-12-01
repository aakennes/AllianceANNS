#!/usr/bin/env python3
"""Small Linux/64-bit disk-build contract suite; no external datasets required.

--output retains commands/logs/artifacts for before/after comparison. Without it,
CTest uses a unique temporary directory on the build filesystem (O_DIRECT).
Report mode must not create or modify any output, including when it fails.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shlex
import shutil
import struct
import subprocess
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_vecs(path, rows, kind='f'):
    with path.open('wb') as f:
        for row in rows:
            f.write(struct.pack('<i' + kind * len(row), len(row), *row))


def inspect_artifacts(graph, meta, vectors, count, empty=False):
    """Independent check of the existing int/float, 64-bit metadata/record ABI."""
    data = meta.read_bytes()
    fields = struct.unpack_from('<10Q', data)
    capacity, dim, wp, order, degree, efc, n, last_layer, record, page = fields
    assert n == count and capacity == count and dim == 128, fields
    assert record == (wp + 1) * (degree * 8 + 4) + dim * 4
    offset = 80

    def take(fmt):
        nonlocal offset
        value = struct.unpack_from('<' + fmt, data, offset)
        offset += struct.calcsize('<' + fmt)
        return value

    ladder = take('Q' * take('Q')[0])
    labels, atts, sorted_ids, positions = take('Q'*n), take('i'*n), take('I'*n), take('I'*n)
    assert sorted(labels) == list(range(n)) and sorted(sorted_ids) == list(range(n))
    assert [positions[i] for i in sorted_ids] == list(range(n))
    assert [atts[i] for i in sorted_ids] == sorted(atts)
    quantized = take('?')[0]
    if quantized:
        padded, code_bytes, centroids = take('QQQ')
        offset += padded * centroids * 4 + n + n * code_bytes + n * 16
    path_begin = offset
    path_size = take('Q')[0]
    raw_path = Path(data[offset:offset+path_size].decode())
    offset += path_size
    tail_begin=offset
    completed, anchor = take('QB')
    id_only_start = wp + 1
    left_stream = left_complete = False
    left_max = left_batch = 0
    left_extension_offset = None
    while offset < len(data):
        extension_offset = offset
        marker = take('I')[0]
        if marker == 0x31444945:
            id_only_start = take('Q')[0]
            assert id_only_start <= wp
        elif marker == 0x3157534c:
            assert not left_stream
            left_extension_offset = extension_offset
            left_max, left_batch, left_complete = take('QQ?')
            left_stream = True
            assert left_max <= wp and left_batch > 0
        else:
            raise AssertionError(('unknown metadata extension', marker))
    assert offset == len(data), (offset, len(data))
    normalized_meta = data[:path_begin] + data[tail_begin:]
    graph_data = graph.read_bytes()
    assert len(graph_data) == 8192 + n * page
    edge_totals = [0] * (wp + 1)
    duplicate_by_layer = [0] * (wp + 1)
    self_by_layer = [0] * (wp + 1)
    duplicate_edges = self_edges = 0
    semantic = bytearray()
    raw_expected = bytearray()
    for rank, node in enumerate(sorted_ids):
        start = 8192 + rank * page
        payload = graph_data[start:start+record]
        semantic.extend(payload)
        raw = struct.pack('<128f', *vectors[labels[node]])
        assert payload[-dim*4:] == raw, ('vector', node)
        raw_expected.extend(raw)
        for layer in range(wp+1):
            pos = (wp-layer) * (degree*8+4)
            ids = struct.unpack_from('<'+'I'*(degree+1), payload, pos)
            size = ids[-1]
            assert size <= degree and all(i < n for i in ids[:size]), (node, layer, ids)
            # Count duplicate and self edges per layer for the graph comparison.
            duplicate_by_layer[layer] += size - len(set(ids[:size]))
            self_by_layer[layer] += ids[:size].count(node)
            duplicate_edges += size - len(set(ids[:size]))
            self_edges += ids[:size].count(node)
            edge_totals[layer] += size
    assert raw_path.read_bytes() == raw_expected
    assert all(x == 0 for x in edge_totals) if empty else all(x > 0 for x in edge_totals)
    return dict(fields=fields, ladder=ladder, completed=completed, anchor=anchor,
                completed_offset=tail_begin, id_only_start_layer=id_only_start,
                left_stream=left_stream, left_stream_complete=left_complete,
                left_stream_max=left_max, left_stream_batch=left_batch,
                left_extension_offset=left_extension_offset,
                quantized=quantized, edges=edge_totals, duplicate_by_layer=duplicate_by_layer, self_by_layer=self_by_layer, duplicate_edges=duplicate_edges,
                self_edges=self_edges, graph_sha=digest(semantic),
                meta_sha=digest(normalized_meta), raw_sha=digest(raw_expected))



def suite(binary, output):
    output.mkdir(parents=True, exist_ok=True)
    assert not (output/'results.json').exists(), 'Do not overwrite prior evidence'
    vectors = [[math.sin(i*0.31+j*0.73)*0.2 + (i % 4)*0.1 for j in range(128)] for i in range(256)]
    write_vecs(output/'base.fvecs', vectors)
    write_vecs(output/'centroids.fvecs', vectors[:4])
    write_vecs(output/'cids.ivecs', [[i % 4] for i in range(256)], 'i')
    write_vecs(output/'memberships.ivecs', [[i % 4, (i + 1) % 4] for i in range(256)], 'i')
    write_vecs(output/'short.ivecs', [[0]], 'i')
    write_vecs(output/'bad_dim.fvecs', [[1.0]*8])
    # Attributes are headerless native int32, despite the .ibin suffix.
    (output/'attrs.ibin').write_bytes(struct.pack('<256i', *reversed(range(256))))
    (output/'prefix_attrs.ibin').write_bytes(struct.pack('<96i', *reversed(range(96))))
    results = {}

    def run(name, args, expected=0, contains=()):
        argv = [str(binary)] + list(map(str, args))
        (output/(name+'.command')).write_text(' '.join(shlex.quote(x) for x in argv)+'\n')
        proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              universal_newlines=True, timeout=180)
        (output/(name+'.log')).write_text(proc.stdout)
        assert (proc.returncode == 0) == (expected == 0), (name, proc.returncode, proc.stdout[-2000:])
        for token in contains:
            assert token in proc.stdout, (name, token, proc.stdout[-2000:])
        results[name] = dict(returncode=proc.returncode, required_messages=list(contains))
        print('PASS', name, flush=True)
        return proc.stdout

    common = ['--cluster_builder', 'wow', '--cluster_partition', 'vamana', '--basevec', output/'base.fvecs', '--m', 8, '--efc', 24, '--o', 2,
              '--wp', 3, '--enum_thresh', 32, '--wow_thresh', 64, '--wow_efc', 24,
              '--threads', 1, '--cluster_K', 4, '--cluster_wow_efc', 24]
    external = ['--cluster_centroids', output/'centroids.fvecs', '--cluster_cids', output/'memberships.ivecs']
    search = ['--centroids', output/'centroids.fvecs', '--cids', output/'cids.ivecs', '--rabitq_bits', 3]

    def paths(name):
        folder = output/name
        folder.mkdir()
        return folder, ['--graph_file', folder/'graph', '--meta_file', folder/'meta',
                        '--checkpoint_meta', folder/'checkpoint']

    # Report and execution must share the same attribute-count gate. Invalid
    # inputs must not create artifacts or truncate an existing graph, including
    # when the file is int32-aligned but shorter than the selected vector count.
    for name, payload in [
        ('empty', b''),
        ('short', struct.pack('<255i', *range(255))),
        ('unaligned', b'123'),
        ('trailing_byte', (output/'attrs.ibin').read_bytes() + b'x'),
    ]:
        attribute_path = output/('invalid_attrs_' + name)
        attribute_path.write_bytes(payload)
        for mode, flags in [('execute', []), ('report', ['--build_mem_report'])]:
            for existing in (False, True):
                case = 'attrs_%s_%s_%s' % (name, mode, 'existing' if existing else 'new')
                folder, io = paths(case)
                if existing:
                    (folder/'graph').write_bytes(b'preserve graph on attribute rejection')
                saved = {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                         for p in folder.iterdir()}
                run(case, common+io+['--baseatt', attribute_path]+flags,
                    expected=1, contains=['Invalid or short baseatt file'])
                assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                        for p in folder.iterdir()} == saved, case

    for name, extra in [
        ('wow_default_l2', external + ['--cluster_builder', 'wow', '--baseatt', output/'attrs.ibin']),
        ('wow_default_ip', external + ['--cluster_builder', 'wow', '--space', 'ip', '--threads', 4]),
        ('cluster_l2', external + ['--baseatt', output/'attrs.ibin', '--build_mem_gb', 1]),
        ('cluster_ip', external + ['--space', 'ip', '--threads', 2]),
        ('quantized_independent', search + ['--wow_passes', 1]),
        ('separate_cluster', search + external + ['--cluster_K', 9]),
        ('resident_only', ['--wow_thresh', 256]),
        ('top', external + ['--win_anchor', 'top', '--wp', 2, '--wow_thresh', 128]),
        ('limited', ['--n_limit', 96, '--wow_thresh', 256, '--node_page_bytes', 8192]),
        ('limited_attrs_exact', ['--n_limit', 96, '--wow_thresh', 256,
                                 '--baseatt', output/'prefix_attrs.ibin']),
        ('limited_attrs_extra', ['--n_limit', 96, '--wow_thresh', 256,
                                 '--baseatt', output/'attrs.ibin']),
        ('serial_attributes', ['--baseatt', 'serial', '--wow_thresh', 256]),
        ('explicit_wp0', ['--wp', 0]),
    ]:
        folder, io = paths(name)
        args = common + io + extra
        if name == 'limited':
            args += ['--vec_file', folder/'custom_vectors']
        if name.startswith('limited_attrs'):
            run(name+'_report', args+['--build_mem_report'], contains=['Build RAM (base'])
            assert not list(folder.iterdir()), 'attribute prefix report created artifacts'
        tokens = ['[LeftStream]', 'Build(disk) done.']
        if name not in ('explicit_wp0', 'resident_only', 'serial_attributes') and not name.startswith('limited'):
            tokens += ['[Phase2]', 'Phase2 (cluster) done']
        log = run(name, args, contains=tokens)
        count = 96 if name.startswith('limited') else 256
        results[name]['artifact'] = inspect_artifacts(folder/'graph', folder/'meta', vectors, count)
        assert results[name]['artifact']['left_stream']
        assert results[name]['artifact']['left_stream_complete']
        assert results[name]['artifact']['id_only_start_layer'] == 0
        if name.startswith('wow_default'):
            assert sum(results[name]['artifact']['duplicate_by_layer'][2:]) == 0
            assert sum(results[name]['artifact']['self_by_layer'][2:]) == 0
        if name == 'cluster_l2':
            before = (folder/'graph').read_bytes()
            resume_args = common + io + extra + ['--resume', '--basevec', output/'missing']
            run('resume_complete', resume_args, contains=['Resumed:', 'starting at layer 4'])
            assert (folder/'graph').read_bytes() == before
            results['resume_complete']['artifact'] = inspect_artifacts(folder/'graph', folder/'meta', vectors, count)
            run('resume_anchor_mismatch', resume_args+['--win_anchor','top'], expected=1,
                contains=['disagrees with the checkpoint'])
            assert (folder/'graph').read_bytes() == before
            run('resume_report', resume_args+['--build_mem_report'], contains=['Resumed:', 'Build RAM (base'])
            assert (folder/'graph').read_bytes() == before
            saved = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir() if p.is_file()}
            # No write permission is needed, even on the graph used for resume.
            (folder/'graph').chmod(0o444)
            run('resume_report_readonly', resume_args+['--build_mem_report'], contains=['Build RAM (base'])
            for p, (data, modified) in saved.items():
                assert p.read_bytes() == data and p.stat().st_mtime_ns == modified, p
            (folder/'graph').chmod(0o644)

    # Reopen an upper-phase checkpoint at the completed resident boundary. This
    # deterministic fixture avoids depending on allocator/RSS noise to interrupt
    # a tiny build; the dedicated checkpoint suite covers fault publication.
    source = output/'cluster_l2'
    proof = results['cluster_l2']['artifact']
    assert proof['left_stream_max'] == 1
    folder, io = paths('phase_resume')
    shutil.copyfile(source/'graph', folder/'graph')
    shutil.copyfile(source/'graph.buildvecs', folder/'graph.buildvecs')
    checkpoint = bytearray((source/'meta').read_bytes())
    struct.pack_into('<Q', checkpoint, proof['completed_offset'], proof['left_stream_max'])
    (folder/'checkpoint').write_bytes(checkpoint)
    args = common + io + external + ['--baseatt', output/'attrs.ibin']
    before = (folder/'graph').read_bytes()
    run('phase_resume', args+['--resume','--build_mem_gb',1,'--basevec',output/'missing'],
        contains=['starting at layer 2', '[Phase2]', 'Phase2 (cluster) done'])
    results['phase_resume']['artifact'] = inspect_artifacts(folder/'graph', folder/'meta', vectors, 256)
    after = (folder/'graph').read_bytes()
    for rank in range(256):
        # M8/wp3: L1/L0 and vector tail begin after the two upper records.
        start = 8192 + rank * 4096 + 2 * (8*8+4)
        assert before[start:start+2*(8*8+4)+128*4] == after[start:start+2*(8*8+4)+128*4]

    # Reject legacy and incomplete resident checkpoints before even creating the
    # artifact lock. Their finished graphs remain loadable by search/shuffle.
    for name, incomplete in [('retired_checkpoint', False), ('incomplete_checkpoint', True)]:
        folder, io = paths(name)
        shutil.copyfile(source/'graph', folder/'graph')
        data = bytearray((source/'meta').read_bytes())
        extension = proof['left_extension_offset']
        assert extension is not None
        if incomplete:
            data[extension + 4 + 8 + 8] = 0
            message = 'incomplete left_stream checkpoint'
        else:
            del data[extension:extension + 4 + 8 + 8 + 1]
            message = 'non-LeftStream checkpoint cannot be resumed'
        (folder/'checkpoint').write_bytes(data)
        saved = {p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in folder.iterdir()}
        for suffix, flags in [('execute', []), ('report', ['--build_mem_report'])]:
            run(name+'_'+suffix, common+io+external+['--resume']+flags,
                expected=1, contains=[message])
            assert set(p.name for p in folder.iterdir()) == set(saved)
            for p in folder.iterdir():
                assert (p.read_bytes(),p.stat().st_mtime_ns) == saved[p.name]

    # Defaults, independent search/partition inputs, auto wp and read-only reports.
    for name, args in [('default_report', []), ('auto_top_report', ['--win_anchor','top','--enum_thresh',64]),
                       ('external_report', external+['--cluster_K',9,'--threads',8]),
                       ('search_report', search)]:
        folder, io = paths(name)
        sentinel = b'report must preserve existing graph bytes'
        (folder/'graph').write_bytes(sentinel)
        before_mtime = (folder/'graph').stat().st_mtime_ns
        log = run(name, ['--basevec',output/'base.fvecs']+io+args+['--build_mem_report'],
                  contains=['Build RAM (base'])
        assert (folder/'graph').read_bytes() == sentinel
        assert (folder/'graph').stat().st_mtime_ns == before_mtime
        assert not (folder/'meta').exists() and not (folder/'checkpoint').exists()
        if name == 'default_report':
            assert 'M=32 efc=256 o=2 wp=0' in log and 'threads=1 space=l2' in log
        results[name]['graph_size'] = (folder/'graph').stat().st_size

    folder, io = paths('report_new_outputs')
    run('report_new_outputs', common+io+external+['--build_mem_report'], contains=['Build RAM (base'])
    assert not list(folder.iterdir()), 'report created output files'
    folder, io = paths('report_missing_output_directory')
    folder.rmdir()
    run('report_missing_output_directory', common+io+['--build_mem_report'], contains=['Build RAM (base'])
    assert not folder.exists(), 'report created an output directory'
    folder, io = paths('report_all_outputs_existing')
    for name in ['graph','meta','checkpoint','graph.rawvecs']:
        (folder/name).write_bytes(b'preserve '+name.encode())
    saved = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}
    run('report_all_outputs_existing', common+io+external+['--build_mem_report'], contains=['Build RAM (base'])
    run('report_invalid_cluster', common+io+['--build_mem_report','--cluster_centroids',output/'bad_dim.fvecs',
        '--cluster_cids',output/'cids.ivecs'], expected=1, contains=['cluster centroids dim'])
    for p, (data, modified) in saved.items():
        assert p.read_bytes() == data and p.stat().st_mtime_ns == modified, p

    # A following flag must not be consumed as a path/value.
    # Failure occurs before any file can be created.
    value_flags = ['m','efc','basevec','baseatt','space','threads','graph_file','meta_file',
        'centroids','cids','cluster_centroids','cluster_cids','o','wp','n_limit',
        'vec_file','enum_thresh','wow_thresh','wow_efc','wow_passes','build_mem_gb',
        'node_page_bytes','resident_builder','resident_batch','cluster_K','win_anchor',
        'rabitq_bits','checkpoint_meta','cluster_builder','cluster_partition','cluster_wow_efc','cluster_wow_passes']
    folder, io = paths('missing_values')
    for flag in value_flags:
        for suffix, tail in [('end',[]),('next',['--build_mem_report']),('empty',[''])]:
            run('missing_'+flag+'_'+suffix, common+io+['--'+flag]+tail, expected=1,
                contains=['missing value for --'+flag])
    assert not list(folder.iterdir())

    folder, io = paths('retired_modes')
    for name, flags in [
            ('two_pass', ['--resident_builder', 'two_pass']),
            ('copy_top', ['--copy_top']),
            ('wow_online_compat', ['--wow_online_compat']),
            ('resident_pass0', ['--wow_passes', 0]),
            ('resident_pass2', ['--wow_passes', 2]),
            ('ivf_scan', ['--cluster_builder', 'ivf_scan']),
            ('direct_inherit', ['--cluster_partition', 'direct_inherit'])] + [
            (name, ['--'+name, '2']) for name in ('cluster_sub_K','cluster_top_k_exact',
                'cluster_np','cluster_balance','leaf_budget','leaf_budget_top',
                'cluster_prep_dump_dir','rabitq_build')]:
        run('retired_'+name, common+io+flags, expected=1, contains=['retired'])
        assert not list(folder.iterdir()), 'retired option created artifacts'

    for name, extra, message in [
        ('wow_efc',['--cluster_builder','wow','--cluster_wow_efc',4],'efc>=M'),
        ('wow_passes',['--cluster_builder','wow','--cluster_wow_passes',0],'passes>0'),
        ('bad_builder',['--cluster_builder','invalid'],'retired'),
        ('unpaired_cluster', ['--cluster_centroids', output/'centroids.fvecs']+search, 'paired'),
        ('bad_membership_dimension', external+['--cluster_cids',output/'cids.ivecs'], 'two IDs'),
        ('bad_bits',['--rabitq_bits',5],'--rabitq_bits must be'),
        ('bad_space',['--space','cosine'],'unsupported space'),
        ('bad_dimension',['--cluster_centroids',output/'bad_dim.fvecs','--cluster_cids',output/'cids.ivecs'],'cluster centroids dim'),
        ('short_cids',['--cluster_centroids',output/'centroids.fvecs','--cluster_cids',output/'short.ivecs'],'cluster cids file has'),
        ('low_budget',['--build_mem_gb',.000001],'BASE alone exceeds'),
        ('missing_input',['--basevec',output/'missing'],'Cannot open basevec file'),
        ('missing_centroids',['--cluster_centroids',output/'missing','--cluster_cids',output/'cids.ivecs'],'Cannot open file'),
    ]:
        _, io = paths(name)
        run(name, common+io+extra, expected=1, contains=[message])
    run('usage', [], expected=1, contains=['Usage: alliance_build_disk'])
    run('missing_checkpoint', ['--resume','--graph_file',output/'x','--meta_file',output/'y'],
        expected=1, contains=['--resume requires'])
    run('unknown', ['--unknown'], expected=1, contains=['unknown argument'])
    (output/'results.json').write_text(json.dumps(results, indent=2, sort_keys=True))
    print('BUILD_CLI_CONTRACT_PASS', len(results), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if args.output:
        suite(args.binary.resolve(), args.output.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix='build_cli_', dir=os.getcwd()) as folder:
            suite(args.binary.resolve(), Path(folder))
