#!/usr/bin/env python3
"""Shared JSON reader and runner for build.sh, shuffle.sh and search.sh.

Commands are argv arrays, never shell-evaluated. Dry runs create no outputs.
Existing indexes/results are never overwritten. No automatic retries or jobs.
"""
import argparse
from copy import deepcopy
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib.metrics import aggregate_metric
from benchlib.build_artifacts import DiskObservation, finalization_argv
from benchlib.shuffle_memory import scope_memory_properties, ShuffleRssObservation, rss_measurements
from validate_shuffle_completion import validate_completion


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def merge(base, override):
    """Recursively merge dictionaries; an override list replaces the entire list."""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(directory, stage, workload, defaults_path=None):
    """Read the selected AllianceANN stage; query and ef files are independent."""
    directory = Path(directory)
    require(directory.is_dir(), f'Expected a dataset config DIRECTORY: {directory}')
    script_root = Path(__file__).resolve().parent
    defaults_path = Path(defaults_path) if defaults_path else script_root / 'defaults.json'
    sources = []
    def source(path):
        value = read(path)
        sources.append({'path': str(Path(path).resolve()), 'sha256': sha(path)})
        return value
    defaults = source(defaults_path)
    dataset = source(directory / 'dataset.json')
    stage_override = source(directory / (stage + '.json'))
    section = merge(defaults[stage], stage_override)
    section.setdefault('memory_max_bytes', dataset['memory_max_bytes'])
    config = {'dataset': dataset['dataset'], 'paths': merge(defaults['paths'], dataset['paths']),
              'environment': merge(defaults['environment'], dataset.get('environment', {}))}
    if 'index' in dataset:
        config['index'] = dataset['index']
    if stage == 'build':
        config['build'] = {'allianceann': section}
    else:
        query_config = source(directory / 'queries.json')
        require(workload in query_config['workloads'], f'Workload {workload} is not configured for {dataset["dataset"]}')
        query = merge(query_config.get('defaults', {}), query_config['workloads'][workload])
        protocol = merge(defaults['search_protocol'], section.pop('protocol', {}))
        protocol['queries'] = {workload: {'allianceann': query}}
        if stage == 'shuffle':
            search = defaults.get('search', {})
            if (directory / 'search.json').is_file():
                search = merge(search, source(directory / 'search.json'))
            params = search.get('parameters', {})
            packing = section['parameters']
            if 'cids' not in packing and params.get('rabitq_cids') and packing.get('nlist') != 1:
                packing['cids'] = params['rabitq_cids']
                if 'nlist' not in packing and params.get('rabitq_centroids'):
                    section['shared_centroids'] = params['rabitq_centroids']
            section['routing'] = {k: params[k] for k in ('filter_mode', 'prefilter_threshold')
                                  if k in params}
            config['shuffle'] = section
        else:
            profiles = source(directory / 'efs.json')
            protocol['ef_profiles'] = {f'allianceann/{w}/k{k}': values
                for w, choices in profiles.items() for k, values in choices.items()}
            section['parameters'] = merge(section['parameters'], dataset['index'])
            # A dataset worker budget takes precedence over the shared process default.
            overrides = stage_override.get('parameters', {})
            if 'ml_cache_bytes' in overrides and 'ml_cache_total_bytes' not in overrides:
                section['parameters'].pop('ml_cache_total_bytes', None)
            section['entry_sampling_explicit'] = 'entry_sampling' in stage_override.get('parameters', {})
            protocol['allianceann'] = section
        config['search'] = protocol
    config['config_sources'] = sources
    return config


def select_efs(explicit, settings, key, k):
    efs = (explicit or settings.get('ef_profiles', {}).get(key)
           or settings.get('fallback_efs', {}).get(str(k)))
    require(efs, f'No EF sequence for {key}. Set --efs or add a workload profile.')
    require(isinstance(efs, list) and all(type(v) is int and v > 0 for v in efs)
            and efs == sorted(set(efs)), 'EF values must be strictly increasing positive integers')
    return efs


def flag_args(parameters):
    args = []
    for key, value in parameters.items():
        if value is False or value is None:
            continue
        args.append('--' + key)
        if value is not True:
            args.append(str(value))
    return args


def existing(*paths):
    for path in paths:
        require(Path(path).is_file(), f'Missing input: {path}')


def check_binary(section):
    path = section['binary']
    existing(path)
    require(os.access(path, os.X_OK), f'Not executable: {path}')
    if section.get('sha256'):
        require(sha(path) == section['sha256'], f'Binary changed: {path}; update JSON after reviewing the new build')


def clean_environment(config, threads):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('PIPE_', 'FINAL_', 'TCMALLOC_', 'MALLOC_', 'BENCH_',
                                'ALLIANCE_ABLATION_', 'ALLIANCE_WOW_', 'ALLIANCE_TRACE'))}
    env.update(config['environment'], OMP_NUM_THREADS=str(threads))
    return env


def run_command(argv, name, context, memory, extra_env=None):
    args, config, out = context
    env = clean_environment(config, context.threads)
    env.update({k: str(v) for k, v in (extra_env or {}).items()})
    unit = f'alliance-script-{name.replace("_", "-")}-{time.time_ns()}'
    require(memory is not None or name == 'shuffle', 'Unlimited memory is supported only for native shuffle')
    command = ['systemd-run', '--user', '--scope', '--quiet', '--unit=' + unit] + scope_memory_properties(memory) + [
               '/usr/bin/time', '-v', '-o', str(out / (name + '.time.txt'))] + list(map(str, argv))
    print(shlex.join(command), flush=True)
    if args.dry_run:
        if extra_env:
            print('  env: ' + json.dumps(extra_env, ensure_ascii=False), flush=True)
        return '', 0
    save(out / (name + '.command.json'), {'argv': command, 'environment': {
        k: v for k, v in env.items() if k in config['environment'] or k.startswith(
            ('PIPE_', 'FINAL_', 'OMP_', 'TCMALLOC_', 'ALLIANCE_ABLATION_', 'ALLIANCE_WOW_'))}})
    start = time.monotonic()
    # File-lifetime sampling runs only during construction.
    observe_disk = name.startswith(('build_', 'finalize_', 'shuffle'))
    observer = DiskObservation(out, name) if observe_disk else None
    with (out / (name + '.log')).open('x', encoding='utf-8') as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL)
        rss_observer = ShuffleRssObservation(process.pid) if name == 'shuffle' else None
        next_disk = 0
        while observe_disk and process.poll() is None:
            elapsed = time.monotonic() - start
            if elapsed >= next_disk:
                observer.sample(elapsed)
                next_disk = elapsed + 1
            if rss_observer:
                rss_observer.sample()
            try:
                process.wait(timeout=0.1 if rss_observer else 1)
            except subprocess.TimeoutExpired:
                pass
        code = process.wait()
    if observe_disk:
        observer.sample(time.monotonic() - start)
        save(out / (name + '.disk.json'), observer.close())
    text = (out / (name + '.log')).read_text(errors='replace')
    require(code == 0, f'{name}: exit={code}; see {out / (name + ".log")}\n{text[-1500:]}')
    timing = (out / (name + '.time.txt')).read_text()
    match = re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)', timing)
    require(match is not None, f'{name}: missing RSS measurement')
    rss = int(match[1]) / 1024
    observation = rss_measurements(text, rss, rss_observer) if rss_observer else {'peak_rss_mib': rss}
    rss = observation['peak_rss_mib']
    if memory is not None:
        require(rss * (1 << 20) <= memory, f'{name}: RSS exceeds configured cap')
    save(out / (name + '.metrics.json'), {'seconds': time.monotonic() - start,
         **observation, 'memory_max_bytes': memory, 'returncode': code})
    return text, rss


class Context(tuple):
    # Keep the command runner's inputs together without module-global run state.
    pass


def raw_index(config, directory=None):
    if directory:
        manifest = read(Path(directory) / 'index.json')
        require(manifest.get('algorithm') == 'allianceann', 'Expected an AllianceANN index manifest')
        require(manifest.get('dataset') == config['dataset'], 'Index dataset mismatch')
        return manifest['graph_file'], manifest['meta_file']
    params = config['index']
    return params['graph_file'], params['meta_file']


def build(context):
    args, config, out = context
    section = config['build'][args.algorithm]
    check_binary(section)
    context.threads = int(section.get('threads', section.get('parameters', {}).get('threads', 32)))
    params = dict(section['parameters'])
    require(not {'wp', 'win_anchor', 'enum_thresh'}.intersection(params),
            'Remove wp, win_anchor and enum_thresh from build parameters. New builds derive the windows automatically.')
    existing(params['basevec'], params['baseatt'])
    params.update(graph_file=str(out / 'graph.bin'), meta_file=str(out / 'meta.bin'),
                  checkpoint_meta=str(out / 'checkpoint.bin'))
    upper = section.get('upper_wow')
    if upper:
        check_binary(upper)
        params['meta_file'] = str(out / 'seed_meta.bin')
    run_command([section['binary']] + flag_args(params), 'build_alliance', context,
                section['memory_max_bytes'])
    if upper:
        env = dict(upper['environment'], ALLIANCE_ABLATION_CLUSTERS=str(out / 'clusters.bin'))
        run_command([upper['binary'], params['graph_file'], params['meta_file'], out / 'meta.bin',
                     'wow', upper['efc'], upper['passes'], config['dataset'], upper['K']],
                    'build_upper_wow', context, section['memory_max_bytes'], env)
    # Close resume only after the existing full artifact verifier succeeds.
    # Failed builds retain vectors and checkpoints for recovery.
    resume_closed = False
    if section.get('finalize_on_success', False):
        require(not upper, 'automatic finalization requires the native completed build path')
        verifier = section['verifier_binary']
        existing(verifier)
        argv = finalization_argv(sys.executable, Path(__file__).with_name('finalize_build.py'),
                                 verifier, out, params)
        run_command(argv, 'finalize_build', context, section['memory_max_bytes'])
        resume_closed = True
    manifest = {'dataset': config['dataset'], 'algorithm': args.algorithm,
                'graph_file': params['graph_file'], 'meta_file': str(out / 'meta.bin'),
                'upper_builder': section.get('upper_builder', params.get('cluster_builder')),
                'cross_cluster_inherit': section.get('cross_cluster_inherit'),
                'build_parameters': params, 'resume_closed': resume_closed,
                'rawvec_export': params.get('rawvec_export', 'off')}
    if not args.dry_run:
        save(out / 'index.json', manifest)


def centroid_count(path):
    """Count fvecs rows, including centers with no assigned base vectors."""
    with Path(path).open('rb') as stream:
        header = stream.read(4)
        dimension = int.from_bytes(header, 'little', signed=True)
        require(len(header) == 4 and dimension > 0, f'Invalid center dimension: {path}')
        stride = 4 * (dimension + 1)
        count, tail = divmod(os.fstat(stream.fileno()).st_size, stride)
        require(not tail and 1 <= count <= 256, f'Expected 1..256 complete centers: {path}')
        for row in range(1, count):
            stream.seek(row * stride)
            require(stream.read(4) == header, f'Inconsistent center dimension at row {row}: {path}')
        return count


def packing_parameters(section):
    """Resolve page packing independently of the cache preparation limit."""
    params = dict(section['parameters'])
    require('shuffle_mem_gb' not in params,
            'Remove shuffle_mem_gb. Set shuffle_memory_mib for a packing budget.')
    if section.get('shared_centroids'):
        params['nlist'] = centroid_count(section['shared_centroids'])
    if params.get('cids'):
        existing(params['cids'])
    limit = section['memory_max_bytes']
    if limit is not None:
        params.setdefault('shuffle_memory_mib', limit // (1 << 20))
    budget = params.get('shuffle_memory_mib')
    if 'shuffle_memory_mib' in params:
        require(type(budget) is int and budget > 0, 'shuffle_memory_mib must be a positive integer')
        params.setdefault('shuffle_storage', 'auto')
    mode = params.get('shuffle_storage', 'memory')
    require(mode in ('auto', 'memory', 'external'), 'Invalid shuffle_storage')
    require(mode == 'memory' or budget, 'auto/external storage requires shuffle_memory_mib')
    return params


def shuffle(context):
    args, config, out = context
    section = config['shuffle']
    # An unlimited native shuffle must not silently uncap cache preparation.
    cache_memory = section.get('cache_memory_max_bytes', section['memory_max_bytes'])
    require(type(cache_memory) is int and cache_memory > 0,
            'Cache preparation needs a positive limit. Set cache_memory_max_bytes for unlimited shuffle.')
    check_binary(section)
    graph, meta = raw_index(config, args.index_dir)
    existing(graph, meta)
    query = config['search']['queries'][args.workload]['allianceann']
    existing(section['collect_binary'], section['cache_binary'], query['query_rng'])
    cache_format = section.get('cache_format', 'nodes')
    require(cache_format in ('nodes', 'pages'), 'cache_format must be nodes or pages')
    params = packing_parameters(section)
    context.threads = int(params.get('shuffle_threads', 1))
    params.update(graph_file=graph, meta_file=meta, out_graph_file=str(out / 'ml_graph.bin'),
                  out_meta_file=str(out / 'ml_meta.bin'))
    run_command([section['binary']] + flag_args(params), 'shuffle', context, section['memory_max_bytes'])
    if not args.dry_run:
        validate_completion(out / 'ml_graph.bin', out / 'ml_graph.bin.layout', out / 'ml_meta.bin')
    routing = {'filter_mode': 'auto', **section.get('routing', {})}
    landing = out / 'landing.bin'
    run_command([section['collect_binary'], '--graph_file', graph, '--meta_file', meta,
                 '--query_rng', query['query_rng'], '--out_file', landing,
                 '--report_file', out / 'landing.json', '--space', params['space'],
                 *flag_args(routing), '--query_limit', 0,
                 '--can_prefilter', 'true'], 'collect_landing', context, cache_memory)
    budget = section['static_budget_bytes']
    if cache_format == 'pages':
        cache_args = ['--out_pages', out / 'pages']
        assets = dict(static_layout=str(out / 'ml_graph.bin.layout'), static_pages=str(out / 'pages'),
                      static_budget_bytes=budget, landing_file=str(landing))
    else:
        cache_args = ['--out_prefix', out / 'static', '--static_landing_file', landing]
        assets = dict(static_layout=str(out / f'static_{budget}.layout'))
    run_command([section['cache_binary'], '--graph_file', graph, '--meta_file', meta,
                 '--ml_graph_file', out / 'ml_graph.bin', '--ml_meta_file', out / 'ml_graph.bin.layout',
                 *cache_args, '--budgets', budget, '--space', params['space']],
                'static_cache', context, cache_memory)
    if not args.dry_run:
        save(out / 'index.json', {'dataset': config['dataset'], 'algorithm': args.algorithm,
             'graph_file': graph, 'meta_file': str(out / 'ml_meta.bin'), 'ml_graph_file': str(out / 'ml_graph.bin'),
             **assets, 'cache_workload': args.workload,
             'ml_only': True, 'shuffle_completion': str(out / 'ml_graph.bin') + '.completion.json'})


def parse_alliance(text, section):
    rows, current, header = [], None, None
    for line in text.splitlines():
        if line.startswith('# final_case:'):
            current = dict((k, int(v)) for k, v in re.findall(r'(\w+)=(\d+)', line))
        elif current is not None and line.startswith('# page_cache_updates:'):
            for key, value in re.findall(r'\b(batches|counted_graph_queries|reads|bytes|ms)=([-+\d.eE]+)', line):
                current['cache_' + key] = float(value)
        elif line.startswith('efs,recall,qps,'):
            header = line.split(',')
        elif current is not None and header and re.match(r'^\d+,', line):
            current.update(zip(header, map(float, line.split(','))))
        elif current is not None and line.startswith('# latency:'):
            current.update((k, float(v)) for k, v in re.findall(r'(\w+)=([-+\d.eE]+)', line))
        elif current is not None and line.startswith('# final_routing:'):
            current.update(json.loads(line.split(': ', 1)[1]))
        elif current is not None and line.startswith('# final_validation:'):
            current.update(json.loads(line.split(': ', 1)[1])); rows.append(current)
            current = None; header = None
        elif line.startswith('# measured_recall:'):
            rows[-1]['unique_recall'] = float(line.split(': ', 1)[1])
    hashes = re.findall(r'^# frozen_quantization(?:_end)?: (\d+)$', text, re.M)
    require(hashes == [section['fingerprint']] * 2, 'Frozen quantization fingerprint mismatch')
    require('bitwise_equal=1' in text, 'Missing packed bitwise validation')
    for row in rows:
        require(all(row.get(k) == 0 for k in ['invalid', 'duplicates', 'predicate']), 'Invalid search output')
        row['total_io'] = row['io_submits'] + row['rerank_io_submits']
    return rows


def resolve_navigation(params, manifest=None, index_dir=None, entry_sampling_explicit=False):
    """Resolve navigation against the selected index."""
    if manifest is not None:
        # With --index-dir, only the manifest can override the adjacent navigation file.
        params.pop('navigation_file', None)
    sampling = params.get('entry_sampling')
    eligible = (int(params.get('pipeline', 1)) == 1 and params.get('ml_graph_file') and
                params.get('filter_mode', 'auto') in ('graph', 'auto'))
    if not eligible:
        require(not params.get('navigation_file'), 'Navigation requires ML graph/auto search')
        if sampling == 'navigation':
            require(not entry_sampling_explicit,
                    'Explicit entry_sampling=navigation requires ML graph/auto search')
            params['entry_sampling'] = 'guided'
        return
    if sampling not in (None, 'navigation') and not params.get('navigation_file'):
        return  # Explicit guided/global/range retains the requested entry policy.
    navigation = params.get('navigation_file')
    if manifest is not None and manifest.get('navigation_file'):
        navigation = Path(manifest['navigation_file'])
        if not navigation.is_absolute():
            navigation = Path(index_dir) / navigation
    if not navigation:
        graph = params.get('graph_file') or (params.get('ml_graph_file') if params.get('ml_only') else None)
        require(graph, 'Navigation requires graph_file or an ML-only ml_graph_file')
        navigation = Path(graph).parent / 'navigation.bin'
    navigation = Path(navigation).resolve()
    require(navigation.is_file(),
            f'Missing navigation asset for the selected index: {navigation}; '
            'provide its compatible navigation_file or explicitly select entry_sampling=guided; '
            'do not reuse another graph\'s navigation file')
    params['navigation_file'] = str(navigation)
    params['entry_sampling'] = 'navigation'


# Explicit rerank settings must match the native error-bound policy.
RERANK_DEFAULTS = {
    'rerank_policy': 'error_bound', 'rerank_num': 0, 'rerank_float_refine': 1,
    'rerank_candidate_factor': 2, 'rerank_bound_prescreen': 1,
    'rerank_bound_rank_factor': 1, 'rerank_warm_blocks': 0, 'rerank_reuse_estimates': 0,
}


def normalize_search_parameters(params, threads):
    params = dict(params)
    # The dataset driver runs the shuffled pipeline with a per-query worker cache.
    params.setdefault('pipeline', 1)
    params.setdefault('per_query_cache', True)
    params.setdefault('filter_mode', 'auto')
    require(params.pop('threads', threads) == threads,
            'Set the search thread count in protocol.threads only')
    # Derive the total from the worker budget only when no total is specified.
    per_worker = params.pop('ml_cache_bytes', None)
    if per_worker is not None:
        require(type(per_worker) is int and per_worker >= 0, 'Invalid per-thread cache budget')
        params.setdefault('ml_cache_total_bytes', per_worker * threads)
    total = params.get('ml_cache_total_bytes', 0)
    require(type(total) is int and total >= 0, 'Invalid total dynamic cache budget')
    for key, expected in RERANK_DEFAULTS.items():
        require(params.pop(key, expected) == expected,
                f'The dataset search protocol fixes {key}={expected}')
    require('rerank_factor' not in params and not params.get('no_rerank_error_bound'),
            'The dataset search protocol requires error-bound reranking')
    return params


def bind_page_cache(params, settings, manifest, workload):
    if not manifest or not manifest.get('static_pages'):
        require(not settings, 'page_cache needs a ranked page manifest from --index-dir')
        if manifest:
            require(manifest['cache_workload'] == workload, 'Prepare static cache for this workload first')
        return
    require(not set(settings) - {'init', 'batch'}, 'Unknown page_cache setting')
    init = settings.get('init', 'equal')
    batch = settings.get('batch', 512)
    require(init in ('equal', 'landing'), 'page_cache.init must be equal or landing')
    require(type(batch) is int and batch >= 0, 'page_cache.batch must be a nonnegative integer')
    params.update(static_cache_pages=manifest['static_pages'],
                  static_cache_budget_bytes=manifest['static_budget_bytes'],
                  static_cache_init=init, static_cache_batch=batch)
    existing(Path(manifest['static_pages']) / 'manifest')
    if init == 'landing':
        require(manifest['cache_workload'] == workload, 'Landing initialization needs matching ranges')
        params['static_cache_landing'] = manifest['landing_file']
        existing(params['static_cache_landing'])


def search(context):
    args, config, out = context
    section = config['search'][args.algorithm]
    settings = config['search']; queries = settings['queries'][args.workload][args.algorithm]
    check_binary(section)
    context.threads = settings['threads']
    require(type(context.threads) is int and context.threads in (1, 16), 'Search profiles support 1 or 16 threads')
    parameters = section['parameters']
    if section.get('driver') == 'main':
        parameters = normalize_search_parameters(parameters, context.threads)
    key = f'{args.algorithm}/{args.workload}/k{args.k}'
    efs = select_efs(args.efs, settings, key, args.k)
    if section.get('driver') != 'main':
        require(efs[-1] <= 64 * args.k, 'Pinned search drivers support ef<=64*k')
    env = {}
    params = dict(parameters, threads=context.threads,
                  query_vec=queries['query_vec'], query_rng=queries['query_rng'],
                  gt_file=queries['gt'][str(args.k)], k=args.k, efs=efs[0], ml_meta_file=queries.get('layout'))
    manifest = None
    if args.index_dir:
        manifest = read(Path(args.index_dir) / 'index.json')
        require(manifest.get('algorithm') == args.algorithm and manifest.get('dataset') == config['dataset'],
                'Index manifest algorithm/dataset mismatch')
        for key in ['meta_file', 'ml_graph_file']:
            params[key] = manifest[key]
        params.pop('graph_file', None)
        if manifest.get('graph_file'):
            params['graph_file'] = manifest['graph_file']
        params['ml_meta_file'] = manifest['static_layout']
        if manifest.get('ml_only', False):
            require(section.get('driver') == 'main', 'ML-only artifacts require the native search driver')
            params['ml_only'] = True
    bind_page_cache(params, section.get('page_cache', {}), manifest, args.workload)
    require(params['ml_meta_file'], 'Supply queries.layout when running without --index-dir')
    if section.get('driver') == 'main':
        resolve_navigation(params, manifest, args.index_dir,
                           entry_sampling_explicit=section.get('entry_sampling_explicit', False))
    required = ['meta_file', 'ml_graph_file', 'ml_meta_file',
                'query_vec', 'query_rng', 'gt_file', 'rabitq_centroids', 'rabitq_cids']
    if not params.get('ml_only', False):
        required.append('graph_file')
    existing(*(params[k] for k in required), section['quant_checkpoint'])
    if section.get('driver') == 'main':
        params.pop('efs', None)
        params.update(quant_checkpoint=section['quant_checkpoint'],
                      efs_list=','.join(map(str, efs)))
    else:
        env.update(FINAL_QUANT_CHECKPOINT=section['quant_checkpoint'], FINAL_EFS=','.join(map(str, efs)))
    argv = [section['binary']] + flag_args(params)
    if not args.dry_run:
        root = Path(config['paths']['result_root']) / args.algorithm / config['dataset']
        bits = params.get('rabitq_bits', 3)
        csv_path = root / f'k{args.k}' / f'{config["dataset"]}_{args.workload}_k{args.k}_{bits}bit_{out.name}.csv'
        require(not csv_path.exists(), f'Choose a fresh result path: {csv_path}')
    runs = []
    for repeat in range(1, args.repeats + 1):
        cpus = '1' if context.threads == 1 else '1-16'
        text, rss = run_command(['taskset', '-c', cpus] + argv, f'search_r{repeat}', context,
                                section['memory_max_bytes'], env)
        if args.dry_run:
            continue
        rows = parse_alliance(text, section)
        require([int(v['efs']) for v in rows] == efs,
                f'Repeat {repeat} did not return the full requested EF sequence')
        save(out / f'search_r{repeat}.json', {'values': rows, 'peak_rss_mib': rss})
        runs.append((rows, rss))
    if args.dry_run:
        return
    fields = ['ef', 'recall', 'qps', 'io_times', 'graph_io', 'rerank_io', 'rss_mib',
              'short_queries_max', 'repeats', 'threads', 'k']
    updates = ['cache_batches', 'cache_counted_graph_queries', 'cache_reads', 'cache_bytes', 'cache_ms']
    if params.get('static_cache_pages'):
        fields.extend(updates)
    result = []
    for ef in efs:
        measured = [(row, rss) for rows, rss in runs for row in rows if int(row['efs']) == ef]
        require(len(measured) == args.repeats, f'Incomplete repetitions for EF {ef}')
        med = lambda key: aggregate_metric((row[key] for row, _ in measured), 'median')
        result.append(dict(ef=ef, recall=med('unique_recall'), qps=med('qps'),
            io_times=med('total_io'),
            graph_io=med('io_submits'), rerank_io=med('rerank_io_submits'),
            rss_mib=aggregate_metric((rss for _, rss in measured), 'median'),
            short_queries_max=max(row.get('short', row.get('short_queries', 0)) for row, _ in measured),
            repeats=len(measured), threads=context.threads, k=args.k))
        if params.get('static_cache_pages'):
            result[-1].update({key: med(key) for key in updates})
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fields); writer.writeheader(); writer.writerows(result)
    save(root / 'json' / (csv_path.stem + '.provenance.json'), {
        'csv': str(csv_path), 'sha256': sha(csv_path), 'run_dir': str(out), 'config_dir': str(args.config),
        'config_sources': config.get('config_sources', []),
        'requested_efs': efs, 'index': section,
        'rerank_policy': ('error_bound' if section.get('driver') == 'main' else settings.get('rerank_policy')),
        'effective_parameters': params,
        'search_threads': context.threads, 'repeats_requested': args.repeats,
        'aggregation': 'Median per ef; repeats column is the actual count. No extrapolation.',
        'cache_note': 'Query I/O excludes static page refresh reads. Batch wall time includes refreshes.'})
    print('CSV: ' + str(csv_path), flush=True)


def dataset_name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value):
        raise argparse.ArgumentTypeError('expected a dataset name containing letters, digits, underscores or hyphens')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['build', 'shuffle', 'search'])
    parser.add_argument('dataset', type=dataset_name)
    parser.add_argument('--config-dir', '--config', dest='config', type=Path,
                        help='Dataset config directory; default: scripts/configs/<dataset>/')
    parser.add_argument('--defaults', type=Path, help='Optional replacement defaults.json')
    parser.add_argument('--algorithm', choices=['allianceann'],
                        help='Index algorithm (allianceann)')
    parser.add_argument('--entry-algorithm', choices=['allianceann'], help=argparse.SUPPRESS)
    parser.add_argument('--out-dir', type=Path, help='New directory for logs/outputs; must not exist')
    parser.add_argument('--index-dir', type=Path, help='Index manifest produced by build/shuffle (AllianceANN)')
    parser.add_argument('--workload', choices=['mixed', 'p1', 'p4', 'p7', 'p10', 'origin'], default='mixed')
    parser.add_argument('--k', type=int, choices=[10, 25, 100], default=10, help='Query k, not cluster K')
    parser.add_argument('--efs', type=lambda s: [int(v) for v in s.split(',')])
    parser.add_argument('--repeats', type=int, default=None)
    parser.add_argument('--dry-run', action='store_true', help='Validate paths and print commands; create no files')
    args = parser.parse_args()
    args.algorithm = args.algorithm or args.entry_algorithm or 'allianceann'
    script_root = Path(__file__).resolve().parent
    args.config = args.config or script_root / 'configs' / args.dataset
    config = load_config(args.config, args.stage, args.workload, args.defaults)
    require(config['dataset'] == args.dataset, 'JSON dataset mismatch')
    args.repeats = config.get('search', {}).get('repeats', 3) if args.repeats is None else args.repeats
    require(args.repeats > 0, 'repeats must be positive')
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    default_root = config['paths']['run_root'] if args.stage == 'search' else config['paths']['index_run_root']
    out = args.out_dir or Path(default_root) / f'{args.stage}_{args.algorithm}_{args.dataset}_{stamp}'
    require(not out.exists(), f'Refusing to overwrite existing run: {out}')
    context = Context((args, config, out)); context.threads = 32
    # Preflight first. Dry-run performs no mutations, including output directory creation.
    preview = argparse.Namespace(**vars(args)); preview.dry_run = True
    check = Context((preview, config, out)); check.threads = context.threads
    handlers = {'build': build, 'shuffle': shuffle, 'search': search}
    if not args.dry_run:
        handlers[args.stage](check)
        out.mkdir(parents=True, exist_ok=False)
        save(out / 'config.json', config)
    try:
        handlers[args.stage](context)
        if not args.dry_run:
            save(out / 'status.json', {'state': 'completed', 'stage': args.stage, 'dataset': args.dataset})
    except Exception as error:
        if not args.dry_run and out.exists():
            save(out / 'status.json', {'state': 'failed', 'error': str(error)})
        raise


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, FileNotFoundError) as error:
        sys.exit('ERROR: ' + str(error))
