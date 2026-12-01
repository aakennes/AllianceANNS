#!/usr/bin/env python3
"""End-to-end nearest-two partition, lower-layer preservation and ABI checks."""
import argparse,importlib.util,json,math,os,struct,subprocess,tempfile,shutil
from pathlib import Path
spec=importlib.util.spec_from_file_location('contract',Path(__file__).with_name('test_build_disk_cli.py'))
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
def read_vecs(path,kind):
    data=path.read_bytes();rows=[];p=0
    while p<len(data):
        d=struct.unpack_from('<I',data,p)[0];p+=4
        rows.append(struct.unpack_from('<'+kind*d,data,p));p+=d*4
    assert p==len(data);return rows
def run(binary,root):
    vectors=[[math.sin(i*.13+j*.7)+(i%4)*.3 for j in range(128)] for i in range(256)]
    c.write_vecs(root/'base.fvecs',vectors)
    (root/'attributes.bin').write_bytes(struct.pack('<256i',*reversed(range(256))))
    common=['--basevec',root/'base.fvecs','--baseatt',root/'attributes.bin','--m',8,'--efc',24,'--o',2,'--wp',3,
        '--enum_thresh',32,'--wow_thresh',64,'--wow_efc',24,'--cluster_wow_efc',24,'--threads',4,'--build_mem_gb',1]
    results=[]
    def build(name,extra):
        out=root/name;out.mkdir()
        argv=list(map(str,[binary,*common,'--graph_file',out/'graph','--meta_file',out/'meta',*extra]))
        p=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
        (out/'run.log').write_text(p.stdout);(out/'command.json').write_text(json.dumps(argv))
        assert p.returncode==0,(name,p.stdout[-3000:])
        artifact=c.inspect_artifacts(out/'graph',out/'meta',vectors,len(vectors))
        assert '[ClusterSpill] ids_only=1 edge_payload_bytes=4 distance_payload_bytes=0' in p.stdout
        assert 'rec_bytes=76' in p.stdout
        raw=(out/'graph').read_bytes()
        for rank in range(256):
            for layer in (2,3):
                start=8192+rank*4096+(3-layer)*68+36
                assert raw[start:start+32]==bytes(32)
        assert artifact['id_only_start_layer'] == 0
        assert artifact['left_stream'] and artifact['left_stream_complete']
        # L0/L1 are the preserved LeftStream graph; only L2/L3 are rebuilt.
        assert sum(artifact['duplicate_by_layer'][2:])==0 and sum(artifact['self_by_layer'][2:])==0
        results.append(dict(case=name,artifact=artifact));return out
    for metric in ('l2','ip'):
        out=build('auto_'+metric,['--space',metric])
        centers=read_vecs(out/'graph.partition.centroids.fvecs','f')
        ids=read_vecs(out/'graph.partition.memberships.ivecs','I')
        assert len(centers)>=2 and len(ids)==len(vectors)
        original=read_vecs(root/'base.fvecs','f')
        for v,pair in zip(original,ids):
            distances=[sum((x-y)**2 for x,y in zip(v,cent)) for cent in centers]
            nearest=sorted(range(len(centers)),key=lambda k:(distances[k],k))[:2]
            assert set(pair)==set(nearest),(metric,pair,nearest)
        # Reuse exactly those memberships through the ordinary CLI.
        ext=build('external_'+metric,['--space',metric,'--cluster_centroids',out/'graph.partition.centroids.fvecs',
            '--cluster_cids',out/'graph.partition.memberships.ivecs'])
        assert '[VamanaPartition] chosen_K' not in (ext/'run.log').read_text()
        if metric=='l2':
            resumed=root/'preserve_lower';resumed.mkdir()
            shutil.copyfile(out/'graph',resumed/'graph')
            shutil.copyfile(out/'graph.buildvecs',resumed/'graph.buildvecs')
            checkpoint=bytearray((out/'meta').read_bytes())
            proof=c.inspect_artifacts(out/'graph',out/'meta',vectors,len(vectors))
            assert proof['left_stream_max'] == 1
            struct.pack_into('<Q',checkpoint,proof['completed_offset'],1)
            (resumed/'checkpoint').write_bytes(checkpoint)
            before=(resumed/'graph').read_bytes()
            argv=list(map(str,[binary,*common,'--graph_file',resumed/'graph','--meta_file',resumed/'meta',
                '--resume','--checkpoint_meta',resumed/'checkpoint','--cluster_centroids',out/'graph.partition.centroids.fvecs',
                '--cluster_cids',out/'graph.partition.memberships.ivecs']))
            p=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
            (resumed/'run.log').write_text(p.stdout);assert p.returncode==0,p.stdout[-3000:]
            after=(resumed/'graph').read_bytes();assert len(before)==len(after)
            for rank in range(256):
                start=8192+rank*4096+136
                assert before[start:8192+rank*4096+784]==after[start:8192+rank*4096+784]
            results.append(dict(case='preserve_lower',node_pages=256,lower_layers_and_vectors='byte-identical'))
    # Read-only planning must not allocate any graph or partition artifacts.
    planning=root/'planning';planning.mkdir()
    p=subprocess.run(list(map(str,[binary,*common,'--graph_file',planning/'graph','--meta_file',planning/'meta','--build_mem_report'])),
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30)
    assert p.returncode==0 and not list(planning.iterdir()),p.stdout[-2000:]
    # The retired membership override must fail before creating any index.
    bad=subprocess.run(list(map(str,[binary,*common,'--graph_file',root/'bad','--meta_file',root/'badmeta','--cluster_np',1])),
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    assert bad.returncode!=0 and 'retired' in bad.stdout and not (root/'bad').exists()
    (root/'results.json').write_text(json.dumps(results,indent=2));print('VAMANA_BUILD_PASS',len(results))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binary',required=True,type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.output:a.output.mkdir(parents=True,exist_ok=True);run(a.binary.resolve(),a.output.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix='vamana_build_',dir=os.getcwd()) as d:run(a.binary.resolve(),Path(d))
