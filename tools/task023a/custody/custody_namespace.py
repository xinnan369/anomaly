"""Rootless, one-shot custody/independent identity witness. No scoring or RGB IO."""
import ctypes,datetime,hashlib,json,os,shutil,stat,subprocess,sys,tempfile
from pathlib import Path

CL=('Bird','Car','Cube','Dice','Doll','Holder','Motor','Ring','Teapot','Tube')
IN=('source.json','sharing.json','ledger.json','index.json','secret.bin','order.csv','historical.json','nearest.json','source-provenance.json','native-admission.json','old-proof.json')
IDENT=('source.json','index.json','secret.bin','order.csv')
CODE=('custody_actor.py','custody_namespace.py','identity_witness.py','test_custody.py')
REAL=Path.home()/'task023a-custodian-v1'/'real-once'
class Error(RuntimeError):pass
def ck(v,msg):
    if not v:raise Error(msg)
def hs(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def enc(z):return (json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def record(p,o):
    with Path(p).open('xb')as f:f.write(enc(o));f.flush();os.fsync(f.fileno())
    Path(p).chmod(0o400);return hs(p)
def timer():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def config(p):
    def pairs(xs):
        ck(len(xs)==len(dict(xs)),'DUPLICATE_CONFIG');return dict(xs)
    return json.loads(Path(p).read_bytes(),object_pairs_hook=pairs)
def check_role(role):
    st=dict((k,v.strip())for k,v in (x.split(':',1)for x in Path('/proc/self/status').read_text().splitlines()if ':'in x))
    ck(os.getpid()==1 and st['NoNewPrivs']=='1' and all(int(st[k],16)==0 for k in ('CapEff','CapPrm','CapBnd','CapAmb','CapInh')),'ROLE_CAPS')
    ck(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not Path('/dev/dxg').exists(),'ROLE_GPU')
    ck(bool(os.statvfs('/').f_flag&os.ST_RDONLY) and not(os.statvfs('/out').f_flag&os.ST_RDONLY),'ROLE_MOUNT')
    ck(sorted(n for n in os.listdir('/proc/self/fd') if int(n)>2)==['3'],'EXTRA_FD')
    for p in ('/mnt/c','/mnt/d','/mnt/e','/original-data','/prediction','/score','/score-data','/proc/2','/dev/dxg','/host-config.json'):
        ck(not os.path.lexists(p),'FORBIDDEN_PATH')
    if role=='witness':
        ck(all(not os.path.lexists(p) for p in ('/oldN','/native','/in/ledger.json','/in/sharing.json','/in/old-proof.json','/out/labels.json')),'WITNESS_DATA_CROSS')
    else:ck((os.statvfs('/native').f_flag&os.ST_RDONLY) and all(os.statvfs('/in/'+n).f_flag&os.ST_RDONLY for n in IN),'CUSTODY_WRITABLE_INPUT')
    for p in ('/in/secret.bin','/in/source.json','/in/index.json','/in/order.csv','/code/custody_namespace.py'):
        ck(os.statvfs(p).f_flag&os.ST_RDONLY,'ROLE_RW_FILE')
def bare(cfg,synthetic,base,code,adpath,adsha):
    ck(set(cfg)=={'inputs','native','oldN','code','venv','pybase','purpose'},'CONFIG_SCHEMA')
    ck(cfg['purpose']==('synthetic' if synthetic else 'TASK-023A_PRIVATE_CUSTODY') and set(cfg['inputs'])==set(IN) and set(cfg['oldN'])==set(CL),'CONFIG_SCOPE')
    ck(Path(cfg['code'])==code and all((code/n).is_file()for n in CODE),'CODE_DIRECTORY')
    a=config(adpath);ck(hs(adpath)==adsha and a['status']=='ALLOW_TASK023A_CUSTODY_ONLY' and a['synthetic'] is synthetic,'ADMISSION_PIN')
    ck(a['source_sha256']==hs(code/'custody_actor.py') and a['namespace_sha256']==hs(code/'custody_namespace.py') and a['witness_sha256']==hs(code/'identity_witness.py') and a['tests_sha256']==hs(code/'test_custody.py'),'CODE_EXEC_PIN')
    if not synthetic:
        p=Path(cfg['native']);ck(hashlib.sha256(str(p).encode()).hexdigest()=='ef6790ecbc2123dda4f0e592005cc7bce3e4a3c8bfe08566f309ab8b111cbc5f' and stat.S_IMODE(p.stat().st_mode)==0o500,'FIXED_SOURCE_ROOT')
        ck(base==REAL and a['parent']=='d2227f3ebcc266bcbfd7f2fe990d2aeb84591877' and a['issue']==74 and a['independent_predata_verified'] is True and a['root_go'] is True and len(a['frozen_commit'])==40,'AUTHORIZED_SCOPE')
        ck(a['prediction_binding_pass'] is True and len(a['prediction_binding_receipt_sha256'])==64 and a['score_authorized'] is False,'PREDICTION_ADMISSION')
        ck(shutil.disk_usage(base.parent).free>=2*2**30,'CUSTODY_SPACE')
    for p in [Path(cfg['native']),*(Path(v) for v in cfg['inputs'].values())]:
        ck(p.resolve(strict=True)==p and p.is_absolute(),'HOST_INPUT_NOT_CANONICAL')
    for cat,s in cfg['oldN'].items():
        p=Path(s);ck(p.is_absolute() and not p.is_symlink() and p.name==cat+'.npy' and p.resolve(strict=False)==p,'OLD_N_INVENTORY')
lib=ctypes.CDLL(None,use_errno=True)
def mnt(src,dst,typ,flg,data=None):
    def b(x):return None if x is None else os.fsencode(x)
    ck(lib.mount(b(src),b(dst),b(typ),ctypes.c_ulong(flg),b(data))==0,'MOUNT_FAILED')
def namespace(cfgpath,adpath,base,role,synthetic):
    cfg=config(cfgpath);a=config(adpath);code=Path(cfg['code']);venv=Path(cfg['venv']);pybase=Path(cfg['pybase'])
    claim=base/'claim.json'; co=config(claim);cs=hs(claim)
    ck(co['config_sha256']==hs(cfgpath)and co['admission_sha256']==hs(adpath) and os.getpid()==1 and os.getuid()==0,'NAMESPACE_BINDING')
    bare(cfg,synthetic,base,code,adpath,hs(adpath))
    root=base/(role+'-root');ck(root.resolve(strict=True)==root and not any(root.iterdir()),'FRESH_ROOT')
    mnt(None,'/',None,16384|262144);mnt('tmpfs',root,'tmpfs',2|4,'mode=0755')
    def at(p):return root/str(p).lstrip('/')
    def bind(src,dst=None,w=False,dev=False,run=False):
        src=Path(src);d=at(dst or src);d.parent.mkdir(parents=True,exist_ok=True)
        if src.is_dir():d.mkdir(exist_ok=True)
        else:d.touch(exist_ok=False)
        mnt(src,d,None,4096)
        if not dev:mnt(None,d,None,4096|32|(0 if w else 1)|2|4|(0 if run else 8))
    for p in ('/bin','/lib','/lib64'):
        x=Path(p)
        if x.is_symlink():at(x).symlink_to(os.readlink(x))
        elif x.exists():at(x).mkdir(exist_ok=True)
    for p in ('/usr/lib/x86_64-linux-gnu','/usr/lib64','/usr/lib/locale','/usr/bin/setpriv'):
        if Path(p).exists():bind(p,run=True)
    for p in ('/etc/ld.so.cache','/etc/nsswitch.conf','/etc/passwd','/etc/group','/etc/os-release'):
        if Path(p).is_file():bind(p)
    for p in ('/dev/null','/dev/zero','/dev/random','/dev/urandom'):bind(p,dev=True)
    at('/proc').mkdir();mnt('proc',at('/proc'),'proc',2|4|8)
    at('/tmp').mkdir();mnt('tmpfs',at('/tmp'),'tmpfs',2|4|8,'mode=1777,size=256m')
    for p in (venv/'pyvenv.cfg',venv/'lib/python3.11/site-packages',pybase/'lib',venv/'bin/python',venv/'bin/python3',venv/'bin/python3.11',pybase/'bin/python3.11'):bind(p,run=True)
    std=pybase/'lib/python3.11/site-packages'
    if std.is_dir():
        e=at('/empty-base');e.mkdir();mnt(e,at(std),None,4096);mnt(None,at(std),None,4096|32|1|2|4|8)
    for k in (IN if role=='custody'else IDENT):bind(cfg['inputs'][k],'/in/'+k)
    for k in CODE:bind(code/k,'/code/'+k)
    bind(claim,'/in/claim.json');bind(adpath,'/in/admission.json')
    if role=='custody':
        bind(cfg['native'],'/native');at('/oldN').mkdir()
        for c,p in cfg['oldN'].items():
            if Path(p).is_file():bind(p,'/oldN/'+c+'.npy')
    bind(base/('pack' if role=='custody' else 'identity-witness'),'/out',w=True)
    class Attr(ctypes.Structure):_fields_=[(n,ctypes.c_uint64)for n in('attr_set','attr_clr','propagation','userns_fd')]
    v=Attr(7,0,0,0);ck(lib.syscall(442,-100,os.fsencode(root),0,ctypes.byref(v),ctypes.sizeof(v))==0,'ROOT_READONLY')
    os.chroot(root);os.chdir('/')
    env={'PATH':'/usr/bin:/bin','HOME':'/nonexistent','LANG':'C.UTF-8','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
    file=('/code/test_custody.py' if synthetic else ('/code/custody_actor.py' if role=='custody'else '/code/custody_namespace.py'))
    args=['--isolated',role] if synthetic else (['_witness'] if role=='witness'else [])
    os.execve('/usr/bin/setpriv',['setpriv','--no-new-privs','--bounding-set=-all','--inh-caps=-all','--ambient-caps=-all',str(venv/'bin/python'),'-B',file,*args],env)
def once(cfgpath,adpath,adsha,synthetic):
    cfg=config(cfgpath);code=Path(cfg['code'])
    if not synthetic:
        ck(REAL.parent.is_dir()and REAL.parent.resolve()==REAL.parent,'CUSTODY_ROOT');base=REAL
    else:base=Path(tempfile.mkdtemp(prefix='task023a-isolation-toy-'))/'one'
    bare(cfg,synthetic,base,code,adpath,adsha)
    ck(config(adpath)['config_sha256']==hs(cfgpath),'ROLE_MAPPING_PIN')
    base.mkdir(mode=0o700,exist_ok=False)
    for d in ('pack','custody-root','witness-root','identity-witness'):(base/d).mkdir(mode=0o700)
    t=timer();claim=record(base/'claim.json',dict(schema='task023a-custody-claim-v1',role='task023a-custodian',attempt=1,official_score_attempts=0,config_sha256=hs(cfgpath),admission_sha256=adsha,time_utc=t,synthetic=synthetic));res={}
    try:
        for role in ('custody','witness'):
            # Witness is a separate actor in the same claim, no access to pack, native data, scores or image roles.
            argv=['unshare','--user','--map-root-user','--mount','--net','--pid','--fork','--kill-child','--propagation','private','/usr/bin/python3','-B',str(Path(__file__).resolve()),'_ns',str(cfgpath),str(adpath),str(base),role,str(int(synthetic))]
            with (base/(role+'.stdout')).open('xb')as out,(base/(role+'.stderr')).open('xb')as err:
                sub=subprocess.run(argv,stdin=subprocess.DEVNULL,stdout=out,stderr=err,close_fds=True)
            for x in ('stdout','stderr'):(base/(role+'.'+x)).chmod(0o400)
            res[role]={'rc':sub.returncode,'stdout_sha256':hs(base/(role+'.stdout')),'stderr_sha256':hs(base/(role+'.stderr'))}
            if sub.returncode!=0:break
        if (not synthetic) and len(res)==2 and all(z['rc']==0 for z in res.values()):
            try:
                w=config(base/'witness.stdout');cp=config(base/'pack/custody-audit.json')
                ck(w['status']=='PASS' and w['script_sha256']==config(adpath)['witness_sha256'] and w['counts']['objects']==699 and w['counts']['view_bindings']==120 and w['counts']['views']==8388 and w['pixel_files_read']==w['score_calls']==0,'INDEPENDENT_REVIEW_SHAPE')
                ck(set(w['classes'])==set(cp['identity'])==set(CL) and all(w['classes'][c]['id_label_sequence_sha256']==cp['identity'][c]['id_label_sequence_sha256'] and all(w['classes'][c][k]==cp['identity'][c][k] for k in ('objects','normal','abnormal')) for c in CL),'INDEPENDENT_IDENTITY_DIVERGED')
                # Preserve author-provided witness stdout byte-exact (private path and per-row data are absent).
                shutil.copyfile(base/'witness.stdout',base/'identity-witness/identity-witness.json');(base/'identity-witness/identity-witness.json').chmod(0o400)
                res['identity_comparison']={'rc':0,'classes':10,'rows':699}
            except (Error,ValueError,KeyError,OSError) as e:
                res['identity_comparison']={'rc':2,'reason':str(e) if type(e)is Error else type(e).__name__}
    finally:
        for z in ('pack','identity-witness'):(base/z).chmod(0o500)
        done=len(res)==(2 if synthetic else 3) and all(z['rc']==0 for z in res.values())
        receipt={'schema':'task023a-custody-terminal-v1','status':'BOTH_ACTORS_EXIT0_AWAIT_INDEPENDENT_REVIEW' if done else'STOP_RETAIN_NO_RETRY','start_utc':t,'end_utc':timer(),'claim_sha256':claim,'admission_sha256':adsha,'roles':res,'actual_score':0,'new_inference':0,'synthetic':synthetic}
        for dst,k in [('pack/labels.json','labels'),('pack/custody-audit.json','source_audit'),('identity-witness/identity-witness.json','identity_witness')]:
            p=base/dst;receipt[k+'_sha256']=hs(p)if p.is_file()else None
        print(receipt['status'],record(base/'terminal.json',receipt),flush=True)
    return 0 if done else 1
if __name__=='__main__':
    try:
        if sys.argv[1:]==['_witness']:
            check_role('witness');os.execv(sys.executable,[sys.executable,'-I','-B','/code/identity_witness.py','--admitted-custody-child'])
        elif len(sys.argv)==7 and sys.argv[1]=='_ns':
            namespace(Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]),sys.argv[5],bool(int(sys.argv[6])))
        elif len(sys.argv)==5 and sys.argv[1]in('synthetic','real-once'):
            sys.exit(once(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],sys.argv[1]=='synthetic'))
        else:raise Error('ARGS')
    except Error as e:print(str(e),file=sys.stderr);sys.exit(2)
