"""Verify real operator pipe disposition using only a toy, network-isolated subprocess."""
from pathlib import Path
import sys,os,json,stat
import operator_v2 as op
import recovery_worker as W
base=Path(sys.argv[1]);base.mkdir(exist_ok=False);lane=base/'lanes';phase=lane/'metadata';phase.mkdir(parents=True)
w=phase/'wrapper.py'
w.write_text("""import os,sys,stat
assert os.getpid()==1 and os.readlink('/proc/self/fd/0')=='/dev/null'
assert stat.S_ISFIFO(os.fstat(1).st_mode) and stat.S_ISFIFO(os.fstat(2).st_mode)
print('toy-private-stdout-pipe',flush=True);print('toy-private-stderr-pipe',file=sys.stderr,flush=True)
""")
cfg=phase/'launcher.json';W.put(cfg,{'synthetic_transport_only':True});pub=base/'publication.json';W.put(pub,{'synthetic_transport_only':True})
W.put(base/'operator-configured.json',{'configs':{'metadata':W.hs(cfg)},'auth_receipt_sha256':W.hs(pub)})
o=op.restricted(base,lane,'metadata','--synthetic-transport-only')
assert o.read_bytes()==b'toy-private-stdout-pipe\n' and (base/'metadata.stderr.log').read_bytes()==b'toy-private-stderr-pipe\n'
W.put(base/'transport-receipt.json',{'status':'PASS_EXACT_OPERATOR_PRIVATE_PIPE_TRANSPORT','stdout_fifo':True,'stderr_fifo':True,'stdin_null':True,'existing_operator_source_sha256':W.hs(Path(op.__file__)),'positive_mock_only':True,'scientific_attempts':0,'recovery_events':0,'real_rgb_labels_masks_or_scores':False,'utc':W.now()})
print('TRANSPORT_PASS',W.hs(base/'transport-receipt.json'))
