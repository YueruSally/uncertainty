#!/usr/bin/env python3
"""Host entry for the complete, self-contained Linux research environment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
NAMES = {
 'main':'ccp_alpha08_portable_main', 'standard':'ccp_standard_nsga2_portable',
 'network':'ccp_alpha08_network_scale_portable', 'network_standard':'ccp_standard_nsga2_network_scale_portable',
 'cv_stage1':'ccp_cv_portable_stage1', 'cv':'ccp_cv_portable_stage2',
 'confidence_audit':'confidence_portable_audit', 'confidence':'ccp_confidence_portable_phase2',
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=('verify','build','check','main','standard','network','cv','confidence','report','all','status'))
    ap.add_argument('--work',type=Path,default=HERE/'work/reproduction')
    ap.add_argument('--workers',type=int,choices=(1,2),default=1)
    ap.add_argument('--reference-parent',action='store_true',help='Use the packaged completed P80 baseline rather than a new main run')
    ap.add_argument('--resume',action='store_true',help='Explicitly reuse a matching partial run in this work directory')
    a=ap.parse_args();config=json.loads((HERE/'REPOSITORY.json').read_text())
    image='uncertainty-full:'+config['source_commit'][:12]
    if a.command=='verify':
        subprocess.run([sys.executable,'-B',str(HERE/'verify.py'),'--package',str(HERE)],check=True);return
    if a.command=='build':
        subprocess.run(['docker','build','--platform','linux/amd64','-t',image,str(HERE)],check=True);return
    work=a.work.resolve()
    if work==HERE or any(work==HERE/n or (HERE/n) in work.parents for n in ('repository','external','results')):
        ap.error('Use a separate work directory, never source data')
    if a.command=='status':
        for key in NAMES:
            f=work/key/'STATUS.json'
            print('\n['+key+']')
            print(f.read_text() if f.exists() else 'Not started')
        return
    work.mkdir(parents=True,exist_ok=True)
    argv=['docker','run','--rm','--platform','linux/amd64','--init']
    for key,name in NAMES.items():
        folder=work/key;folder.mkdir(exist_ok=True)
        argv += ['--mount','type=bind,source='+str(folder)+',target='+config['diagnostics_absolute']+'/'+name]
    reports=work/'reports';reports.mkdir(exist_ok=True)
    argv += ['--mount','type=bind,source='+str(reports)+',target='+config['expanda_absolute']+'/portable_reports']
    argv += [image,a.command,'--workers',str(a.workers)]
    if a.reference_parent:argv.append('--reference-parent')
    if a.resume:argv.append('--resume')
    print('Work directory:',work,flush=True)
    subprocess.run(argv,check=True)


if __name__=='__main__':main()
