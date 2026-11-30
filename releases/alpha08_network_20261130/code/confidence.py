"""Confidence-grid code entry. No experiment starts without an explicit command."""
import argparse, os, subprocess, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description='Shared SL confidence-grid program; results not included.')
    p.add_argument('--check',action='store_true',help='Imports only, no sampling/training/search')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--run',action='store_true',help='Start a NEW output experiment; potentially several days')
    p.add_argument('--parent',type=Path); p.add_argument('--audit',type=Path); p.add_argument('--out',type=Path)
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    a=p.parse_args(); env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(HERE))
    phase=HERE/'expanda/sensitivity_phase2_v1'
    if a.check:
        statements=[
            "from runtime import search_runtime; p=search_runtime(); import collection, data, training, worker; assert callable(collection.work) and callable(training.fit); print('Collection/training/search imports OK')",
            "import sys; sys.path.insert(0,"+repr(str(phase))+"); from evaluation import runtime; np,ev,hv,full,inv,io=runtime(); assert callable(io.load_scenarios) and callable(inv.validate_decision); print('Final-front evaluation imports OK')"]
        for s in statements: subprocess.run([sys.executable,'-B','-c',s],cwd=HERE,env=env,check=True)
        return
    if not (a.run or a.prepare_only): p.print_help(); return
    if not all((a.parent,a.audit,a.out)): p.error('--parent, --audit, --out are required')
    if a.out.exists(): p.error('Choose a NEW output directory; existing studies are not resumed by this release entry')
    cmd=[sys.executable,'-B','-u',str(phase/'phase2.py'),'--study','confidence','--parent',str(a.parent.resolve()),
         '--audit',str(a.audit.resolve()),'--out',str(a.out.resolve()),'--workers',str(a.workers)]
    if a.prepare_only: cmd.append('--prepare-only')
    subprocess.run(cmd,cwd=HERE,env=env,check=True)
if __name__=='__main__': main()
