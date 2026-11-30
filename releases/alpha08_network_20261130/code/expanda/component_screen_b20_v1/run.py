from common import *

def completed(folder,sha):
    p=folder/'RUN_COMPLETE.json'
    if not p.exists():return None
    r=read_json(p)
    if not r['completed'] or r['plan_sha256']!=sha:raise ValueError(f'Run belongs to different plan: {p}')
    if r.get('feedback_sha256') and digest(folder/'DATA.json')!=r['feedback_sha256']:raise ValueError('Stored labels changed')
    return r
