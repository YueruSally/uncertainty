#!/usr/bin/env python3
"""Read-only status of network expansion and the two newly authorized studies."""
from phase2_common import *
import argparse

def snapshot():
    print('\n'+('='*100)+'\nUTC: '+stamp(),flush=True)
    roots=[('网络 S0/S7/S10',DIAG/'ccp_alpha08_network_scale_s0_s7_s10_v1'),
           ('CV 第二阶段',DIAG/'ccp_cv_s0_p80_stage2_v1'),
           ('置信水平：共享监督 SL',DIAG/'ccp_confidence_grid_shared_sl_phase2_v1')]
    for label,root in roots:
        print('\n【'+label+'】\n'+str(root),flush=True)
        if not (root/'STATUS.json').exists():print('尚无状态文件');continue
        try:s=read(root/'STATUS.json')
        except (OSError,ValueError) as exc:print('无法读取状态：',exc);continue
        print('阶段：',s.get('stage'),'| 全部完成：',s.get('completed'),'| 进度：',s.get('done'),'/',s.get('total'))
        if s.get('error'):print('错误：',s['error'])
        if (root/'CURRENT_VARIANT.json').exists():
            v=read(root/'CURRENT_VARIANT.json');print('当前组合：',v.get('variant'),'| 顺序：',v.get('variant_index'),'/',v.get('variants_total'))
        if s.get('updated_utc'):
            age=(datetime.now(timezone.utc)-datetime.fromisoformat(s['updated_utc'])).total_seconds()/60
            print('状态距今：',round(age,2),'分钟')
        eta=s.get('estimated_remaining_stage_hours')
        if eta is not None:print(f'当前阶段剩余估计：{eta*60:.1f} 分钟；不是整轮剩余时间。')
        if (root/'ESTIMATE.json').exists():
            est=read(root/'ESTIMATE.json');h=est.get('estimated_remaining_variant_hours')
            if h is not None:print(f'其余组合估计：{h:.2f} 小时（上次组合完成时的外推；不含最后鲁棒有效点统计）。')
        if (root/'LATEST_REPORT.json').exists():print('最新报告：',read(root/'LATEST_REPORT.json'))
        if s.get('reports'):print('正式报告：',s['reports'])
        pids=[s.get('pid')]+[x.get('pid') for x in s.get('running',[])];pids=[str(x) for x in pids if x]
        if pids and not s.get('completed'):
            subprocess.run(['ps','-p',','.join(pids),'-o','pid,ppid,stat,etime,time,pcpu,pmem,args'])
            for x in s.get('running',[]):
                print('工作日志：',x.get('log'))
        for ep in root.glob('variants/*/evaluation/*/PROGRESS.json'):
            try:
                if (datetime.now(timezone.utc)-datetime.fromisoformat(read(ep)['updated_utc'])).total_seconds()<60:
                    v=read(ep);print('正在复评：',v['instance'],v['done'],'/',v['total'])
            except (OSError,ValueError):pass
    print('\nCtrl+C 只退出监控，后台实验继续。',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');ap.add_argument('--interval',type=int,default=10);a=ap.parse_args()
    try:
        while True:
            snapshot()
            if not a.watch:break
            time.sleep(max(2,min(60,a.interval)))
    except KeyboardInterrupt:print('\n已退出监控。')
