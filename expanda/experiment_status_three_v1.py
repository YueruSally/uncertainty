#!/usr/bin/env python3
"""Read-only monitoring: network scale, CV stage one, confidence stage one."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

EXP = Path(__file__).resolve().parent
DIAG = EXP/'transformer_ppo_runs/diagnostics'
TARGETS = (
    ('扩大网络 S0/S7/S10', 'ccp_alpha08_network_scale_s0_s7_s10_v1', 'network_scale_p80_v1/entry.py'),
    ('CV 第一阶段', 'ccp_cv_s0_p80_stage1_v1', 'cv_sensitivity_s0_p80_v1/stage1.py'),
    ('置信水平 第一阶段', None, 'confidence_grid_stage1_v1/audit.py'),
)


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}


def process_table():
    result = {}
    raw = subprocess.check_output(['ps', '-eo', 'pid=,ppid=,stat=,etime=,args='], text=True)
    for line in raw.splitlines():
        vals = line.split(None, 4)
        if len(vals) < 5:
            continue
        pid, ppid = int(vals[0]), int(vals[1])
        r = dict(pid=pid, ppid=ppid, state=vals[2], elapsed=vals[3], command=vals[4], ticks=None)
        try:
            fields = (Path('/proc')/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()
            r.update(ticks=int(fields[11])+int(fields[12]), start_ticks=fields[19])
            r['command'] = (Path('/proc')/str(pid)/'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except (OSError, IndexError):
            pass
        result[pid] = r
    return result


def descendants(processes, suffix):
    ids = {pid for pid,r in processes.items() if any(x.endswith(suffix) for x in r['command'].split())}
    while True:
        extra = {pid for pid,r in processes.items() if r['ppid'] in ids}
        if extra <= ids:
            return [processes[pid] for pid in sorted(ids)]
        ids |= extra


class Ledger:
    """Incremental read, deduplicating retries; never modifies the evaluation log."""
    def __init__(self):
        self.offset = 0
        self.seen = set()
        self.work = 0

    def sample(self, root):
        path = root/'EVALUATION_LEDGER.jsonl'
        try:
            if path.stat().st_size < self.offset:
                self.__init__()
            with path.open('rb') as f:
                f.seek(self.offset)
                while True:
                    line = f.readline()
                    if not line or not line.endswith(b'\n'):
                        break
                    self.offset = f.tell()
                    try:
                        r = json.loads(line)
                        key = (r['instance'], r['setting'], r['decision'])
                        if key not in self.seen:
                            self.seen.add(key)
                            self.work += int(r['scenarios'])
                    except (ValueError, KeyError):
                        continue
        except OSError:
            return None
        return self.work


def snapshot(ledger):
    roots = []
    for _, name, _ in TARGETS:
        if name:
            roots.append(DIAG/name)
        else:
            candidates = sorted(p for p in DIAG.glob('confidence_grid_stage1_*') if p.is_dir())
            roots.append(candidates[-1] if candidates else None)
    cvroot = roots[1]
    packets = list((cvroot/'instances').glob('*/INPUTS.json'))
    # Per instance: original100 reproduction + baseline and 8 perturbed5000 packs.
    expected = sum(len(read(p).get('decisions', [])) for p in packets) * (100+9*5000) if len(packets)==2 else None
    return dict(now=time.monotonic(), utc=datetime.now(timezone.utc), roots=roots,
        processes=process_table(), cv_work=ledger.sample(cvroot), cv_total=expected,
        states=[read(r/'STATUS.json') if r else {} for r in roots])


def duration(seconds):
    return f'{seconds/60:.1f} 分钟' if seconds < 3600 else f'{seconds/3600:.2f} 小时'


def tail(path):
    try:
        with path.open('rb') as f:
            f.seek(max(0, path.stat().st_size-2500))
            return f.read().decode(errors='replace').splitlines()[-2:]
    except OSError:
        return []


def show(current, previous):
    print('\n'+'='*90+'\n监控时间（UTC）：'+current['utc'].isoformat(timespec='seconds'), flush=True)
    for i, (label, _, suffix) in enumerate(TARGETS):
        root = current['roots'][i]
        ps = descendants(current['processes'], suffix)
        print('\n【'+label+'】', flush=True)
        if root is None or not root.exists():
            print('尚未找到默认输出目录。', '发现相关进程，请核对自定义输出路径。' if ps else '未发现相关进程。')
            continue
        s = current['states'][i]; complete = read(root/'COMPLETE.json'); stop = read(root/'STOP.json')
        finished = complete.get('completed') is True or s.get('completed') is True
        failed = bool(stop) or s.get('stage') == 'stopped'
        print('目录：',root)
        if i == 2:
            print('阶段：', '第一阶段检查完成，等待主方法确认' if finished else
                  '第一阶段检查停止' if failed else '第一阶段检查中' if ps else '未确认完成且未发现检查进程')
            print('0.5/1及其他组合的训练、搜索：本轮尚未启动；不适用运行中ETA。')
            if not finished and not failed and ps:
                milestones = [p for p in ('SL_PPO_PAIRED.csv','FINAL_FRONTS.csv','SAVED_ARRAY_SCHEMA.csv',
                    'TRAINING_EVIDENCE.json','TRAINING_TIME_ESTIMATES.csv','SEARCH_TIME_ESTIMATES.csv','PROVENANCE.json') if (root/p).exists()]
                print('已生成：', ', '.join(milestones) or '仍在读取前置记录')
        else:
            print('阶段：',s.get('stage','尚无状态记录'),'| 完成：',finished)
            print('进度：',s.get('done','—'),'/',s.get('total','—'))
            print('当前：', ' '.join(str(s.get(k,'')) for k in ('configuration','instance','network','scenario_group','setting')).strip())
            if s.get('plans_total') is not None:
                print('当前包方案数：',s.get('plans_done'),'/',s['plans_total'])
            if finished:
                print('剩余：0；'+('网络实验完成。' if i==0 else '仅CV第一阶段完成；第二阶段尚待确认。'))
            elif failed:
                print('已停止，暂不能估计完成时间。')
            elif not ps:
                print('未发现匹配的实验进程，不能沿用旧ETA；请检查日志。')
            elif i == 0:
                eta=s.get('estimated_remaining_stage_hours')
                print('状态记录的当前阶段ETA：', duration(float(eta)*3600) if eta is not None else '暂无')
                print('仅当前阶段；搜索后仍需最终解复评与汇总。')
            else:
                work,total=current['cv_work'],current['cv_total']
                print('已记录方案×场景评价量：',work,'/',total)
                if previous and work is not None and previous['cv_work'] is not None and total is not None:
                    dt=current['now']-previous['now'];dw=work-previous['cv_work']
                    if dw>0 and dt>0 and work<total:
                        print('按本次观察速度估计复评剩余：',duration((total-work)*dt/dw),'（不含最终汇总，随方案规模/负载变化）')
                    elif work>=total:
                        print('方案评价量已齐，等待校验/汇总；暂无可靠汇总ETA。')
                    else:
                        print('本次观察没有新增完成方案，暂不估算；请结合进程活动与日志。')
                else:
                    print('复评ETA：等待下一次观测，或尚未生成两个实例的输入包。')
        if s.get('updated_utc'):
            try:
                age=(current['utc']-datetime.fromisoformat(s['updated_utc'])).total_seconds()
                print('状态距今未更新：',duration(max(0,age)))
                if age>180 and not finished:print('状态已超过3分钟未更新，旧ETA可能失效；CPU活动不等于已完成进度。')
            except ValueError:pass
        if s.get('error') or stop.get('error'):print('错误：',s.get('error') or stop.get('error'))
        result=s.get('results') or s.get('reports') or complete.get('results') or complete.get('reports')
        if result:print('报告：',result)
        if i==2 and finished:print('报告：',root/'REPORT.txt','\n预计耗时：',root/'TRAINING_TIME_ESTIMATES.csv','和 SEARCH_TIME_ESTIMATES.csv')
        if ps and not finished:
            print('PID | PPID | 状态 | 已运行 | 最近观察CPU（单核100%） | 输出位置')
            for r in ps:
                old=previous['processes'].get(r['pid'],{}) if previous else {};cpu='待观测'
                if r.get('ticks') is not None and old.get('ticks') is not None and r.get('start_ticks')==old.get('start_ticks'):
                    seconds=(r['ticks']-old['ticks'])/os.sysconf('SC_CLK_TCK')
                    cpu=f"{100*seconds/(current['now']-previous['now']):.1f}%"
                try:fd=os.readlink(f"/proc/{r['pid']}/fd/1")
                except OSError:fd='不可读取'
                print(r['pid'],r['ppid'],r['state'],r['elapsed'],cpu,fd,sep=' | ')
        logs=sorted((root/'logs').glob('driver_*.log'),key=lambda p:p.stat().st_mtime) if i==0 else (
             sorted(DIAG.glob('cv_s0_p80_stage1_*.log'),key=lambda p:p.stat().st_mtime) if i==1 else [])
        if logs and not finished:
            print('最近日志：',logs[-1])
            for line in tail(logs[-1]):print(line[:700])
    print('\n只读监控；Ctrl+C 只退出本窗口，不影响实验。',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--once',action='store_true',help='观察一个时间间隔后输出一次')
    p.add_argument('--interval',type=float,default=10.)
    args=p.parse_args();ledger=Ledger()
    try:
        previous=snapshot(ledger)
        if not args.once:show(previous,None)
        else:print(f'只读观察 {max(1,args.interval):g} 秒，检查实际CPU活动和评价进度……',flush=True)
        while True:
            time.sleep(max(1,args.interval))
            current=snapshot(ledger);show(current,previous);previous=current
            if args.once:break
    except KeyboardInterrupt:print('\n已退出监控；实验进程未被修改。')


if __name__=='__main__':main()
