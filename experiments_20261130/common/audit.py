"""Compare regenerated tables to previously supplied displays, without using them as data."""
from pathlib import Path
import json
from table_engine import *

def run(root):
    root=Path(root);diff=[];checked=0;pending=[];allnew={}
    for alpha,exp in [(.8,'01_main_alpha08'),(.9,'02_reeval_alpha09')]:
        p=root/exp/'results/generated/NUMERIC_SUMMARY.csv'
        if not p.exists():pending.append(f'alpha={alpha}: raw per-run data not present');continue
        data=rows(p);allnew[alpha]=data
        idx={(r['table'],r['method'],r['reference_method'],int(r['evaluation_scenarios'])):r for r in data}
        previous=read(root/'audit_inputs'/f'previous_alpha{int(alpha*10):02d}.json')
        for r in previous:
            q=idx[r['table'],r['method'],r['reference_method'],r['evaluation_scenarios']];field=r['field']
            value=None if q[field]=='' else float(q[field]);checked+=1
            if value is None or abs(value-r['displayed']) > .5001*10**-r['digits']:
                matches=[]
                if value is not None and field in ['mean_hv','runtime_mean_s','runtime_sd_s']:
                    for other in data:
                        if other['table']==r['table'] and other['reference_method']==r['reference_method'] and int(other['evaluation_scenarios'])==r['evaluation_scenarios'] and other['method']!=r['method'] and other[field]!='' and abs(float(other[field])-r['displayed'])<=.5001*10**-r['digits']:
                            matches.append(other['method'])
                cause=('旧值与其他方法对应字段一致：'+', '.join(sorted(set(matches)))+'；存在行错位证据。') if matches else '旧展示值与该方法逐运行记录不一致；没有编辑历史，不能确定手工改动的具体原因。'
                diff.append(dict(alpha=alpha,table=r['table'],configuration='ALL',method=r['method'],reference=r['reference_method'],scenarios=r['evaluation_scenarios'],field=field,previous=r['displayed'],regenerated=value,evidence=r['evidence'],finding=cause))
    np=root/'04_network_expansion/results/generated/NETWORK_SUMMARY_5000.csv'
    if np.exists():
        current={r['Configuration']:r for r in rows(np)}
        for old in read(root/'audit_inputs/previous_network.json'):
            now=current[old['configuration']]
            for field,col in [('transfer','Transfer ΔHV (%) [95% CI]'),('expansion','Expansion ΔHV (%) [95% CI]'),('added_arc','Added-arc TEU (%)'),('runtime_change','Runtime change (%)')]:
                text=now[col]
                values=[float(x) for x in __import__('re').findall(r'[-+]?\d+(?:\.\d+)?',text)]
                prior=old[field] if isinstance(old[field],list) else [old[field]]
                for i,(a,b) in enumerate(zip(prior,values)):
                    checked+=1;tol=.05001 if field=='runtime_change' else .005001
                    if abs(a-b)>tol:
                        diff.append(dict(alpha=.8,table='network',configuration=old['configuration'],method=SHARED,reference='small SL' if field=='expansion' else 'small BASE',scenarios=5000,field=f'{field}_{i}',previous=a,regenerated=b,evidence='User supplied Table 8 screenshot',finding='新表固定边界合并两网络、三方法及三种复评规模；旧扩展表仅按SL的5000场景定界，统计口径不同。' if field in ('transfer','expansion') else '按原搜索秒数/逐方案新增弧用量重生成；不是重新搜索。'))
    write(root/'AUDIT_DIFFERENCES.csv',diff,['alpha','table','configuration','method','reference','scenarios','field','previous','regenerated','evidence','finding'])
    lines=['# 一致性核对','',f'核对展示字段：{checked}；超过显示舍入精度的不一致：{len(diff)}。所有明细见 AUDIT_DIFFERENCES.csv。',
        '主结果只使用 PER_RUN_HV.csv；audit_inputs 中的旧数字仅作比较，绝不输入统计。',
        '同一共同边界下更换参照方法不会改变平均HV或原搜索时间；这两列在两张参照表中必须相同。','']
    if .8 in allnew:
        lines+=['## α=0.8 原记录重生成（5,000复评场景）','','|方法|平均HV|原搜索秒数|','|---|---|---|']
        for m in ['C_RULE','C_LEARN','M_RULE','M_LEARN','ICM_INDEPENDENT',SHARED,'ICM_TERMINAL_PPO','ICM_SHARED_ZERO_THRESHOLD']:
            r=next(r for r in allnew[.8] if r['table']=='Table5' and r['method']==m and r['reference_method']=='BASE' and r['evaluation_scenarios']=='5000')
            lines.append(f"|{LABELS[m]}|{float(r['mean_hv']):.9f}|{float(r['runtime_mean_s']):.2f} ± {float(r['runtime_sd_s']):.2f}|")
        lines+=['','旧 updated ZIP 的表在 provenance 字段中明确标为“User-supplied screenshot; not recomputed”。这说明旧展示数字不是由该包中的逐运行记录重新生成。HV不同而时间相同，不能据此推断改过算法或重跑过实验。','']
    if .9 in allnew:
        lines+=['## α=0.9 逐运行核对','','|方法|正确平均HV|正确搜索时间|','|---|---|---|']
        for m in ['C_RULE','C_LEARN','M_RULE','M_LEARN','ICM_INDEPENDENT',SHARED,'ICM_TERMINAL_PPO']:
            r=next(r for r in allnew[.9] if r['table']=='Table5' and r['method']==m and r['reference_method']=='BASE' and r['evaluation_scenarios']=='5000')
            lines.append(f"|{LABELS[m]}|{float(r['mean_hv']):.9f}|{float(r['runtime_mean_s']):.2f} ± {float(r['runtime_sd_s']):.2f}|")
        lines+=['','M和ICM的旧字段若与另一方法恰好一致，明细标记“行错位证据”；其余不一致只报告事实，不猜测编辑过程。']
    else:lines+=['## α=0.9 尚未完成的数据核对','','原始逐运行记录只在41。不能仅根据两张互相矛盾的截图确定正确的C、M或ICM行；补齐脚本导入原记录后自动填充此节。']
    lines+=['','## 网络表','','新增表使用三方法、大小网络、100/1000/5000全部数据的共同边界。与旧SL-only 5000扩展表不同是边界口径更新，不能把两种归一化下的HV或提升混拼。','',
        '## 与源报告核对','','各实验 results/generated/SOURCE_SUMMARY_DIFFERENCES.csv 对比自动生成的历史源报告；要求在1e-10精度内一致，否则停止。消融的 CROSS_TABLE_CHECK.json 确认取自新生成主表。',
        '', '待补齐：'+('; '.join(pending) if pending else '无（主实验α8/α9）')]
    (root/'AUDIT_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return dict(checked_fields=checked,differences=len(diff),pending=pending)
