"""Two nested cargo draws, aligned networks, fixed paths and exact common draws."""
from network_common import *
from dataclasses import asdict
import copy
import random
import subprocess


def prepare_inputs(root, parent, profile):
    from worker08 import runtime
    p=runtime();p.torch.set_num_threads(1)
    b,np=p.base,p.np
    require((b.CROSSOVER_RATE,b.MUTATION_RATE)==(.90,.15),'Frozen operator probabilities differ')
    p.SharedPolicy(root/'shared_model')  # Verify the frozen checkpoint really loads before any search.
    n=load('network_scale_original_inputs',EXP/'network_transfer_b5000_v1/inputs.py')
    assets=EXP/'network_transfer_b5000_v1/assets'
    manifest=read(assets/'ALIGNMENT.json')
    books={'small':root/'inputs/networks/small.xlsx','large':root/'inputs/networks/large.xlsx'}
    sources={'small':assets/'small_aligned.xlsx','large':EXP/'formal_icm_s0_v1/assets/data/data_expanded.xlsx'}
    verify({str(assets/'original_small.xlsx'):manifest['source_file_sha256'],
            str(sources['small']):manifest['aligned_file_sha256'],str(sources['large']):manifest['expanded_sha256']})
    for net in books:n.copy_frozen(sources[net],books[net])
    b.BORDER_EVENT_DEFINITIONS=b.load_border_event_definitions(b.DEFAULT_BORDER_EVENT_DATA_FILE)
    small,_=n.network(b,books['small'],profile)
    caps,bg=dict(b.BORDER_CAPACITY),dict(b.BACKGROUND_FLOW)
    large,_=n.network(b,books['large'],profile)
    require((len(set(small[0])),len(small[5]),len(set(large[0])),len(large[5]))==(38,708,54,978),'Network sizes differ')
    require(all(b.BORDER_CAPACITY.get(k)==v for k,v in caps.items()),'Common capacities differ')
    require(all(b.BACKGROUND_FLOW.get(k,0)==v for k,v in bg.items()) and
            all(bg.get(k)==v for k,v in manifest['background_flow_TEUday'].items()),'Common backgrounds differ')
    arcs={(a.from_node,a.to_node,a.mode):asdict(a) for a in large[5]}
    require(all(arcs.get((a.from_node,a.to_node,a.mode))==asdict(a) for a in small[5]),'Common arcs differ')
    tt={(a.from_node,a.to_node,a.mode):asdict(a) for a in large[6]}
    require(all(tt.get((a.from_node,a.to_node,a.mode))==asdict(a) for a in small[6]),'Common timetables differ')
    require(all(large[13].get(k)==v for k,v in small[13].items()),'Common transfer rules differ')
    # Retain the original experiment's eligible OD scope, not its single fixed cargo set.
    original_nodes=set(small[0])-{'Shanghai','Ningbo'}
    common=[a for a in large[7] if a.origin in original_nodes and a.destination in original_nodes]
    require(len(common)==30,'Original common-OD batch pool changed')
    od_pool=[list(od) for od in sorted({(a.origin,a.destination) for a in common})]
    template=read(EXP/'formal_icm_s0_v1/assets/search_instances/prescreen-search-S0-001.json')
    from transformer_ppo.instance_catalog import _batches
    known={e['batch_signature'] for e in parent['training_entries']}
    known.update(e['batch_signature'] for es in parent['tables'].values() for e in es)
    mothers=[]
    for rep in (1,2):
        seed=482800000+rep
        batches=_batches(large[7],od_pool,50,1.,seed,'train',
                         template['release_time_definition']['maximum_h'],template['release_time_definition']['step_h'])
        rows=[asdict(x) for x in batches]
        freeze(root/'inputs'/f'cargo_draw_{rep:03d}.json',dict(instance_seed=seed,batches=rows,
            generator='Frozen transformer_ppo.instance_catalog._batches',od_pool=od_pool,
            split='train',window_multiplier=1.,quantity_definition=template['quantity_definition'],
            release_time_definition=template['release_time_definition'],
            scale_prefixes={'S0':20,'S7':30,'S10':50},new_demand=True))
        mothers.append(batches)
    require(canonical([asdict(x) for x in mothers[0]])!=canonical([asdict(x) for x in mothers[1]]),'Duplicate cargo draws')
    rows_paths=[];rows_overlap=[];feasibility=[];draw_checks=[];entries=[]
    started=time.monotonic()
    for ci,(cfg,count) in enumerate(CONFIGS):
        for rep,mother in enumerate(mothers,1):
            index=ci*2+rep-1;pair=f'network-p80-{cfg}-{rep:03d}'
            batch_list=mother[:count]; signature=canonical([asdict(x) for x in batch_list])
            require(signature not in known,'New demand duplicates training/validation or another instance');known.add(signature)
            path_seed=483800001+index;optseed=484800001+index
            fresh={str(size):485800001+10*index+j for j,size in enumerate(SIZES)}
            ld,delay=n.network(b,books['large'],profile)
            master=b.build_scenario_set(ld[5],delay,100,optseed,stochastic=True,
                border_event_definitions=b.BORDER_EVENT_DEFINITIONS,**n.scenario_kwargs(profile))
            paths_by_net={}
            for net in ('small','large'):
                status(root,'preflight_paths',configuration=cfg,instance=pair,network=net,
                       done=len(entries),total=12,new_searches=0)
                data,delay=n.network(b,books[net],profile)
                nodes,regions,_,_,_,aa,timetables,*_=data
                expected=b.build_scenario_set(aa,delay,1,optseed,stochastic=False,
                    border_event_definitions=b.BORDER_EVENT_DEFINITIONS,**n.scenario_kwargs(profile))
                keys=sorted({(a.from_node,a.to_node,a.mode) for a in aa})
                require(all(master.arc_border_event.get(k)==expected.arc_border_event.get(k) for k in keys), 'Border event mapping differs')
                require(all(master.border_event_mean_h.get(k)==v for k,v in expected.border_event_mean_h.items()),'Border event means differ')
                scenarios=b.ScenarioSet(size=100,seed=optseed,stochastic=True,
                    travel_multiplier={k:master.travel_multiplier[k].copy() for k in keys},
                    border_delay_h={k:master.border_delay_h[k].copy() for k in expected.border_delay_h},
                    arc_border_event=expected.arc_border_event,border_event_mean_h=expected.border_event_mean_h)
                folder=root/'inputs'/pair/net;folder.mkdir(parents=True,exist_ok=True)
                n.save_scenarios(np,folder,scenarios);loaded=n.load_scenarios(b,np,folder)
                require(all(np.array_equal(a,master.travel_multiplier[k]) for k,a in loaded.travel_multiplier.items()) and
                        all(np.array_equal(a,master.border_delay_h[k]) for k,a in loaded.border_delay_h.items()),'Shared draws differ')
                draw_checks.append(dict(configuration=cfg,replicate=rep,network=net,scenario_seed=optseed,
                                        scenarios=100,arcs=len(keys),border_events=len(loaded.border_delay_h),exact_match=True))
                timetable=b.build_timetable_dict(timetables);lookup=b.build_arc_lookup(aa)
                pf=folder/'PATHS.json'
                if pf.exists():paths=n.load_paths(b,read(pf),aa)
                else:
                    random.seed(path_seed);np.random.seed(path_seed)
                    paths=b.build_path_library(nodes,regions,aa,batch_list,timetable,lookup)
                    b.sanity_check_path_lib(batch_list,paths);freeze(pf,n.dump_paths(paths))
                    paths=n.load_paths(b,read(pf),aa)
                b.sanity_check_path_lib(batch_list,paths);paths_by_net[net]=paths
                nominal=b.build_expected_value_scenario_set(aa,delay,seed=0,
                    border_event_definitions=b.BORDER_EVENT_DEFINITIONS,border_mean_source=profile['border_mean_source'])
                b.ACTIVE_SCENARIO_SET=nominal;b._PATH_SCENARIO_CACHE={}
                options=b.build_reliable_path_options(batch_list,paths,timetable,data[13],delay,nominal,mode='ev')
                for batch in batch_list:
                    num=len(options.get((batch.origin,batch.destination,batch.batch_id),[]))
                    row=dict(configuration=cfg,replicate=rep,network=net,batch_id=batch.batch_id,
                             origin=batch.origin,destination=batch.destination,quantity_TEU=batch.quantity,
                             ET=batch.ET,LT=batch.LT,valid_paths=num)
                    feasibility.append(row)
                    if not num:
                        freeze(root/'PREFLIGHT_FAILURE.json',dict(reason='No nominal timetable-valid path',batch=row))
                        raise ValueError('No path; no search started: '+str(row))
                freeze(folder/'OPTION_PATH_IDS.json',{str(x.batch_id):[o.path.path_id for o in options[x.origin,x.destination,x.batch_id]] for x in batch_list})
                for od,ps in paths.items():rows_paths.append(dict(configuration=cfg,replicate=rep,network=net,
                    origin=od[0],destination=od[1],paths=len(ps),path_seed=path_seed,path_sha256=digest(pf)))
                e=dict(schema_version=1,instance_id=pair+'-'+net,pair_id=pair,configuration=cfg,network=net,
                    replicate=rep,K=count,deadline_window_alpha=1.,split='topology_transfer',development_role='screen',
                    instance_seed=482800000+rep,path_seed=path_seed,ccp100_seed=optseed,algorithm_seed=SEEDS[0],
                    fresh_seeds=fresh,source_data_sha256=digest(books[net]),batches=[asdict(x) for x in batch_list],
                    workbook=str(books[net]),input_folder=str(folder),path_library_sha256=digest(pf),
                    scenarios_sha256=digest(folder/'SCENARIOS.npz'),scenario_metadata_sha256=digest(folder/'SCENARIOS.json'),
                    batch_signature=signature)
                e['instance_digest']=canonical(e);freeze(root/'instances'/(e['instance_id']+'.json'),e);entries.append(e)
            for od,ps in paths_by_net['small'].items():
                sk={n.path_key(x) for x in ps};lk={n.path_key(x) for x in paths_by_net['large'][od]}
                rows_overlap.append(dict(configuration=cfg,replicate=rep,origin=od[0],destination=od[1],
                    small_paths=len(sk),large_paths=len(lk),common_paths=len(sk&lk),small_retained_fraction=len(sk&lk)/len(sk)))
    # Seeds for distinct instance/size pairs are disjoint; paired networks deliberately share them.
    opts={e['ccp100_seed'] for e in entries};fresh={s for e in entries for s in e['fresh_seeds'].values()}
    old_opts={e['ccp100_seed'] for es in parent['tables'].values() for e in es}
    old_opts.update(e['ccp100_seed'] for e in parent['training_entries'])
    require(len(opts)==6 and len(fresh)==18 and not opts&fresh and not (opts|fresh)&old_opts,'Scenario seeds overlap')
    for name,rows in [('PATH_LIBRARY',rows_paths),('PATH_OVERLAP',rows_overlap),
                      ('BATCH_PATH_FEASIBILITY',feasibility),('COMMON_SCENARIOS',draw_checks)]:
        csv_frozen(root/(name+'.csv'),rows)
    freeze(root/'INPUT_CATALOG.json',dict(entries=entries,common_od_pool=od_pool,
        parent_cargo_draws=2,configurations=[c for c,k in CONFIGS],network_inputs=12,
        instances_per_configuration=2,paths_are_filtered_libraries_not_all_graph_paths=True))
    if not (root/'PREFLIGHT.json').exists():
        freeze(root/'PREFLIGHT.json',dict(completed=True,alpha=.8,searches=72,training_updates=0,
            checks=dict(networks_aligned=True,common_draws_exact=True,path_libraries_frozen=True,
                        every_batch_has_nominal_path=True,two_distinct_nested_demands=True),
            nominal_path_feasibility_does_not_guarantee_joint_capacity_feasibility=True,
            preparation_seconds=time.monotonic()-started))
    return entries


def prepare(root, parent_root):
    if (root/'PLAN.json').exists():
        p=plan_for(root);require(p['parent_root']==str(parent_root),'Resume parent differs');return p
    parent=c.plan_for(parent_root)
    require(parent['experiment_protocol']=='alpha08-main-final-oos-v1','Unexpected P80 parent protocol')
    require(read(parent_root/'STATUS.json').get('completed') is True,'P80 parent not completed')
    require((parent['alpha'],parent['settings']['confidence'],parent['settings']['population'],
             parent['settings']['budget'],parent['settings']['scenario_count'])==(.8,.8,250,5000,100),'P80 parent settings differ')
    model=parent_root/'shared_model';bundle=read(model/'BUNDLE.json');selection=read(parent_root/'SL_SELECTION.json')
    require(digest(model/'BUNDLE.json')==selection['shared_bundle_sha256'],'Selected shared model changed')
    require(bundle['settings']['confidence']==.8 and bundle['settings']['training_seeds']==[991001]
            and len(bundle['checkpoints'])==1,'Expected frozen P80 single shared member 991001')
    require(bundle['selected']==selection['shared'],'Selected gates/epoch differ')
    input_sources={str(parent_root/'PLAN.json'):digest(parent_root/'PLAN.json'),
                   str(parent_root/'SL_SELECTION.json'):digest(parent_root/'SL_SELECTION.json')}
    n=load('network_scale_copy',EXP/'network_transfer_b5000_v1/inputs.py')
    for name in ['BUNDLE.json']+bundle['checkpoints']:
        require(Path(name).name==name,'Unexpected checkpoint path')
        f=model/name;input_sources[str(f)]=digest(f)
        if name!='BUNDLE.json':require(digest(f)==bundle['checkpoint_sha256'][name],'Checkpoint hash mismatch')
        n.copy_frozen(f,root/'shared_model'/name)
    code=copy.deepcopy(parent['code_files'])
    for f in HERE.iterdir():
        if f.is_file() and f.suffix in ('.py','.sh','.md'):code[str(f)]=digest(f)
    identity=dict(parent_root=str(parent_root),parent_plan_sha256=parent['sha256'],
                  source_files=input_sources,code_files=code)
    freeze(root/'SOURCE_IDENTITY.json',identity);verify(code)
    entries=prepare_inputs(root,parent,parent['network_profile'])
    settings=copy.deepcopy(parent['settings']);settings['milestones']=[5000]
    input_files={str(f):digest(f) for d in ('inputs','instances','shared_model') for f in (root/d).rglob('*') if f.is_file()}
    input_files.update({str(root/name):digest(root/name) for name in ('SOURCE_IDENTITY.json','INPUT_CATALOG.json','PREFLIGHT.json')})
    plan=dict(experiment_protocol=PROTOCOL,alpha=.8,parent_root=str(parent_root),parent_plan_sha256=parent['sha256'],
        parent_commit=parent['commit'],commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=EXP,text=True).strip(),
        settings=settings,network_profile=parent['network_profile'],tables={'Table7':entries},seeds={'Table7':SEEDS},
        source_runs=[],training_entries=[],source_files=input_sources,code_files=code,input_files=input_files,
        model=str(root/'shared_model'),model_bundle_sha256=digest(root/'shared_model/BUNDLE.json'),
        selected_shared=bundle['selected'],new_training_updates=0,new_searches=72,
        normalisation_scope='network x configuration; both instances, both methods, all seeds, all three fresh P80 packs',
        confidence_intervals='50000 hierarchical paired bootstrap: fixed configuration, resample instances then paired seeds',
        final_search_budget_cap=5000,allowed_evaluation_counts=[4999,5000],
        evaluation_scenarios=[100,1000,5000],quantile_ranks=[80,800,4000],reference=[1.1]*3,hv_divisor=1.331)
    plan['sha256']=canonical(plan);freeze(root/'PLAN.json',plan)
    status(root,'preflight_complete',done=12,total=12,new_searches=0,model_checkpoint=bundle['checkpoints'][0],
           source_unchanged=True,configurations=[x[0] for x in CONFIGS])
    return plan
