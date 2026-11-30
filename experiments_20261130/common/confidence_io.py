from pathlib import Path
from release_common import read, digest, require

def load_scenarios(np, ev, meta_path, data_path, legacy=False):
    meta = read(meta_path)
    if not legacy:
        require(digest(data_path) == meta['data_sha256'], '场景文件哈希不符')
    with np.load(data_path, allow_pickle=False) as data:
        tk = meta['travel_keys']
        bk = meta['event_keys'] if legacy else meta['border_keys']
        # NPZ decompresses an entire array on each __getitem__; load each once.
        travel_array, border_array = data['travel'], data['border']
        require(travel_array.shape == (len(tk), meta['size']) and
                border_array.shape == (len(bk), meta['size']), '场景数组维度不符')
        travel = {tuple(k): travel_array[i].copy() for i, k in enumerate(tk)}
        border = {tuple(k): border_array[i].copy() for i, k in enumerate(bk)}
    for a in list(travel.values()) + list(border.values()):
        require(np.isfinite(a).all(), '场景含非有限值')
        a.setflags(write=False)
    scenario = ev.base.ScenarioSet(size=meta['size'], seed=meta['seed'], stochastic=meta['stochastic'],
        travel_multiplier=travel, border_delay_h=border,
        arc_border_event={tuple(k): tuple(v) for k, v in meta['arc_border_event']},
        border_event_mean_h={tuple(k): v for k, v in meta['event_means' if legacy else 'border_event_mean_h']})
    if not legacy:
        require(ev.scenario_digest(scenario) == meta['scenario_digest'], '场景摘要不符')
    return scenario

def evaluator(ev, entry_path, config, workbook, alpha):
    """Same frozen restore/evaluate methods, with an explicit workbook for Table 7."""
    class WorkbookEvaluator(ev.Evaluator):
        def __init__(self):
            base = ev.base
            self.entry, self.batches = ev.read_instance(entry_path)
            self.uncertainty = config['uncertainty']
            base.BORDER_EVENT_DEFINITIONS = base.load_border_event_definitions(base.DEFAULT_BORDER_EVENT_DATA_FILE)
            (_, _, self.hold, self.proc, self.trans_cost, self.arcs, timetables, _,
             self.wait_cost, self.wait_emission, self.carbon, _, _, self.trans_map,
             border, self.theta, _) = base.load_network_from_extended(str(workbook))
            self.border = (base.load_border_delay_map_from_workbook(workbook,
                include_customs=self.uncertainty['border_include_customs'])
                if self.uncertainty['border_mean_source'] == 'node_border' else border)
            self.tt = base.build_timetable_dict(timetables)
            self.arcs_lookup, self.paths = base.build_arc_lookup(self.arcs), {}
            for batch in self.batches:
                batch.penalty_per_teu_h = base.DEFAULT_LATE_PENALTY_USD_PER_TEU_H
            base.ACTIVE_MUTATION_LOGGER = None
            base.RISK_METRIC = 'ccp'
            base.CONFIDENCE_COST = base.CONFIDENCE_EMISSION = base.CONFIDENCE_TIME = alpha
    return WorkbookEvaluator()
