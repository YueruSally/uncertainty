"""Validate the reference groups without requiring unrelated grid reporting."""
from ev_common import *


def confidence_reference_groups(confidence, plan, files):
    require(plan['study'] == 'confidence', 'Expected the confidence-study plan')
    expected = {(e['instance_id'], seed, SL) for e in plan['entries'] for seed in plan['search_seeds']}
    groups = {}
    for tag, vector in (('a80_80_80', [.8] * 3), ('a100_100_100', [1.] * 3)):
        marker = confidence / 'variants' / tag / 'VARIANT_COMPLETE.json'
        require(marker.is_file(), 'Required reference group is not complete: ' + str(marker))
        group = read(pin(marker, files))
        require(group['tag'] == tag and group['confidence_vector'] == vector,
                'Reference group identity differs: ' + tag)
        panel = [(r['instance'], r['seed'], r['method']) for r in group['sources']]
        require(len(panel) == len(expected) and set(panel) == expected,
                'Missing or duplicate reference runs: ' + tag)
        if tag == 'a80_80_80':
            require(group['baseline'] and group['sources'] == plan['sources'], 'P80 source runs differ')
        else:
            require(not group['baseline'], 'P100 must be the retrained reference group')
        for source in group['sources']:
            record = read(pin(source['run_path'], files))
            require(record.get('completed') and record['instance'] == source['instance'] and
                    record['seed'] == source['seed'] and record['arm'] == SL,
                    'Reference search incomplete or mismatched: ' + source['run_path'])
            pin(source['front_path'], files)
            pin(source['config_path'], files)
        groups[tag] = group
    # A missing overall marker is not evidence that the two reference groups
    # are incomplete. It is written only after all 27 variants AND reporting.
    overall = confidence / 'COMPLETE.json'
    present = overall.exists()
    complete = False
    if present:
        record = read(pin(overall, files))
        require(record.get('completed') and record['plan_sha256'] == plan['sha256'] and
                record['variants'] == len(plan['variants']), 'Overall confidence completion mismatch')
        complete = True
    evidence = dict(required_groups_verified=list(groups),
                    whole_grid_completion_required=False,
                    whole_grid_complete_at_preflight=complete,
                    whole_grid_marker_present_at_preflight=present)
    return groups, evidence
