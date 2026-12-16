"""Fixed-gate summaries; strong-noise failures must affect continuation."""

def reverse_failure_fractions(transitions):
    trials=[]
    for segment in transitions['segments']:
        if segment['name']!='reverse':continue
        target=abs(segment.get('requested_command',[-.04])[0])
        for case in segment['cases']:
            for trial in case.get('trial_results',[]):trials.append((target,trial))
    if not trials or any('mean_forward_m_s' not in t or 'mean_absolute_yaw_rad_s' not in t for _,t in trials):return {}
    return dict(reverse_speed_fraction=sum(t.get('survived',True) and -t['mean_forward_m_s']>=.8*v for v,t in trials)/len(trials),
        reverse_yaw_fraction=sum(t.get('survived',True) and t['mean_absolute_yaw_rad_s']<=.08 for _,t in trials)/len(trials))
def aggregate(forward,transitions,standing=None):
    cases=forward["cases"]
    total=sum(c["trials"] for c in cases)
    def segment_fraction(names):
        selected=[s for s in transitions["segments"] if s["name"] in names]
        return sum(c.get("motion_pass_count",c["pass_count"]) for s in selected for c in s["cases"])/sum(c["trials"] for s in selected for c in s["cases"])
    walking=sum(c["walking_fraction"]*c["trials"] for c in cases)/total
    reverse_cases=[c for s in transitions["segments"] if s["name"]=="reverse" for c in s["cases"]]
    reverse_trials=[t for c in reverse_cases for t in c.get("trial_results",[])]
    metrics=dict(walking_fraction=walking,
        max_lateral_drift_m=max(c.get("max_lateral_drift_m",0.) for c in cases),
        reverse_worst_pose_abs_yaw_rad_s=max(c["mean_absolute_yaw_rad_s"] for c in reverse_cases),
        reverse_worst_trial_abs_yaw_rad_s=max(t["mean_absolute_yaw_rad_s"] for t in reverse_trials) if reverse_trials else max(c["mean_absolute_yaw_rad_s"] for c in reverse_cases),
        survival_fraction=sum(c["survival_fraction"]*c["trials"] for c in cases)/total,
        transition_fraction=transitions.get("motion_all_segment_passes",transitions["all_segment_passes"])/transitions["total_trials"],
        reverse_fraction=segment_fraction({"reverse"}),forward_fraction=segment_fraction({"forward"}),
        turn_fraction=segment_fraction({"turn_left","turn_right"}),
        stop_fraction=segment_fraction({"initial_stop","stop_after_forward","stop_after_reverse","stop_after_left","final_stop"}),
        scrape_fraction=sum(c["scheduled_swing_scrape_fraction"] for c in cases)/len(cases),
        stall_fraction=sum(c["scheduled_swing_stall_fraction"] for c in cases)/len(cases))
    metrics.update(reverse_failure_fractions(transitions))
    required=forward.get("foot_safety_required",False)
    if required!=transitions.get("foot_safety_required",False):raise ValueError("Mismatched foot safety gates")
    if required:
        from .foot_safety import CONTRACT
        if forward.get('foot_safety_contract')!=CONTRACT or transitions.get('foot_safety_contract')!=CONTRACT:
            raise ValueError('Foot safety contract mismatch')
        evidence=[c['foot_safety'] for c in cases]+[c['foot_safety'] for s in transitions['segments'] for c in s['cases']]
        def angle_for(names,include_forward=False):
            selected=([c['foot_safety'] for c in cases] if include_forward else [])+[c['foot_safety'] for s in transitions['segments'] if s['name'] in names for c in s['cases']]
            return max(c['worst_trial_mean_inward_deg'] for c in selected)
        metrics.update(foot_safety_required=True,
            foot_safety_fraction=min(sum(c['foot_safety']['pass_count'] for c in cases)/total,
                transitions['foot_safety_all_segment_passes']/transitions['total_trials']),
            foot_minimum_gap_m=min(c['minimum_gap_m'] for c in evidence),
            foot_worst_mean_inward_deg=max(c['worst_trial_mean_inward_deg'] for c in evidence),
            foot_maximum_inward_deg=max(c['maximum_inward_deg'] for c in evidence),
            foot_straight_worst_mean_inward_deg=angle_for({'forward','reverse'},True),
            foot_turn_worst_mean_inward_deg=angle_for({'turn_left','turn_right'}),
            foot_stop_worst_mean_inward_deg=angle_for({'initial_stop','stop_after_forward','stop_after_reverse','stop_after_left','final_stop'}),
            foot_contact_steps=sum(c['contact_steps'] for c in evidence),foot_crossing_steps=sum(c['crossing_steps'] for c in evidence))
    trunk=forward.get('trunk_upright_required',False)
    if trunk!=transitions.get('trunk_upright_required',False):raise ValueError('Mismatched torso gates')
    if trunk:
        from .posture import CONTRACT
        if standing is None or not standing.get('trunk_upright_required'):raise ValueError('Standing torso proof is required')
        if any(d.get('trunk_upright_contract')!=CONTRACT for d in (forward,transitions,standing)):raise ValueError('Torso contract mismatch')
        if standing.get('seconds',0)<20 or any(c.get('mode')!='stop' for c in standing['cases']):raise ValueError('Standing proof must contain20second stop trials')
        sc=standing['cases'];st=sum(c['trials'] for c in sc)
        torso=[c['torso'] for c in cases]+[c['torso'] for s in transitions['segments'] for c in s['cases']]+[c['torso'] for c in sc]
        metrics.update(trunk_upright_required=True,
            torso_safety_fraction=min(sum(c['torso']['pass_count'] for c in cases)/total,
                transitions['torso_all_segment_passes']/transitions['total_trials'],sum(c['torso']['pass_count'] for c in sc)/st),
            standing_motion_fraction=sum(c['motion_pass_count'] for c in sc)/st,
            torso_mean_rearward_deg=max(c['worst_mean_rearward_deg'] for c in torso),
            torso_mean_absolute_pitch_deg=max(c['worst_mean_absolute_pitch_deg'] for c in torso),
            torso_peak_rearward_deg=max(c['peak_rearward_deg'] for c in torso),torso_peak_forward_deg=max(c['peak_forward_deg'] for c in torso))
        if required:
            from .foot_safety import CONTRACT as FOOT_CONTRACT
            if not standing.get('foot_safety_required') or standing.get('foot_safety_contract')!=FOOT_CONTRACT:raise ValueError('Standing proof lacks foot gates')
            fs=[c['foot_safety'] for c in sc]
            metrics['foot_safety_fraction']=min(metrics['foot_safety_fraction'],sum(c['pass_count'] for c in fs)/st)
            metrics['foot_minimum_gap_m']=min(metrics['foot_minimum_gap_m'],min(c['minimum_gap_m'] for c in fs))
            metrics['foot_worst_mean_inward_deg']=max(metrics['foot_worst_mean_inward_deg'],max(c['worst_trial_mean_inward_deg'] for c in fs))
            metrics['foot_maximum_inward_deg']=max(metrics['foot_maximum_inward_deg'],max(c['maximum_inward_deg'] for c in fs))
            metrics['foot_contact_steps']+=sum(c['contact_steps'] for c in fs);metrics['foot_crossing_steps']+=sum(c['crossing_steps'] for c in fs)
    return metrics

def passes(m):
    return (m["walking_fraction"]>=.99999 and m["survival_fraction"]>=.99999 and
            m["transition_fraction"]>=.99999 and m["scrape_fraction"]<=.05 and m["stall_fraction"]<=.02 and
            (not m.get('foot_safety_required',False) or (m.get('foot_safety_fraction',0.)>=.99999 and
             m['foot_minimum_gap_m']>=.020 and m['foot_worst_mean_inward_deg']<=3. and m['foot_maximum_inward_deg']<=8. and
             m['foot_contact_steps']==0 and m['foot_crossing_steps']==0)) and
            (not m.get('trunk_upright_required',False) or (m.get('torso_safety_fraction',0.)>=.99999 and m.get('standing_motion_fraction',0.)>=.99999 and
             m['torso_mean_rearward_deg']<=2. and m['torso_mean_absolute_pitch_deg']<=3. and m['torso_peak_rearward_deg']<=6. and m['torso_peak_forward_deg']<=8.)))

def training_parent_allowed(m,allow_unpassed=False):
    """Explicitly permit learning from known angle failures, never releasing them."""
    if passes(m):return True
    if not allow_unpassed:return False
    motion=min(m['walking_fraction'],m['survival_fraction'],m['transition_fraction'],m.get('standing_motion_fraction',1.))>=.99999
    foot=(not m.get('foot_safety_required') or (m['foot_minimum_gap_m']>=.020 and m['foot_maximum_inward_deg']<=8. and m['foot_contact_steps']==0 and m['foot_crossing_steps']==0))
    return motion and foot

def worst_metrics(screening,audits):
    evidence=[screening]+[a["metrics"] for a in audits]
    costs={"scrape_fraction","stall_fraction","reverse_worst_pose_abs_yaw_rad_s","reverse_worst_trial_abs_yaw_rad_s","max_lateral_drift_m",
           "foot_worst_mean_inward_deg","foot_maximum_inward_deg","foot_contact_steps","foot_crossing_steps","foot_safety_required",
           "foot_straight_worst_mean_inward_deg","foot_turn_worst_mean_inward_deg","foot_stop_worst_mean_inward_deg",
           'trunk_upright_required','torso_mean_rearward_deg','torso_mean_absolute_pitch_deg','torso_peak_rearward_deg','torso_peak_forward_deg'}
    return {k:(max(e[k] for e in evidence) if k in costs else min(e[k] for e in evidence)) for k in screening if k!="score"}

def rank(nominal,robust):
    # A noisier candidate must retain the working nominal policy before promotion.
    return (nominal["survival_fraction"],min(nominal["walking_fraction"],nominal["transition_fraction"]),
        min(robust["walking_fraction"],robust["transition_fraction"]),
        2*robust["reverse_fraction"]+2*robust["stop_fraction"]+robust["forward_fraction"]+
        robust["turn_fraction"]+robust["walking_fraction"]+robust["survival_fraction"],
        -robust.get("max_lateral_drift_m",0.),
        -robust["scrape_fraction"]-robust["stall_fraction"],
        -robust.get("reverse_worst_trial_abs_yaw_rad_s",robust.get("reverse_worst_pose_abs_yaw_rad_s",0.)))

def candidate_rank(item):
    audits=item.get("validation_audits",[])
    nominal=worst_metrics(item["nominal"],[a for a in audits if a["robustness"]==0.])
    robust=worst_metrics(item["robust"],[a for a in audits if a["robustness"]>0.])
    base_rank=rank(nominal,robust)
    safety=()
    if nominal.get('foot_safety_required') or robust.get('foot_safety_required'):
        evidence=worst_metrics(nominal,[dict(metrics=robust)])
        excess=(max(0.,evidence['foot_worst_mean_inward_deg']/3.-1)+max(0.,evidence['foot_maximum_inward_deg']/8.-1)+
            max(0.,(.020-evidence['foot_minimum_gap_m'])/.020))
        if evidence.get('trunk_upright_required'):
            excess+=sum(max(0.,evidence[k]/v-1.) for k,v in (('torso_mean_rearward_deg',2.),('torso_mean_absolute_pitch_deg',3.),('torso_peak_rearward_deg',6.),('torso_peak_forward_deg',8.)))
        # Reduce the worst continuous violation before counting passed rows:
        # many borderline rows must not outweigh a narrower gap or worse angle.
        safety=(-float(evidence['foot_contact_steps']>0)-float(evidence['foot_crossing_steps']>0),-excess,evidence['foot_safety_fraction'])
    # Losing a full-noise survivor or a previously safe gap cannot be offset
    # by completing more command sequences in the remaining trials.
    physical=()
    if safety:
        physical+=safety[:1]+(float(evidence['foot_minimum_gap_m']>=.020),)
        safety=safety[1:]
    physical+=(robust['survival_fraction'],)
    return (*base_rank[:2],0 if item.get("native_passed") is False else 1,*physical,base_rank[2],*safety,*base_rank[3:])

def needs_audit(item,audited):
    return (passes(item["nominal"]) and passes(item["robust"]) and
            (item["checkpoint"],item["stage"]) not in audited and
            all(a['passed'] if 'passed' in a else passes(a['metrics']) for a in item.get('validation_audits',[])))
