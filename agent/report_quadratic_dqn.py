import csv
import json
import shutil
import argparse
from pathlib import Path

import numpy as np

from agent.train_quadratic_dqn import RETAINED_RESULTS, METRICS, CASES, write_csv, write_json
OUTPUT = RETAINED_RESULTS
from agent.train_dqn import ROOT, load_workloads


def read_rows(path):
    with path.open() as file:
        rows = []
        for row in csv.DictReader(file):
            # CSV values are strings; restore target lists and numeric metrics for analysis.
            for key, value in row.items():
                if key == 'worker_targets': row[key] = json.loads(value)
                else:
                    try: row[key] = float(value)
                    except (ValueError, TypeError): pass
            rows.append(row)
    return rows


def metrics(rows):
    # Combine frames before calculating the percentage, so small cases do not get equal weight.
    return dict(on_time_percentage=100 * sum(r['on_time'] for r in rows) / sum(r['arrived'] for r in rows),
                **{k:sum(r[k] for r in rows) for k in METRICS[1:]})


def plot_cases(folder, seed, steps):
    import matplotlib.pyplot as plt
    for case in CASES:
        workload = next(w for w in load_workloads('validation') if w['name'] == case)
        checkpoints = (0, 10_000, 30_000)
        # Columns show training checkpoints; rows show demand/capacity, workers, and queue.
        fig, axes = plt.subplots(3, 3, figsize=(16, 10), sharex=True, sharey='row')
        for col, target in enumerate(checkpoints):
            path = folder / 'cases' / f'seed{seed}_{target}' / case
            summary = json.loads((path / 'summary.json').read_text())
            history = read_rows(path / 'history.csv')
            timeline = summary['capacity_timeline']
            # Extend the final value to the workload's end for a complete step plot.
            times = [r['time_seconds'] for r in timeline] + [workload['duration_seconds']]
            capacity = [r['capacity_fps'] for r in timeline]; capacity += [capacity[-1]]
            demand_times = [i['start_seconds'] for i in workload['intervals']] + [workload['duration_seconds']]
            # Each active camera contributes its configured frames per second.
            demand = [len(i['camera_ids']) * workload['camera_fps'] for i in workload['intervals']]; demand += [demand[-1]]
            axes[0,col].step(demand_times, demand, where='post', color='#d65f35', label='Camera demand')
            axes[0,col].step(times, capacity, where='post', color='#277da1', label='Ready capacity')
            axes[0,col].set_title(f'{target:,} training steps\n{summary["on_time_percentage"]:.2f}% on time')
            axes[0,col].set_ylabel('Frames / second')
            t = [0] + [r['time_seconds'] for r in history]
            axes[1,col].step(t, [9] + [r['workers'] for r in history], where='post', label='Allocated workers')
            # Convert estimated FPS capacity back to the number of ready workers.
            axes[1,col].step(times, [v * summary['effective_service_seconds'] for v in capacity], where='post', ls='--', label='Ready workers')
            axes[1,col].set_ylabel('Workers'); axes[1,col].set_ylim(0,10.5)
            axes[2,col].step([r['time_seconds'] for r in history], [r['waiting'] for r in history], where='post', label='Waiting frames')
            axes[2,col].set_ylabel('Queue length'); axes[2,col].set_xlabel('Simulated time (seconds)')
        for ax in axes.flat:
            ax.set_xlim(0,workload['duration_seconds']); ax.set_ylim(bottom=0)
            ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.suptitle(f'{folder.name}: learning from scratch, seed {seed} — {case}')
        fig.text(.02,.01,'Same validation workload and noise seed at all checkpoints; initially 9 ready workers. Capacity is an estimate from mean service time.',fontsize=9)
        fig.tight_layout(rect=(0,.04,1,.95)); fig.savefig(folder / f'learning_{case}.png',dpi=160); plt.close(fig)


def select_model(comparisons, folders, baseline_rows):
    eligible = []
    for row in comparisons:
        # A configuration qualifies only after all three seeds complete warm-start evaluation.
        if row['initial_workers'] != 9 or row['seeds'] != 3: continue
        folder = OUTPUT
        group = [r for r in read_rows(folder/'seed_summary.csv') if r['training_steps']==row['training_steps']
                 and r['initial_workers']==9 and r['load_level']=='all' and r['workloads']==20]
        qualified = len(group)==3 and all(r['on_time_percentage']>=99 for r in group)
        for r in group:
            # Each seed must improve reward and save worker-seconds versus its paired reference.
            baseline = metrics([b for b in baseline_rows if b['condition']=='adaptive_warm9' and b['seed']==r['seed']])
            qualified &= r['total_reward']>baseline['total_reward'] and r['worker_seconds']<baseline['worker_seconds']
        if qualified: eligible.append((row,folder,group))
    if not eligible: return
    # Pick the eligible checkpoint with the highest reward averaged across seeds.
    row,folder,group = max(eligible,key=lambda item:item[0]['total_reward_mean'])
    # Within that checkpoint, choose the demonstration seed by compliance, then scaling count.
    demo = max(group,key=lambda r:(r['on_time_percentage'],-r['scaling_changes']))
    source = folder/'models'/f'seed{int(demo["seed"])}_{int(row["training_steps"])}.zip'
    # Copy the selected checkpoint to a stable path for simulator and live inference.
    shutil.copy2(source,OUTPUT/'best_model.zip')
    protocol = json.loads((OUTPUT/'protocol.json').read_text())
    metadata = json.loads(source.with_suffix('.json').read_text())
    metadata.update(source_path=str(source),calibration=protocol['calibration'],reward=protocol['reward'],
        required_observation_definitions=protocol['observation'],validation_only=True,
        selection_reason='Every training seed meets 99% on time, improves reward, and saves capacity versus paired warm-start control. Choose highest mean reward configuration; demonstration seed has highest deadline compliance.')
    write_json(OUTPUT/'best_model.json',metadata)
    path = OUTPUT/'selected_models.json'
    selected = json.loads(path.read_text()) if path.exists() else {}
    selected.update(configuration=f'quadratic_dqn_{int(row["training_steps"])}',demo_path=str((OUTPUT/'best_model.zip').resolve()),
        all_training_seed_paths=[str((folder/'models'/f'seed{int(r["seed"])}_{int(row["training_steps"])}.zip').resolve()) for r in group],
        model_selection=metadata['selection_reason'],selected_comparison=row)
    write_json(path,selected)
    write_json(OUTPUT/'status.json',dict(stage='qualified_model_found',configuration=selected['configuration'],
        three_training_seeds_passed=True,test_workloads_used=False,selected_model=selected['demo_path']))
    return folder,int(demo['seed']),int(row['training_steps'])


def plot_selected_learning(folder, seed, steps, curves):
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,2,figsize=(14,7.5),sharex=True)
    for col,case in enumerate(CASES):
        w = next(w for w in load_workloads('validation') if w['name']==case)
        dt=[i['start_seconds'] for i in w['intervals']]+[w['duration_seconds']]
        dv=[len(i['camera_ids'])*w['camera_fps'] for i in w['intervals']];dv+=[dv[-1]]
        axes[0,col].step(dt,dv,where='post',color='#d65f35',lw=2,label='Camera demand')
        rates=[]
        # Compare the same seed before training and at its selected trained checkpoint.
        for target,color,label in ((0,'#999999','Before training'),(steps,'#277da1','After training')):
            s=json.loads((folder/'cases'/f'seed{seed}_{target}'/case/'summary.json').read_text())
            timeline=s['capacity_timeline'];t=[r['time_seconds'] for r in timeline]+[w['duration_seconds']]
            v=[r['capacity_fps'] for r in timeline];v+=[v[-1]]
            axes[0,col].step(t,v,where='post',color=color,label=label+' capacity',lw=1.8)
            axes[1,col].step(t,[x*s['effective_service_seconds'] for x in v],where='post',color=color,label=label+' ready workers',lw=1.8)
            rates.append(s['on_time_percentage'])
        axes[0,col].set_title(f'{case}: {rates[0]:.2f}% → {rates[1]:.2f}% on time')
        axes[0,col].set_ylabel('Frames per second');axes[1,col].set_ylabel('Ready workers')
        axes[1,col].set_xlabel('Simulated time (seconds)');axes[1,col].set_ylim(0,10.5)
    for ax in axes.flat:ax.set_xlim(0,300);ax.set_ylim(bottom=0);ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle(f'Learned scaling from random weights — {folder.name}, seed {seed}, {steps:,} training steps')
    fig.text(.02,.01,'Simulator validation, initially 9 ready workers. Policy may scale immediately at time zero. Capacity is estimated from mean service time.',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(OUTPUT/'learned_scaling_before_after.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.3))
    for ax,key,title in zip(axes,METRICS[:3],('Frames on time (%)','Worker-seconds','Reward')):
        points=sorted({r['training_steps'] for r in curves if r['candidate']=='quadratic_dqn'})
        values=[[r[key] for r in curves if r['candidate']=='quadratic_dqn' and r['training_steps']==point] for point in points]
        # Error bars show the sample standard deviation across training seeds.
        ax.errorbar(points,[np.mean(v) for v in values],yerr=[np.std(v,ddof=1) for v in values],marker='o',capsize=3)
        ax.axvline(steps,color='gray',ls=':',label='Selected checkpoint');ax.set_title(title)
        ax.set_xlabel('Training steps');ax.grid(alpha=.2)
    fig.suptitle('Learning evidence: three seeds, the same 10 validation workloads at every checkpoint')
    fig.text(.02,.01,'This monitor contains 5 standard and 5 stress workloads. Final comparison uses all 20 (15 standard, 5 stress). Raw shared reward; warm start at 9.',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.92));fig.savefig(OUTPUT/'selected_learning_curve.png',dpi=170);plt.close(fig)


def main(output=None):
    global OUTPUT
    if output is not None: OUTPUT = Path(output)
    import matplotlib
    # Save figures without requiring a display or opening plot windows.
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folders = [OUTPUT]
    baseline_rows = read_rows(OUTPUT / 'reference_runs.csv')
    full, curves, checks = [], [], []
    for folder in folders:
        rows = read_rows(folder / 'validation.csv')
        candidate = 'quadratic_dqn'
        for row in rows:
            # Recalculate reward and account for every frame before using the saved results.
            expected = 3 * row['on_time'] - 2 * row['arrived'] - row['worker_seconds'] - .25 * row['scaling_changes']
            assert np.isclose(row['total_reward'],expected,atol=1e-6,rtol=0)
            assert row['arrived'] == sum(row[k] for k in ('on_time','late','dropped_deadline','dropped_full','unfinished_frames'))
            assert row['peak_workers'] <= 10
            # Paired runs must use the same simulator noise seed and starting condition.
            anchor = next(r for r in baseline_rows if r['condition'] == ('adaptive_warm9' if row['initial_workers'] == 9 else 'adaptive_cold1')
                          and r['seed'] == row['seed'] and r['workload'] == row['workload'])
            assert row['service_noise_seed'] == anchor['service_noise_seed']
        seeds = sorted({int(r['seed']) for r in rows})
        for initial in (1,9):
            for target in sorted({int(r['training_steps']) for r in rows}):
                groups = []
                for seed in seeds:
                    group = [r for r in rows if r['initial_workers'] == initial and r['training_steps'] == target and r['seed'] == seed]
                    # Only complete 20-workload evaluations enter the final comparison.
                    if len(group) == 20: groups.append(metrics(group))
                if groups:
                    full.append(dict(candidate=candidate,initial_workers=initial,training_steps=target,seeds=len(groups),
                        **{k+'_mean':float(np.mean([r[k] for r in groups])) for k in METRICS},
                        **{k+'_std':float(np.std([r[k] for r in groups],ddof=1)) if len(groups)>1 else 0.0 for k in METRICS}))
        # Every point in a learning curve uses the SAME ten workloads.
        for seed in seeds:
            monitor = {r['workload'] for r in rows if r['seed'] == seed and r['training_steps'] == 0}
            for target in sorted({int(r['training_steps']) for r in rows}):
                group = [r for r in rows if r['seed'] == seed and r['initial_workers'] == 9
                         and r['training_steps'] == target and r['workload'] in monitor]
                if len(group) != len(monitor): continue
                curves.append(dict(candidate=candidate,seed=seed,training_steps=target,workloads=len(group),**metrics(group)))
        ready = [seed for seed in seeds if all((folder/'cases'/f'seed{seed}_{t}'/case/'summary.json').exists()
                 for t in (0,10000,30000) for case in CASES)]
        if ready: plot_cases(folder,1 if 1 in ready else ready[0],60000)
        checks.append(dict(candidate=candidate,checked_evaluations=len(rows),reward=True,frame_accounting=True,paired_noise=True,worker_cap=True))
    if not full: return
    write_csv(OUTPUT / 'comparison.csv',full); write_csv(OUTPUT / 'learning_curve_values.csv',curves)
    names = sorted({r['candidate'] for r in curves})
    fig, axes = plt.subplots(len(names),3,figsize=(14,4.3*len(names)),squeeze=False)
    for row,name in enumerate(names):
        for col,(key,title) in enumerate(zip(METRICS[:3],('Frames on time (%)','Worker-seconds','Reward'))):
            targets = sorted({r['training_steps'] for r in curves if r['candidate']==name})
            means,errors = [],[]
            for target in targets:
                values = [r[key] for r in curves if r['candidate']==name and r['training_steps']==target]
                means.append(np.mean(values)); errors.append(np.std(values,ddof=1) if len(values)>1 else 0)
            axes[row,col].errorbar(targets,means,yerr=errors,marker='o',capsize=3)
            axes[row,col].set_title(f'{name}: {title}'); axes[row,col].set_xlabel('Training steps'); axes[row,col].grid(alpha=.2)
    fig.suptitle('Learning from random weights — the same 10 validation workloads at each checkpoint')
    fig.text(.02,.01,'Raw shared reward; initially 9 ready workers. Error bars are sample SD across available seeds. Full 20-workload comparisons are in comparison.csv.',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(OUTPUT/'learning_curves.png',dpi=160);plt.close(fig)
    path = OUTPUT/'verification.json'
    verification = json.loads(path.read_text()) if path.exists() else {}
    verification.update(checks=checks,test_workloads_used=False,learning_curve_workloads_matched=True)
    write_json(path,verification)
    # Select from validation results only; the held-out test split is not loaded here.
    selected = select_model(full,folders,baseline_rows)
    if selected: plot_selected_learning(*selected,curves)
    print(json.dumps(full,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('results',nargs='?',type=Path,default=RETAINED_RESULTS)
    main(parser.parse_args().results)
