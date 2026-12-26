# ReTraj

Recursive self-improvement for trajectory modeling. A trained backbone generates new trajectories, a fidelity
check keeps the credible ones, and the backbone is updated on the enlarged data. The loop repeats for several rounds.

Two update modes are provided: **ReTraj** (retrain from scratch each round) and **ReTraj-FT** (fine-tune from the
previous round with a small learning rate).

| Task | Backbones | Folders |
|---|---|---|
| Trajectory-user linking (TUL) | S2TUL, MainTUL | `baselines/s2tul/`, `baselines/maintul/` |
| Trajectory recovery | TrajBERT, TERI | `baselines/trajbert/`, `baselines/teri/` |
| Next-location prediction | ROTAN, GETNext | `baselines/rotan/`, `baselines/getnext/` |
| Trajectory generation | TrajGPT, VOLUNTEER | `baselines/trajgpt/` |

The backbones are re-implemented here under one training and evaluation pipeline.

## Setup

```bash
pip install -r requirements.txt
```

A CUDA GPU is required. Scripts without a `--gpu` option read the GPU index from `RETRAJ_GPU` (default 0).

## Data

We use the datasets released with [TrajAgent](https://github.com/tsinghua-fib-lab/TrajAgent). Download
`input_format.zip` from [Baidu Netdisk](https://pan.baidu.com/s/1ng7ce74jRU9K8PH_7CgwRw?pwd=gkiq) (code: `gkiq`)
and unpack it so that the files sit under `data/input_format/`:

```
data/input_format/
├── agentmove/Checkins_Sydney.csv, Checkins_NewYork.csv    # Foursquare check-ins
├── chengdu/TrajBERT/TrajBERT_chengdu_{train,test}.npz     # GPS trajectories
└── porto/TrajBERT/TrajBERT_porto_{train,test}.npz
```

Build the check-in datasets:

```bash
python data_prep/prepare_foursquare.py --csv data/input_format/agentmove/Checkins_Sydney.csv  --out data/sydney.pkl --min_poi_freq 5
python data_prep/prepare_foursquare.py --csv data/input_format/agentmove/Checkins_NewYork.csv --out data/nyc.pkl    --min_poi_freq 10 --min_user_records 15
```

To keep the data elsewhere, set `RETRAJ_DATA` (processed files) and `RETRAJ_RAW` (`input_format`); see `retraj_paths.py`.

## Running

Each script trains the base model, runs the recursive rounds and writes a JSON file with the metrics of every round.

```bash
# TUL, 6 rounds.  --arm: retrain (ReTraj) | ft (ReTraj-FT) | nofid (no fidelity control)
python experiments/exp45_n0_budget.py --combo s2tul_sydney --arm retrain --gpu 0 --dir outputs/tul

# Recovery on Chengdu, 6 rounds, all arms
python experiments/exp48_t2_chengdu.py --model trajbert --gpu 0 --dir outputs/recovery

# Next-location, 6 rounds on NYC; 3 rounds on both cities
python experiments/exp43_fidelity_layer_ablation.py --job base    --combo rotan_nyc --gpu 0 --dir outputs/nextloc
python experiments/exp43_fidelity_layer_ablation.py --job variant --combo rotan_nyc --variant full --gpu 0 --dir outputs/nextloc
python baselines/rotan/run_rotan_multi_iter.py --gpu 0
python baselines/getnext/run_getnext_dyn_graph.py

# Generation on NYC: the base models first, then 6 rounds
python experiments/exp49_t4_nyc_nofid_ft.py --model TrajGPT --gpu 0 --dir outputs/exp49_t4_nyc_nofid_ft
python experiments/exp50_t4_nyc_6round.py   --model trajgpt --arm ft --gpu 0 --dir outputs/generation
```

Most scripts in `experiments/` accept `--smoke` for a quick run that only checks the pipeline.

| Experiment | Script |
|---|---|
| ReTraj-FT for TUL and recovery | `experiments/exp42_ft_fill.py` |
| Component ablation | `experiments/exp43_fidelity_layer_ablation.py`, `exp45_n0_budget.py`, `exp48_t2_chengdu.py`, `exp50_t4_nyc_6round.py` |
| Synthetic-sample weight, threshold | `experiments/exp44_hparam_sensitivity.py`, `exp45_n0_budget.py` |
| Per-round synthesis ratio | `experiments/exp53_alpha_sens.py` (`--job base` first) |
| Multiple seeds | `baselines/rotan/run_exp38_3seed_sig.py`, `experiments/exp51_t4_nyc_seeds.py`, `baselines/trajbert/run_trajbert_rsi_converged.py` |
| Data noise | `experiments/exp55_run.py` |

`exp*_merge.py` collect the per-run files. In the result files `st_rsi` denotes ReTraj.

Seeds are fixed, but several GPU operations are not deterministic, so repeated runs of some models (TrajBERT, TERI, GETNext)
and of the noise- and diffusion-based baselines can differ.

## Baselines

Every baseline is run on all eight backbones. Each script covers both backbones of its task. All of them are in `baselines/`.

| Task (backbones) | Base, Spatial-Jitter, Subtraj-Drop / Detour, TransGraph-Aug, Diffusion-Aug | FairTraj |
|---|---|---|
| TUL (S2TUL, MainTUL) | `baselines/da_tul.py` | `baselines/fairtraj/fairtraj_tul.py` |
| Recovery (TrajBERT, TERI) | `baselines/da_recovery.py` | `baselines/fairtraj/fairtraj_recovery.py` |
| Next-location (ROTAN, GETNext) | `baselines/da_nextloc.py` | `baselines/fairtraj/fairtraj_nextloc.py` |
| Generation (TrajGPT, VOLUNTEER) | `baselines/da_generation.py` | `baselines/fairtraj/fairtraj_generation.py` |

- **Base**: the backbone trained on the original data only. For TUL, recovery and next-location it is round 0 of the ReTraj
  scripts above.
- **Spatial-Jitter**: adds spatial noise to GPS points, or moves a check-in to a nearby POI.
- **Subtraj-Drop / Detour**: drops part of a trajectory; the recovery task uses a detour instead (`subtraj_detour`).
- **TransGraph-Aug**: samples new trajectories from the transition graph of the training data.
- **Diffusion-Aug**: generates trajectories with a diffusion model (`difftraj_aug` in the code and result files).
- **FairTraj**: density-aware generative augmentation, using the [official code](https://github.com/witcozyT/FairTraj)
  (commit `9d60652`) with a small patch for points outside the quadtree and degenerate density estimates.

FairTraj has to be fetched first; the other baselines need no extra code:

```bash
git clone https://github.com/witcozyT/FairTraj.git third_party/FairTraj
cd third_party/FairTraj && git checkout 9d606529ce69757ff32e91b40403341734da557b
git apply ../../baselines/fairtraj/fairtraj_density.patch && pip install -r requirements.txt && cd ../..
python baselines/fairtraj/fairtraj_tul.py
```

## Acknowledgement

The datasets come from TrajAgent. Please cite it when using them:

```bibtex
@article{du2024trajagent,
  title   = {TrajAgent: An LLM-Agent Framework for Trajectory Modeling via Large-and-Small Model Collaboration},
  author  = {Du, Yuwei and Feng, Jie and Zhao, Jie and Li, Yong},
  journal = {arXiv preprint arXiv:2410.20445},
  year    = {2024}
}
```
