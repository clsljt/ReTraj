# ReTraj

Recursive self-improvement for trajectory modeling. A trained backbone generates new trajectories, a fidelity
check keeps the credible ones, and the backbone is updated on the enlarged data. The loop repeats for several rounds.

Two update modes are provided: **ReTraj** (retrain from scratch each round) and **ReTraj-FT** (fine-tune from the
previous round with a small learning rate).

| Task | Backbones | Files in `baselines/` |
|---|---|---|
| Trajectory-user linking (TUL) | S2TUL, MainTUL | `s2tul.py`, `maintul.py` |
| Trajectory recovery | TrajBERT, TERI | `trajbert.py`, `teri.py` |
| Next-location prediction | ROTAN, GETNext | `rotan.py`, `getnext.py` |
| Trajectory generation | TrajGPT, VOLUNTEER | `trajgpt.py`, `volunteer.py` |

Each file holds the model, its training and evaluation, and the ReTraj synthesis with fidelity control
(`generate_*`). The recursive rounds are in `experiments/`, one script per task.

The backbones are re-implemented here under one training and evaluation pipeline.

## Setup

```bash
pip install -r requirements.txt
```

A CUDA GPU is required. Baseline scripts read the GPU index from `RETRAJ_GPU` (default 0).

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

Each script trains the base model, runs the recursive rounds and writes a JSON file with the metrics of every round to
`outputs/`. `--arm` selects the method: `retrain` (ReTraj), `ft` (ReTraj-FT) or `nofid` (no fidelity control).

```bash
python experiments/tul.py        --model s2tul   --city sydney --arm retrain     # s2tul | maintul,  sydney | nyc
python experiments/nextloc.py    --model rotan   --city nyc --arm retrain --iters 6   # rotan | getnext
python experiments/generation.py --model trajgpt --arm ft                        # trajgpt | volunteer
python experiments/recovery.py   --model trajbert                                # trajbert | teri, runs all three arms
```

Common options: `--gpu`, `--seed`, `--iters`, `--out`, and `--smoke` for a quick pipeline check.

| Study | Command |
|---|---|
| Component ablation | `nextloc.py --arm no_phys` / `no_self`, `generation.py --arm no_phys` / `no_self`; without fidelity control: `--arm nofid` (`nofid_ft` for generation) |
| Synthesis ratio | `tul.py --alpha 0.1`, `nextloc.py --alpha 0.1` |
| Synthetic-sample weight | `tul.py --w_syn 0.3`, `nextloc.py --w_syn 0.3` |
| Data noise | `tul.py --model s2tul --city sydney --eta 0.3` |
| Transfer between backbones | `transfer.py` |
| Three seeds | `multi_seed.py` |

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

- **Base**: the backbone trained on the original data only. For TUL, recovery and next-location it is round 0 of the
  scripts above.
- **Spatial-Jitter**: adds spatial noise to GPS points, or moves a check-in to a nearby POI.
- **Subtraj-Drop / Detour**: drops part of a trajectory; the recovery task uses a detour instead (`subtraj_detour`).
- **TransGraph-Aug**: samples new trajectories from the transition graph of the training data.
- **Diffusion-Aug**: generates trajectories with a diffusion model (`difftraj_aug` in the code).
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
