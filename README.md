# iMSM — Interaction-based Markov state models

iMSM learns kinetic networks from molecular simulations. Each state describes **which partners a molecule contacts and how fully it engages them** over a short time window. Different molecular configurations can belong to the same state when they share a similar interaction pattern.

This repository accompanies **Graded Interaction Networks Shape Nucleocytoplasmic Transport Kinetics** by Roi Eliasian, Yael Hazan, Timna Tzori, and Barak Raveh (manuscript under review).

## How can receptors move while bound?

The manuscript examines how nuclear transport receptors traverse a barrier of phenylalanine–glycine (FG) repeats. Simulations at two scales suggest that gradual changes in engagement allow movement while contacts persist.

- **Yeast nuclear pore complex (NPC).** In coarse-grained simulations, cargo-bound receptors gain and shed FG contacts stepwise. Engagement increases toward the central constriction, while partially engaged states near the exits favor rapid release.
- **Kap95 receptor.** In atomistic simulations, an FG motif exchanges contacts with individual Kap95 residues while remaining associated with the receptor, consistent with the slide-and-exchange mechanism.

## How iMSM builds a model

1. **Define interactions.** Choose a focal entity, its possible interaction partners, and a contact criterion. Record contacts in each simulation frame.
2. **Summarize consecutive windows.** Average contact counts for each partner over a window of duration τ. Normalize by a fixed interaction capacity and include the unused capacity as a separate histogram entry. This distinguishes weak and strong engagement with the same partners.
3. **Learn states.** Cluster the histograms to identify recurring interaction patterns. The NPC analysis also includes the receptor’s mean position along the pore axis and uses symmetry-constrained k-means to account for the pore’s eightfold rotational symmetry.
4. **Estimate kinetics.** Use transitions between successive windows to estimate state-to-state transition probabilities at lag τ. Check sampling and the Markov approximation before interpreting populations, timescales, or pathways.

## Getting started

From the repository root, install the core package in a Python environment with Python 3.9 or later. The core pipeline also imports `attrs` and `scikit-learn`, which are missing from the dependencies in [pyproject.toml](pyproject.toml).

```bash
python -m pip install -e . attrs scikit-learn
```

For your own system, see [`iMSM.main.run`](iMSM/main.py), which takes an [`iMSMInput`](iMSM/data_classes/input_data_classes.py) and an [`iMSMConfig`](iMSM/data_classes/config_data_class.py).

### Tutorials

**Simulation trajectories and checkpoints are not included in the Git repository.** To run the notebooks, supply the corresponding inputs and update the paths. Install Jupyter and any additional packages needed for your example.

| Notebook | Scope and requirements |
| --- | --- |
| [NPC transport](tutorials/1_NPC.ipynb) | Configure the [NPC pipeline](iMSM/extensions/npc/). Fill in the checkpoint path, simulation location, and receptor parameters. NPC modules use additional libraries including Deeptime and FAISS. |
| [FG-motif sliding](tutorials/3_fg_sliding.ipynb) | Analyze contacts on Kap95 using MDTraj and the topology and trajectories under `data/nup_sims/fsfgx2/`. |
| [Chignolin folding](tutorials/2_chignolin.ipynb) | Explore intramolecular contacts in a separate example using ASE and coordinates under `data/chignolin/Coordinates/`. |

## Manuscript figures

The [figure scripts](figure_scripts/) use simulation data and saved analysis outputs. Figures [2](figure_scripts/figure_2.py) and [3](figure_scripts/figure_3.py) compare NPC models with simulations. Figure [4](figure_scripts/figure_4.py) examines permeability convergence, Figure [5](figure_scripts/figure_5.py) explores pore dilation and release, and Figure [6](figure_scripts/figure_6.py) traces FG-motif sliding on Kap95.

See also the [supplementary analyses](figure_scripts/figure_supp.py) and [video scripts](figure_scripts/figure_videos.py).
