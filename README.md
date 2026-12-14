# Neural Network Compression of Polyconvex Envelopes of Isotropic Functions

Property-preserving neural networks for the fast evaluation of (parameter-dependent) polyconvex envelopes of isotropic energy densities.

This repository contains the PyTorch implementation, learning data and trained networks for the numerical experiments in

> L. Balazi, T. Neumeier, M. A. Peter, D. Peterseim,
> *Neural Network Enhanced Polyconvexification of Isotropic Energy Densities in Computational Mechanics*,
> [arXiv:2504.06425](https://arxiv.org/abs/2504.06425), 2025. 

The reference envelopes of the Saint Venant–Kirchhoff and damage examples are computed with the signed singular value polyconvexification algorithm SVPC LP, available at [github.com/TmNmr/SVPC](https://github.com/TmNmr/SVPC). 
If you use this code, please cite the paper. 

## Method in brief

An isotropic energy density $W(F) = \Phi(\nu(F))$ is characterised by a function $\Phi$ acting on the signed singular values $\hat{\nu} = \nu(F) \in \mathbb{R}^d$ which is invariant under the group $\Pi_d$ of permutations combined with an even number of sign changes. Its polyconvex envelope is a convex function of the minors $m(\hat{\nu})$, e.g. $m(\hat{\nu}) = (\nu_{1}, \nu_{2}, \nu_{1}\nu_{2})$ for $d = 2$. The networks therefore consist of a fixed feature layer computing $m(\hat{\nu})$, followed by an input convex neural network in the minors: fully input convex (FICNN) for envelopes without parameters, partially input convex (PICNN) for envelopes depending on parameters such as material constants or a damage variable. Convexity in the minors holds by construction and the envelope inequality $\Phi^{pc}_{NN} \le \Phi$ and the symmetry under $\Pi_d$ are enforced during training.

## Numerical examples

| Script | Example | Reference envelope |
|---|---|---|
| `example_KSD.py` | Kohn–Strang–Dolzmann function, $d = 2$ | analytical |
| `example_STVK.py` | Saint Venant–Kirchhoff energy with determinant constraint, $d = 3$ | SVPC LP, `data/STVK/` |
| `example_GKSD.py` | generalised Kohn–Strang–Dolzmann function, parameters $\lambda$ and $\alpha$ | analytical |
| `example_damage.py` | isotropic damage model, Saint Venant–Kirchhoff or neo-Hookean based, parameter $\alpha_k$ | SVPC LP, `data/damage/` |

All scripts use `polyenv_compression.py` (networks, training, evaluation) and `examples.py` (energy densities, analytical envelopes, loading of the SVPC LP data). The trained networks are stored in `models/`. Claude Opus (Anthropic) was used to improve the organisation and readability of the code. 

## Learning datasets

The learning datasets for the Saint Venant–Kirchhoff and damage examples were generated using the SVPC LP algorithm and are archived on Zenodo: [Zenodo record (DOI: 10.5281/zenodo.25187941)](https://doi.org/10.5281/zenodo.25187941).


## Usage

```
pip install torch numpy matplotlib
python example_KSD.py
```

Each script loads the trained networks, prints the training statistics and errors reported in the paper, and exports the plot data to `results/`. Set `TRAIN = True` at the top of a script to retrain.

## Acknowledgement

The authors gratefully acknowledge funding from the German Research Foundation (DFG) within the Priority Programme 2256 [*Variational Methods for Predicting Complex Phenomena in Engineering Structures and Materials*](https://www.uni-regensburg.de/mathematik/forschen/verbundprojekte/spp-2256/) (project number 441154176, reference IDs PE1464/7-2 and PE2143/5-2), and from the Bavarian State Ministry of Science and the Arts for the Augsburg AI Production Network as part of the High-Tech Agenda Plus.

<p>
  <a href="https://www.uni-regensburg.de/mathematik/forschen/verbundprojekte/spp-2256/"><img src="docs/logos/spp2256-logo.png" alt="SPP 2256" height="70"></a>
  &emsp;
  <img src="docs/logos/KIProNetAugsburg.png" alt="AI Production Network Augsburg" height="70">
  &emsp;
  <img src="docs/logos/UniALogoCFP.png" alt="University of Augsburg, Centre for Future Production" height="70">
</p>

## Contact
 
Institute of Mathematics, University of Augsburg
 
- Loïc Balazi, loic.balazi@uni-a.de
- Timo Neumeier, timo.neumeier@uni-a.de
- Malte A. Peter, malte.peter@uni-a.de
- Daniel Peterseim, daniel.peterseim@uni-a.de
 
## License
 
MIT License, see [LICENSE](LICENSE).

