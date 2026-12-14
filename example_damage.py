#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Neural network based compression of the polyconvex envelope of the pseudo-time incremental
energy density of the isotropic damage model in two spatial dimensions, Saint Venant-Kirchhoff or neo-Hookean based.
Function depending on the internal variable alpha_k. 
The networks compress the polyconvex envelope of the normalised function Phi_tilde; the envelope of Phi
is recovered by adding the shift Phi_shift. 
The reference envelopes are computed beforehand by SVPC LP (https://github.com/TmNmr/SVPC).
The datasets are stored in the Zenodo record (DOI: 10.5281/zenodo.25187941) https://doi.org/10.5281/zenodo.25187941 .

set TRAIN = True to retrain the networks instead of loading the trained ones from the models folder

@author: Timo Neumeier, timo.neumeier@uni-a.de
"""


import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import TensorDataset

from polyenv_compression import (build_model, train_model, save_models, load_models, predict, errors, violations, pm,
                                 write_dat)
from examples import load_damage_learning_data

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# #############################################################################
TRAIN = False      # True: train the networks, False: load the trained networks
RESUME = None      # with TRAIN: file of an interrupted training, e.g. "models/damage/<name>_<date>.pt", to be completed
PLOTTING = True    # show figures
EXPORT = True      # export .dat files for pgfplots to results/

example = "STVK"   # "STVK" (Saint Venant-Kirchhoff based) or "NH" (neo-Hookean based)

# #############################################################################
# Learning setup
learning_setup = {
    "d": 2,
    "p": 1,
    "hiddendims": [30, 60, 60],
    "hiddendims_param": [15, 30, 30],
    "act": "relu",
    "posproj": "relu",
    "lr": 0.001,
    "batch_size": 512,
    "patience": 10,
    "n_epochs_max": 100,
    "lam_sym": 2.0,
    "lam_ineq": 4.0,
    "nr_runs": 10,
}
alpha_max = 4.0    # alpha_infty: alpha_k <= alpha_max for the learning, alpha_max is used for larger alpha_k
name = f"damage_{example}"
folder = "models/damage"   # trained networks, created if not available
filename_models = f"{folder}/{name}.pt"
filename_data = f"data/damage/{name}_learning_data.npz"        # learning data, Phi_tilde and its envelope
filename_bench = f"data/damage/{name}_benchmark_data.npz"      # 100 x 100 grid, further alpha_k
filename_slices = f"data/damage/{name}_cross_sections.npz"     # diagonal (nu1, nu1), shifted for a given nu_k
run_idx = 0        # realisation for the learning curves
print(f"\nexample {name}")
        
# #############################################################################
# Learning data, x = (nu1, nu2, alpha_k)
x_np, Phipc_delta_vs, Phi_vs, alphas_learning = load_damage_learning_data(filename_data, alpha_max)
X = torch.from_numpy(x_np).float()
dataset = TensorDataset(X, torch.from_numpy(Phipc_delta_vs).float().unsqueeze(1),
                        torch.from_numpy(Phi_vs).float().unsqueeze(1))

# #############################################################################
# Training or loading of the networks; with RESUME, only the realisations missing in that file are
# trained, the seeds make the result independent of interruptions
if TRAIN:
    torch.set_num_threads(1)
    if RESUME is None:
        filename_models = f"{folder}/{name}_{time.strftime('%Y%m%d_%H%M')}.pt"
        models, train_losses, val_losses, times = {}, {}, {}, {}
    else:
        filename_models = RESUME
        learning_setup, models, train_losses, val_losses, times = load_models(filename_models, learning_setup)
        print(f"\ncontinuing the training in {filename_models}, realisations {list(models)} available")
    for j in range(learning_setup["nr_runs"]):
        if j in models:
            continue
        print(f"\n Started {j} / {learning_setup['nr_runs']}")
        torch.manual_seed(j)   # reproducible realisations: initialisation, random split and shuffling
        model = build_model(learning_setup)
        tic = time.perf_counter()
        train_losses[j], val_losses[j] = train_model(
            model, dataset, n_epochs_max=learning_setup["n_epochs_max"], lr=learning_setup["lr"],
            batch_size=learning_setup["batch_size"], patience=learning_setup["patience"],
            lam_ineq=learning_setup["lam_ineq"], lam_sym=learning_setup["lam_sym"])
        times[j] = time.perf_counter() - tic
        models[j] = model.eval()
        print(f"Finished training in {times[j]:.1f} s")
        save_models(filename_models, learning_setup, models, train_losses, val_losses, times)
    print(f"\nsaved the trained networks to {filename_models}")
else:
    learning_setup, models, train_losses, val_losses, times = load_models(filename_models, learning_setup)

nr_runs = len(models)
nr_params = sum(p.numel() for p in models[0].parameters())
print(f"\n{nr_runs} network realisations with {nr_params} parameters each")

# #############################################################################
# Training statistics
best = {j: int(np.argmin(val_losses[j]["total"])) for j in models}   # epoch of the returned networks
print(f"Average number of epochs {pm([len(train_losses[j]['total']) for j in models])}, "
      f"best epoch {pm([best[j] + 1 for j in models])}")
print(f"Average training time {pm([times[j] / 60 for j in models])} minutes = {pm([times[j] / 3600 for j in models])} hours")
print(f"Average training loss in the best epoch {pm([train_losses[j]['total'][best[j]] for j in models])}")
print(f"Average minimum validation loss {pm([val_losses[j]['total'][best[j]] for j in models])}")

# #############################################################################
# Errors of the predictions of Phi_tilde^pc w.r.t. the SVPC LP envelopes Phi_tilde^pc_delta on the
# benchmark grid for different alpha_k (alpha_max is used for alpha_k > alpha_max);
# mean and standard deviation over the network realisations
data = np.load(filename_bench)
finite = np.all(data["Phi1pc_delta_a_vs"] < np.inf, 0)
nus_b = torch.from_numpy(data["nus"][finite]).float()
alphas_b = data["alphas"]
print(f"\nBenchmark data: {nus_b.shape[0]} points in [{nus_b.min():.4g}, {nus_b.max():.4g}]^2, "
      f"{len(alphas_b)} values of alpha_k")
# Phi_shift is constant in nu_{k+1}: the absolute errors of the re-shifted envelopes Phi^pc coincide with these,
# the relative errors only for Phi_shift = 0 (the benchmark data has nu_k = data["vk"], i.e. Phi_shift != 0)
print(f"max |Phi_shift| on the benchmark data {np.abs(data['Phi2_a_vs'][:, finite]).max():.2e}")
err_alpha = {key: np.zeros((len(alphas_b), nr_runs)) for key in ("mean", "rel quad", "rel max")}
ineq_max, sym_max, abs_max = 0.0, 0.0, 0.0
for i, alpha in enumerate(alphas_b):
    x = torch.cat([nus_b, torch.full((nus_b.shape[0], 1), min(alpha, alpha_max))], dim=1)
    pred = predict(models, x)
    for j in range(nr_runs):
        e = errors(pred[j], data["Phi1pc_delta_a_vs"][i, finite])
        for key in err_alpha:
            err_alpha[key][i, j] = e[key]
    ineq, sym = violations(models, x, torch.from_numpy(data["Phi1_a_vs"][i, finite]).float(), d=2)
    ineq_max, sym_max = max(ineq_max, ineq.max()), max(sym_max, sym.max())
    abs_max = max(abs_max, np.abs(pred - data["Phi1pc_delta_a_vs"][i, finite]).max()) 

print("alpha_k   mean error            rel quad error        rel max error")
for i, alpha in enumerate(alphas_b):
    print(f"{alpha:5.2f}   " + "   ".join(f"{err_alpha[key][i].mean():.2e} +- {err_alpha[key][i].std():.1e}"
                                         for key in err_alpha))
print(f"Largest violations on the benchmark grid (max over alpha_k and the network realisations): "
      f"envelope inequality {ineq_max:.3e}, symmetry {sym_max:.3e}")
print(f"Largest absolute error on the benchmark grid (max over alpha_k and the network realisations): {abs_max:.3e}")

torch.set_num_threads(1)
with torch.no_grad():
    models[0](x)
    tic = time.perf_counter()
    models[0](x)
    toc = time.perf_counter()
print(f"Prediction of one envelope on the {nus_b.shape[0]} benchmark points with a single network on a "
      f"single core: {toc - tic:.3f} s")

if EXPORT:
    write_dat(f"results/{name}_errors_alpha.dat",
              ["alpha", "mean_err", "mean_err_std", "rel_quad_err", "rel_quad_err_std", "rel_max_err", "rel_max_err_std"],
              [alphas_b] + [f(err_alpha[key], 1) for key in err_alpha for f in (np.mean, np.std)])

# #############################################################################
# Cross-sections along the diagonal (nu1, nu1) for given nu_k and alpha_k, re-shifted predictions
data_s = np.load(filename_slices)
nus_s, alphas_s = data_s["nus"], data_s["alphas"]
nus_s = np.vstack((-nus_s[::-1], nus_s))           # both branches (nu1, nu1) with nu1 < 0 and nu1 > 0
mirror = lambda v: np.concatenate((v[::-1], v))     # reference values, invariant under nu -> -nu (Pi_d)
x_slice = nus_s[:, 0]
slices = {}
print(f"\nCross-sections for nu_k = {data_s['vk']}, {len(x_slice)} points on [{x_slice.min():.4g}, {x_slice.max():.4g}]")
for i, alpha in enumerate(alphas_s):
    x = torch.from_numpy(np.column_stack([nus_s, np.full(nus_s.shape[0], min(alpha, alpha_max))])).float()
    pred = predict(models, x) + mirror(data_s["Phi2_a_vs"][i])
    slices[alpha] = {"Phi": mirror(data_s["Phi_a_vs"][i]), "Phipc_delta": mirror(data_s["Phipc_delta_a_vs"][i]),
                     "mean": pred.mean(0), "std": pred.std(0, ddof=1)}
    fin = np.isfinite(slices[alpha]["Phipc_delta"])
    print(f"alpha_k = {alpha}: max pointwise error of the averaged prediction "
          f"{abs(slices[alpha]['mean'] - slices[alpha]['Phipc_delta'])[fin].max():.5f}")
    if EXPORT:
        write_dat(f"results/{name}_crosssection_alpha{alpha}.dat", ["nu1", "Phi", "Phipc_delta", "PhipcNN", "PhipcNN_std"],
                  [x_slice, slices[alpha]["Phi"], slices[alpha]["Phipc_delta"], slices[alpha]["mean"], slices[alpha]["std"]])

# #############################################################################
# Learning data along the diagonal (nu1, nu1) and learning curves of one realisation
if EXPORT:
    diag = x_np[:, 0] == x_np[:, 1]
    blocks = []
    for alpha in alphas_learning:
        sel = np.where(diag & (x_np[:, 2] == alpha))[0]
        sel = sel[np.argsort(x_np[sel, 0])]
        blocks.append(np.column_stack([x_np[sel, 0], Phipc_delta_vs[sel], x_np[sel, 2]]))
    blocks = np.vstack(blocks)
    write_dat(f"results/{name}_learningdata_diag.dat", ["nu1", "Phipc_tilde", "alpha"],
              [blocks[:, 0], blocks[:, 1], blocks[:, 2]], rows=len(sel))

    tl, vl = train_losses[run_idx], val_losses[run_idx]
    write_dat(f"results/{name}_learningcurves_run{run_idx}.dat",
              ["epoch", "train", "val", "val_mse", "val_sym_weighted", "val_ineq_weighted"],
              [np.arange(1, len(tl["total"]) + 1), tl["total"], vl["total"], vl["mse"],
               learning_setup["lam_sym"] * np.array(vl["sym"]), learning_setup["lam_ineq"] * np.array(vl["ineq"])])
    print("\nexported the .dat files to results/")

# #############################################################################
# Plotting
if PLOTTING:
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key in zip(axs, err_alpha):
        ax.errorbar(alphas_b, err_alpha[key].mean(1), err_alpha[key].std(1), fmt="o", capsize=4)
        ax.set_title(f"{key} error")
        ax.set_xlabel(r"$\alpha_k$")
    plt.show()

    fig, axs = plt.subplots(1, len(alphas_s), figsize=(5 * len(alphas_s), 4), squeeze=False)
    for ax, alpha in zip(axs[0], alphas_s):
        sl = slices[alpha]
        ax.plot(x_slice, sl["Phi"], label=r"$\Phi$")
        ax.plot(x_slice, sl["Phipc_delta"], ":", label=r"$\Phi^{pc}_\delta$")
        ax.plot(x_slice, sl["mean"], "--", label=r"$\Phi^{pc}_{NN}$")
        ax.fill_between(x_slice, sl["mean"] - sl["std"], sl["mean"] + sl["std"], alpha=0.3, label=r"$\pm\sigma$")
        ax.set_title(fr"$\alpha_k$ = {alpha}")
        ax.set_xlabel(r"$\nu_1$")
    axs[0, 0].legend()
    plt.show()

    tl, vl = train_losses[run_idx], val_losses[run_idx]
    epochs = np.arange(1, len(tl["total"]) + 1)
    plt.figure()
    plt.plot(epochs, tl["total"], label="train")
    plt.plot(epochs, vl["total"], label="val")
    plt.plot(epochs, vl["mse"], label="val mse")
    plt.plot(epochs, learning_setup["lam_sym"] * np.array(vl["sym"]), label=r"val $\lambda_{sym}$ sym")
    plt.plot(epochs, learning_setup["lam_ineq"] * np.array(vl["ineq"]), label=r"val $\lambda_{ineq}$ ineq")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.legend()
    plt.show()
    
    
    