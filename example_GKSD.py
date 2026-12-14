#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Neural network compression of the polyconvex envelope of the generalised Kohn-Strang-Dolzmann function, depending on the two parameters lambda and alpha, in two spatial dimensions.
The polyconvex envelope is known analytically and provides the learning data and the reference.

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
from examples import Phi_GKSD, Phipc_GKSD, grid_1d

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# #############################################################################
TRAIN = False       # True: train the networks, False: load the trained networks
RESUME = None      # with TRAIN: file of an interrupted training, e.g. "models/GKSD/<name>_<date>.pt", to be completed
PLOTTING = True   # show figures
EXPORT = True      # export .dat files for pgfplots to results/

# #############################################################################
# Learning setup
learning_setup = {
    "d": 2,
    "p": 2,
    "hiddendims": [10, 20, 20],
    "hiddendims_param": [10, 20, 20],
    "act": "relu",
    "posproj": "relu",
    "lr": 0.001,
    "batch_size": 128,
    "patience": 5,
    "n_epochs_max": 300,
    "lam_sym": 20.0,
    "lam_ineq": 50.0,
    "nr_runs": 10,
}
name = "GKSD"
folder = "models/GKSD"   # trained networks, created if not available
filename_models = f"{folder}/{name}.pt"
r = 1.5                               # learning domain [-r, r]^2 for the signed singular values
N_data = 251                          # points per axis including 0, refined towards the origin as for KSD (grid_1d)
lams = torch.linspace(1, 2, 6)        # learning values of lambda, {1, 1.2, ..., 2}
alphas = torch.linspace(1, 2, 6)      # learning values of alpha
N_test = 100                          # uniform N_test x N_test grid for the errors
lams_test = np.linspace(0.9, 2.1, 20)     # parameter grid for the errors, also outside [1, 2]^2
alphas_test = np.linspace(0.9, 2.1, 20)
slices_setup = [(1.7, 1.3, 1.8), (2.3, 2.4, 1.5)]   # (lambda, alpha, r_slice): cross-sections for nu1 in [-r_slice, r_slice]
run_idx = 0                           # realisation for the learning curves
print(f"\nexample {name}")

# #############################################################################
# Learning data, x = (nu1, nu2, lambda, alpha)
xx = grid_1d(r, N_data)
X = torch.stack([t.reshape(-1) for t in torch.meshgrid(xx, xx, lams, alphas, indexing="ij")], dim=1)
dataset = TensorDataset(X, Phipc_GKSD(X).unsqueeze(1), Phi_GKSD(X).unsqueeze(1))
print(f"{X.shape[0]} learning data points")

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
print(f"Average training time {pm([times[j] / 60 for j in models])} minutes")
print(f"Average training loss in the best epoch {pm([train_losses[j]['total'][best[j]] for j in models])}")
print(f"Average minimum validation loss {pm([val_losses[j]['total'][best[j]] for j in models])}")

# #############################################################################
# Violations of the envelope inequality and of the symmetry on the learning data
ineq, sym = violations(models, X, Phi_GKSD(X), d=2)
print(f"\nLargest violations on the learning data (max over the network realisations): "
      f"envelope inequality {ineq.max():.3e}, symmetry {sym.max():.3e}")

# #############################################################################
# Errors of the averaged prediction w.r.t. the analytical envelope over the parameter space,
# each on a uniform grid of [-r, r]^2
xx_test = torch.linspace(-r, r, N_test)
V_test = torch.stack(torch.meshgrid(xx_test, xx_test, indexing="ij"), -1).reshape(-1, 2)
err_param = {key: np.zeros((len(lams_test), len(alphas_test))) for key in ("mean", "rel quad", "rel max")}
for i, lam in enumerate(lams_test):
    for k, alpha in enumerate(alphas_test):
        x = torch.cat([V_test, torch.tensor([[lam, alpha]]).expand(V_test.shape[0], 2)], dim=1)
        e = errors(predict(models, x.float()).mean(0), Phipc_GKSD(x.double()).numpy())
        for key in err_param:
            err_param[key][i, k] = e[key]
L_test, A_test = np.meshgrid(lams_test, alphas_test, indexing="ij")
inside = (L_test >= 1) & (L_test <= 2) & (A_test >= 1) & (A_test <= 2)
print(f"\nErrors of the averaged prediction on a uniform {N_test} x {N_test} grid of [-{r}, {r}]^2, "
      f"min - max over (lambda, alpha) in [1, 2]^2 / in [{lams_test[0]}, {lams_test[-1]}]^2:")
for key in err_param:
    print(f"{key} error {err_param[key][inside].min():.4f} - {err_param[key][inside].max():.4f} / "
          f"{err_param[key].min():.4f} - {err_param[key].max():.4f}")
if EXPORT:
    write_dat(f"results/{name}_paramspace_errors.dat", ["lam", "alpha", "mean_err", "rel_quad_err", "rel_max_err"],
              [L_test.flatten(), A_test.flatten(), err_param["mean"].flatten(), err_param["rel quad"].flatten(),
               err_param["rel max"].flatten()], rows=len(alphas_test))

# #############################################################################
# Cross-sections (nu1, 0) and (nu1, nu1) for fixed parameters
slices = {}
print("")
for lam, alpha, r_slice in slices_setup:
    x_slice = np.linspace(-r_slice, r_slice, 201)
    for s, v in (("uni", np.stack([x_slice, np.zeros_like(x_slice)], 1)), ("bi", np.stack([x_slice, x_slice], 1))):
        points_s = torch.from_numpy(np.column_stack([v, lam * np.ones_like(x_slice), alpha * np.ones_like(x_slice)]))
        pred = predict(models, points_s.float())
        sl = {"nu1": x_slice, "Phi": Phi_GKSD(points_s).numpy(), "Phipc": Phipc_GKSD(points_s).numpy(),
              "mean": pred.mean(0), "std": pred.std(0, ddof=1)}
        slices[(lam, alpha, s)] = sl
        err = abs(sl["mean"] - sl["Phipc"])
        print(f"lambda = {lam}, alpha = {alpha}: max pointwise error of the averaged prediction on the {s} "
              f"cross-section {err[abs(x_slice) <= r + 1e-10].max():.5f} for |nu1| <= {r}, {err.max():.5f} for "
              f"|nu1| <= {r_slice}")
        if EXPORT:
            write_dat(f"results/{name}_crosssection_{s}_lam{lam}_alpha{alpha}.dat",
                      ["nu1", "Phi", "Phipc", "PhipcNN", "PhipcNN_std"],
                      [x_slice, sl["Phi"], sl["Phipc"], sl["mean"], sl["std"]])

# #############################################################################
# Learning data along the diagonal (nu1, nu1) and learning curves of one realisation
if EXPORT:
    x_diag = np.linspace(-r, r, 101)
    v = np.vstack([np.column_stack([x_diag, x_diag, lam * np.ones_like(x_diag), alpha * np.ones_like(x_diag)])
                   for lam in lams.numpy() for alpha in alphas.numpy()])
    write_dat(f"results/{name}_learningdata_diag.dat", ["nu1", "Phipc", "lam", "alpha"],
              [v[:, 0], Phipc_GKSD(torch.from_numpy(v)).numpy(), v[:, 2], v[:, 3]], rows=len(x_diag))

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
    for ax, key in zip(axs, err_param):
        pcm = ax.pcolormesh(L_test, A_test, err_param[key])
        fig.colorbar(pcm, ax=ax)
        ax.set_title(f"{key} error")
        ax.set_xlabel(r"$\lambda$")
        ax.set_ylabel(r"$\alpha$")
    plt.show()

    fig, axs = plt.subplots(len(slices_setup), 2, figsize=(10, 4 * len(slices_setup)), squeeze=False)
    for row, (lam, alpha, r_slice) in enumerate(slices_setup):
        for ax, s in zip(axs[row], ("uni", "bi")):
            sl = slices[(lam, alpha, s)]
            ax.plot(sl["nu1"], sl["Phi"], label=r"$\Phi$")
            ax.plot(sl["nu1"], sl["Phipc"], ":", label=r"$\Phi^{pc}$")
            ax.plot(sl["nu1"], sl["mean"], "--", label=r"$\Phi^{pc}_{NN}$")
            ax.fill_between(sl["nu1"], sl["mean"] - sl["std"], sl["mean"] + sl["std"], alpha=0.3, label=r"$\pm\sigma$")
            ax.axvline(-r, color="gray", ls="--")
            ax.axvline(r, color="gray", ls="--")
            ax.set_title(fr"{s}, $\lambda$ = {lam}, $\alpha$ = {alpha}")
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
