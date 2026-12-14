#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Neural network compression of the polyconvex envelope of the Kohn-Strang-Dolzmann function in two spatial dimensions.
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
from examples import Phi_KSD, Phipc_KSD, grid_1d

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# #############################################################################
TRAIN = False      # True: train the networks, False: load the trained networks
RESUME = None      # with TRAIN: file of an interrupted training, e.g. "models/KSD/<name>_<date>.pt", to be completed
PLOTTING = True    # show figures
EXPORT = True      # export .dat files for pgfplots to results/

# #############################################################################
# Learning setup
learning_setup = {
    "d": 2,
    "hiddendims": [10, 20],
    "act": "relu",
    "posproj": "relu",
    "lr": 0.001,
    "batch_size": 128,
    "patience": 5,
    "n_epochs_max": 300,
    "lam_sym": 10.0,
    "lam_ineq": 50.0,
    "nr_runs": 20,
}
name = "KSD"
folder = "models/KSD"   # trained networks, created if not available
filename_models = f"{folder}/{name}.pt"
r = 1.05           # learning domain [-r, r]^2
N_data = 751       # points per axis, refined towards the origin by a quadratic transformation
N_test = 100       # uniform N_test x N_test grid for the errors
run_idx = 5        # realisation for the learning curves
print(f"\nexample {name}")

# #############################################################################
# Learning data
xx = grid_1d(r, N_data)
X = torch.stack(torch.meshgrid(xx, xx, indexing="ij"), -1).reshape(-1, 2)
dataset = TensorDataset(X, Phipc_KSD(X).unsqueeze(1), Phi_KSD(X).unsqueeze(1))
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
# Errors w.r.t. the analytical envelope on a uniform grid of the learning domain
xx_test = torch.linspace(-r, r, N_test)
X_test = torch.stack(torch.meshgrid(xx_test, xx_test, indexing="ij"), -1).reshape(-1, 2)
errs = [errors(pred, Phipc_KSD(X_test.double()).numpy()) for pred in predict(models, X_test)]
print(f"\nErrors on a uniform {N_test} x {N_test} grid of [-{r}, {r}]^2:")
print(f"Mean error {pm([e['mean'] for e in errs])}")
print(f"Relative quadratic error {pm([e['rel quad'] for e in errs])}")
print(f"Relative maximum error {pm([e['rel max'] for e in errs])}")

# #############################################################################
# Violations of the envelope inequality and of the symmetry on the learning data
ineq, sym = violations(models, X, Phi_KSD(X))
print(f"\nLargest violations on the learning data (max over the network realisations): "
      f"envelope inequality {ineq.max():.3e}, symmetry {sym.max():.3e}")

# #############################################################################
# Cross-sections (nu1, 0) and (nu1, nu1)
x_slice = np.linspace(-r, r, 251)
slices = {}
for s, points_s in (("uni", np.stack([x_slice, np.zeros_like(x_slice)], 1)), ("bi", np.stack([x_slice, x_slice], 1))):
    pred = predict(models, torch.from_numpy(points_s).float())
    slices[s] = {"Phi": Phi_KSD(torch.from_numpy(points_s)).numpy(), "Phipc": Phipc_KSD(torch.from_numpy(points_s)).numpy(),
                 "mean": pred.mean(0), "std": pred.std(0, ddof=1)}
    print(f"Max pointwise error of the averaged prediction on the {s} cross-section: "
          f"{abs(slices[s]['mean'] - slices[s]['Phipc']).max():.5f}")
    if EXPORT:
        write_dat(f"results/{name}_crosssection_{s}.dat", ["nu1", "Phi", "Phipc", "PhipcNN", "PhipcNN_std"],
                  [x_slice, slices[s]["Phi"], slices[s]["Phipc"], slices[s]["mean"], slices[s]["std"]])

# #############################################################################
# Learning curves of one realisation
if EXPORT:
    tl, vl = train_losses[run_idx], val_losses[run_idx]
    write_dat(f"results/{name}_learningcurves_run{run_idx}.dat",
              ["epoch", "train", "val", "val_mse", "val_sym_weighted", "val_ineq_weighted"],
              [np.arange(1, len(tl["total"]) + 1), tl["total"], vl["total"], vl["mse"],
               learning_setup["lam_sym"] * np.array(vl["sym"]), learning_setup["lam_ineq"] * np.array(vl["ineq"])])
    print("\nexported the .dat files to results/")

# #############################################################################
# Plotting
if PLOTTING:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, s, title in zip(axs, ("uni", "bi"), (r"$(\nu_1, 0)$", r"$(\nu_1, \nu_1)$")):
        ax.plot(x_slice, slices[s]["Phi"], label=r"$\Phi$")
        ax.plot(x_slice, slices[s]["Phipc"], ":", label=r"$\Phi^{pc}$")
        ax.plot(x_slice, slices[s]["mean"], "--", label=r"$\Phi^{pc}_{NN}$")
        ax.fill_between(x_slice, slices[s]["mean"] - slices[s]["std"], slices[s]["mean"] + slices[s]["std"],
                        alpha=0.3, label=r"$\pm\sigma$")
        ax.set_title(title)
        ax.set_xlabel(r"$\nu_1$")
    axs[0].legend()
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
    