#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Neural network compression of the polyconvex envelope of the Saint Venant-Kirchhoff energy density with determinant constraint in three spatial dimensions.
The reference envelope is computed beforehand by SVPC LP (https://github.com/TmNmr/SVPC).
The datasets are stored in the Zenodo record (DOI: 10.5281/zenodo.25187941) https://doi.org/10.5281/zenodo.25187941 .
Networks with softplus activations (beta = 20).

set TRAIN = True to retrain the networks instead of loading the trained ones from the models folder

@author: Timo Neumeier, timo.neumeier@uni-a.de
"""


import os
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import TensorDataset

from polyenv_compression import (build_model, train_model, save_models, load_models, predict, gradients, errors, violations,
                                  pm, write_dat, SymmetryGroup)

from examples import load_learning_data, Phi_STVK_SOd

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# #############################################################################
TRAIN = False       # True: train the networks, False: load the trained networks
RESUME = None      # with TRAIN: file of an interrupted training, e.g. "models/STVK/<name>_<date>.pt", to be completed
PLOTTING = True   # show figures
EXPORT = True      # export .dat files for pgfplots to results/

# #############################################################################
# Learning setup
learning_setup = {
    "d": 3,
    "hiddendims": [20, 25, 30],
    "act": "sp",
    "posproj": "sp",
    "lr": 0.001,
    "batch_size": 128,
    "patience": 5,
    "n_epochs_max": 250,
    "lam_sym": 1.0,
    "lam_ineq": 2.0,
    "nr_runs": 10,
}

name = "STVK_softplus"
folder = "models/STVK"   # trained networks, created if not available
filename_models = f"{folder}/{name}.pt"
filename_data = "data/STVK/STVK_learning_data.npz"
filename_slices = "data/STVK/STVK_cross_sections.npz" 
filename_gradslice = "data/STVK/STVK_gradient_slice.npz"
nu_min, nu_max = 0.4, 1.4  # learning domain [nu_min, nu_max]^3
run_idx = 0                # realisation for the learning curves
print(f"\nexample {name}")

# #############################################################################
# Load learning data
points, Phipc_delta_vs, Phi_vs = load_learning_data(filename_data)
X = torch.from_numpy(points).float()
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
print(f"Average training time {pm([times[j] / 60 for j in models])} minutes")
print(f"Average training loss in the best epoch {pm([train_losses[j]['total'][best[j]] for j in models])}")
print(f"Average minimum validation loss {pm([val_losses[j]['total'][best[j]] for j in models])}")

# #############################################################################
# Errors on the learning data
errs = [errors(pred, Phipc_delta_vs) for pred in predict(models, X)]
print(f"\nMean squared error on the learning data {pm([e['mse'] for e in errs])}")
print(f"Mean error {pm([e['mean'] for e in errs])}")
print(f"Relative quadratic error {pm([e['rel quad'] for e in errs])}")
print(f"Relative maximum error {pm([e['rel max'] for e in errs])}")

# #############################################################################
# Violations of the envelope inequality and of the symmetry, on the learning data
# and on a layer of width 0.1 outside the learning box
xx = torch.linspace(nu_min - 0.1, nu_max + 0.1, 61)
grid = torch.stack(torch.meshgrid(xx, xx, xx, indexing="ij"), -1).reshape(-1, 3)
grid = grid[((grid < nu_min - 1e-6) | (grid > nu_max + 1e-6)).any(dim=1)]
X_out = torch.cat([grid * torch.tensor(s) for s in ([1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.])])
print("\nLargest violations (max over the network realisations):")
for label, x in (("learning data", X), ("outside the learning box", X_out)):
    ineq, sym = violations(models, x, Phi_STVK_SOd(x))
    print(f"{label}: envelope inequality {ineq.max():.3e}, symmetry {sym.max():.3e}")

print(f"max (Phipc_delta - Phi) on the learning data: {np.max(Phipc_delta_vs - Phi_vs):.1e}")

# #############################################################################
# Cross-sections (nu1, nu1, nu1), (nu1, nu1, 1), (nu1, 1, 1)
data = np.load(filename_slices)
x_slice = data["x"]
inside = (x_slice >= nu_min - 1e-10) & (x_slice <= nu_max + 1e-10)   # points in the learning domain
slices = {}
print("")
for s in ("tri", "bi", "uni"):
    points_s = torch.from_numpy(data[f"points_{s}"]).float()
    pred = predict(models, points_s)
    slices[s] = {"Phi": Phi_STVK_SOd(torch.from_numpy(data[f"points_{s}"])).numpy(), "Phipc_delta": data[f"Phipc_delta_vs_{s}"],
                 "mean": pred.mean(0), "std": pred.std(0, ddof=1)}
    err = abs(slices[s]["mean"] - slices[s]["Phipc_delta"])
    print(f"Max pointwise error on the {s} cross-section: {err[inside].max():.5f} in the learning domain "
          f"(relative to the max of Phipc_delta: {err[inside].max() / slices[s]['Phipc_delta'][inside].max():.4f}), "
          f"{err.max():.5f} on [{x_slice.min()}, {x_slice.max()}]")
    if EXPORT:
        write_dat(f"results/{name}_crosssection_{s}.dat", ["nu1", "Phi", "Phipc_delta", "PhipcNN", "PhipcNN_std"],
                  [x_slice, slices[s]["Phi"], slices[s]["Phipc_delta"], slices[s]["mean"], slices[s]["std"]])


# #############################################################################
# Slice nu3 = 1, (nu1, nu2) in [0.3, 1.5]^2, i.e. also outside the learning domain: error of the averaged prediction
# w.r.t. the SVPC LP envelope, violation of the envelope inequality and deviation from the Pi_3-symmetry
filename_slice = "data/STVK/STVK_slice_nu3_1.npz"
data_s = np.load(filename_slice)
order = np.lexsort((data_s["nus"][:, 0], data_s["nus"][:, 1]))   # nu1 varies within each row of the grid
points_s = data_s["nus"][order]
Phipc_delta_s = data_s["Phipc_delta_vs"][order]
Phi_s = Phi_STVK_SOd(torch.from_numpy(points_s)).numpy()
x_s = torch.from_numpy(points_s).float()
pred_s = predict(models, x_s)                                     # (realisations, points)
group = SymmetryGroup(3)
pred_g = np.stack([predict(models, x_s[:, perm] * sign) for perm, sign in zip(group.perm, group.sign)])

# pointwise fields of the averaged prediction (exported) and of the single realisations
pred_mean = pred_s.mean(0)
err_s = np.abs(pred_mean - Phipc_delta_s)
ineq_s = np.maximum(pred_mean - Phi_s, 0)
sym_s = np.abs(pred_g.mean(1) - pred_mean).max(0)
ineq_runs = np.maximum(pred_s - Phi_s, 0)                         # (realisations, points)
sym_runs = np.abs(pred_g - pred_s).max(0)                         # (realisations, points)

inside_s = np.all((points_s[:, :2] >= nu_min - 1e-10) & (points_s[:, :2] <= nu_max + 1e-10), 1)
n_s = int(round(np.sqrt(len(points_s))))
print(f"\nSlice nu3 = {points_s[0, 2]}, (nu1, nu2) in [{points_s[:, 0].min()}, {points_s[:, 0].max()}]^2, "
      f"{n_s} x {n_s} points, averaged prediction (single realisations: max over all realisations):")
for label, mask in (("learning domain", inside_s), ("outside the learning domain", ~inside_s)):
    if not mask.any():
        continue
    fin = mask & np.isfinite(Phipc_delta_s)
    print(f"{label}: max error {err_s[fin].max():.3e} (relative {err_s[fin].max() / np.abs(Phipc_delta_s[fin]).max():.2%}), "
          f"mean error {err_s[fin].mean():.3e}; envelope inequality {ineq_s[mask].max():.3e} "
          f"({ineq_runs[:, mask].max():.3e}), symmetry {sym_s[mask].max():.3e} ({sym_runs[:, mask].max():.3e})")
for label, field in (("envelope inequality", ineq_s), ("symmetry", sym_s)):
    if field.max() == 0:
        print(f"note: no violation of the {label} on the slice, add 'point meta max=1e-6' to its plot in STVK_slice.tex")

# sign of the error: where the envelope is tight (Phipc_delta = Phi), the envelope inequality is violated iff the
# prediction overestimates; where it is relaxed (Phipc_delta < Phi), only if the error exceeds the gap Phi - Phipc_delta
gap_s = Phi_s - Phipc_delta_s
tight_s = gap_s <= 1e-6 * np.maximum(1, Phi_s)
print(f"check: max |Phi - Phi_vs (SVPC data)| = {np.abs(Phi_s - data_s['Phi_vs'][order]).max():.1e}, "
      f"max (Phipc_delta - Phi) = {-gap_s.min():.1e}")
for label, mask in (("learning domain", inside_s), ("outside the learning domain", ~inside_s)):
    for kind, sub in (("tight", mask & tight_s), ("relaxed", mask & ~tight_s)):
        if sub.any():
            sgn = pred_mean[sub] - Phipc_delta_s[sub]
            print(f"{label}, {kind} ({sub.sum()} points): signed error in [{sgn.min():.2e}, {sgn.max():.2e}], "
                  f"underestimation at {np.mean(sgn < 0):.0%}, mean gap {gap_s[sub].mean():.2e}, "
                  f"min (Phi - prediction) {(Phi_s - pred_mean)[sub].min():.2e}")
if EXPORT:
    write_dat(f"results/{name}_slice_nu3_1.dat", ["nu1", "nu2", "Phipc_delta", "PhipcNN", "err", "ineq", "sym"],
              [points_s[:, 0], points_s[:, 1], Phipc_delta_s, pred_mean, err_s, ineq_s, sym_s], rows=n_s)
    # maxima within the learning domain, red markers in the colour bars of STVK_slice.tex
    with open(f"results/{name}_slice_nu3_1_max.tex", "w") as f:
        for macro, field in (("SliceErrMaxIn", err_s), ("SliceIneqMaxIn", ineq_s), ("SliceSymMaxIn", sym_s)):
            f.write(f"\\def\\{macro}{{{np.nanmax(field[inside_s]):.4e}}}\n")
            

# #############################################################################
# Gradients on the slice nu3 = 1 (= principal first Piola-Kirchhoff stresses)
data_g = np.load(filename_gradslice)
order = np.lexsort((data_g["points"][:, 0], data_g["points"][:, 1]))   # nu1 varies within each row of the grid
points_np = data_g["points"][order]
Phipc_delta_g = data_g["Phipc_delta_points"][order]
grad_delta = data_g["GradPhipc_delta_points"][order]
points_g = torch.from_numpy(points_np).float()
grads = gradients(models, points_g)
grad_NN = grads.mean(0)
err_grad = np.linalg.norm(grad_NN - grad_delta, axis=-1)
err_grad_runs = np.linalg.norm(grads - grad_delta, axis=-1).max(1)
print(f"\nGradient on the slice nu3 = {points_np[0, 2]}: max error {err_grad.max():.4e}, "
      f"mean error {err_grad.mean():.4e}, relative max error "
      f"{err_grad.max() / np.linalg.norm(grad_delta, axis=-1).max():.4f}")
print(f"Max gradient error of the single realisations {pm(err_grad_runs)}")
n = int(round(np.sqrt(points_g.shape[0])))
if EXPORT:
    write_dat(f"results/{name}_gradslice.dat",
              ["nu1", "nu2", "Phipc_delta", "PhipcNN", "dPhipc_delta1", "dPhipc_delta2", "dPhipc_delta3",
               "dPhipcNN1", "dPhipcNN2", "dPhipcNN3", "err_grad"],
              [points_np[:, 0], points_np[:, 1], Phipc_delta_g, predict(models, points_g).mean(0),
               grad_delta[:, 0], grad_delta[:, 1], grad_delta[:, 2], grad_NN[:, 0], grad_NN[:, 1], grad_NN[:, 2],
               err_grad], rows=n)
    # every 4th point in both directions for quiver plots (components nu1, nu2)
    sub = np.arange(n * n).reshape(n, n)[::4, ::4].flatten()
    write_dat(f"results/{name}_quiver.dat", ["nu1", "nu2", "u_delta", "v_delta", "u_NN", "v_NN"],
              [points_np[sub, 0], points_np[sub, 1], grad_delta[sub, 0], grad_delta[sub, 1],
               grad_NN[sub, 0], grad_NN[sub, 1]])

# #############################################################################
# Learning curves of one realisation
if EXPORT:
    tl, vl = train_losses[run_idx], val_losses[run_idx]
    write_dat(f"results/{name}_learningcurves_run{run_idx}.dat",
              ["epoch", "train", "val", "val_mse", "val_sym_weighted", "val_ineq_weighted"],
              [np.arange(1, len(tl["total"]) + 1), tl["total"], vl["total"], vl["mse"],
               learning_setup["lam_sym"] * np.array(vl["sym"]), learning_setup["lam_ineq"] * np.array(vl["ineq"])])
    print(f"\nexported the .dat files to results/")

# #############################################################################
# Plotting
if PLOTTING:
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, s in zip(axs, ("tri", "bi", "uni")):
        ax.plot(x_slice, slices[s]["Phi"], label=r"$\Phi$")
        ax.plot(x_slice, slices[s]["Phipc_delta"], ":", label=r"$\Phi^{pc}_\delta$")
        ax.plot(x_slice, slices[s]["mean"], "--", label=r"$\Phi^{pc}_{NN}$")
        ax.fill_between(x_slice, slices[s]["mean"] - slices[s]["std"], slices[s]["mean"] + slices[s]["std"],
                        alpha=0.3, label=r"$\pm\sigma$")
        ax.axvline(nu_min, color="gray", ls="--")
        ax.axvline(nu_max, color="gray", ls="--")
        ax.set_ylim(0, 1.1 * np.max(slices[s]["Phipc_delta"]))
        ax.set_title(s)
        ax.set_xlabel(r"$\nu_1$")
    axs[0].legend()
    plt.show()

    X_g, Y_g = points_np[:, 0].reshape(n, n), points_np[:, 1].reshape(n, n)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, g, title in ((axs[0], grad_delta, r"$\nabla\Phi^{pc}_\delta$"), (axs[1], grad_NN, r"$\nabla\Phi^{pc}_{NN}$")):
        ax.quiver(X_g[::4, ::4], Y_g[::4, ::4], g[:, 0].reshape(n, n)[::4, ::4], g[:, 1].reshape(n, n)[::4, ::4])
        ax.set_title(title)
    pcm = axs[2].pcolormesh(X_g, Y_g, err_grad.reshape(n, n))
    fig.colorbar(pcm, ax=axs[2])
    axs[2].set_title(r"$|\nabla\Phi^{pc}_{NN} - \nabla\Phi^{pc}_\delta|$")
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
    
    
    
    
    
    
    
    

