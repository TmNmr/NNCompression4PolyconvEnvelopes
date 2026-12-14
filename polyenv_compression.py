#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Neural network compression of polyconvex envelopes of isotropic functions:
    network architectures (FICNN and PICNN on the minors of the signed singular values),
    loss functions, training loop, evaluation and data export.
The energy densities and learning data of the numerical examples are in examples.py.

@author: Timo Neumeier, timo.neumeier@uni-a.de
"""

import copy
import itertools
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split



# #############################################################################
# Neural network architecture
# #############################################################################
def minors(x):
    """Minors of the signed singular values x, 
    shape (..., 3) for d = 2 and (..., 7) for d = 3."""
    if x.shape[-1] == 2:
        m_x = torch.stack([x[..., 0], x[..., 1], x[..., 0] * x[..., 1]])
    elif x.shape[-1] == 3:
        m_x = torch.stack([x[..., 0], x[..., 1], x[..., 2],
                           x[..., 1] * x[..., 2], x[..., 0] * x[..., 2], x[..., 0] * x[..., 1],
                           x[..., 0] * x[..., 1] * x[..., 2]])
    return m_x.movedim(0, -1)


class NonNegativeLinearLayer(nn.Module):
    """Linear layer of the convex path with non-negative weights posproj(raw_weight)."""

    def __init__(self, in_dim, out_dim, posproj="relu", bias=False):
        super().__init__()
        self.raw_weight = nn.Parameter(torch.normal(0.1, 0.1, size=(out_dim, in_dim)))
        self.bias = nn.Parameter(torch.normal(0.0, 0.1, size=(out_dim,))) if bias else None
        if posproj == "relu":
            self.posproj = lambda x: F.relu(x) + 1e-6
        elif posproj == "sp":
            self.posproj = lambda x: F.softplus(x, beta=20)

    def forward(self, x):
        return F.linear(x, self.posproj(self.raw_weight), self.bias)


class LinearLayer(nn.Module):
    """Unconstrained linear layer."""

    def __init__(self, in_dim, out_dim, bias=True):
        super().__init__()
        self.raw_weight = nn.Parameter(torch.empty(out_dim, in_dim))
        self.bias = nn.Parameter(torch.normal(0.0, 0.1, size=(out_dim,))) if bias else None
        bound = 1 / math.sqrt(in_dim)
        with torch.no_grad():
            self.raw_weight.uniform_(-bound, bound)

    def forward(self, x):
        return F.linear(x, self.raw_weight, self.bias)


class SymmetryGroup(nn.Module):
    """Permutations combined with an even number of sign changes (Pi_d)."""

    def __init__(self, d):
        super().__init__()
        perms = list(itertools.permutations(range(d)))
        signs = [s for s in itertools.product([-1., 1.], repeat=d) if s.count(-1.) % 2 == 0]
        self.register_buffer("perm", torch.tensor(perms).repeat_interleave(len(signs), dim=0))
        self.register_buffer("sign", torch.tensor(signs).repeat(len(perms), 1))


class NNPoly(nn.Module):
    """Fully input convex neural network in the minors of the signed singular values.

    act: activation function, "relu" or "sp" (softplus, beta = 20)
    posproj: map ensuring non-negative weights of the convex path,
             "relu" (max(x, 0) + 1e-6) or "sp" (softplus, beta = 20)
    """

    def __init__(self, d, hiddendims=[10, 20], act="relu", posproj="relu"):
        super().__init__()
        self.sym_group = SymmetryGroup(d)
        self.d = d
        self.k_d = 2**d - 1
        self.dims = [self.k_d] + hiddendims + [1]

        self.layers = nn.ModuleList()
        self.passthroughlayers = nn.ModuleList()
        self.layers.append(LinearLayer(self.k_d, self.dims[1]))
        self.passthroughlayers.append(None)
        for i in range(1, len(self.dims) - 1):
            self.layers.append(NonNegativeLinearLayer(self.dims[i], self.dims[i + 1], posproj=posproj))
            self.passthroughlayers.append(LinearLayer(self.k_d, self.dims[i + 1]))

        if act == "relu":
            self.act = F.relu
        elif act == "sp":
            self.act = lambda x: F.softplus(x, beta=20)

    def forward(self, x):
        # lifting by the minors computation
        m_x = minors(x)
        z = self.act(self.layers[0](m_x))
        for i in range(1, len(self.layers)):
            z = self.layers[i](z) + self.passthroughlayers[i](m_x)
            if i < len(self.layers) - 1:
                z = self.act(z)
        return z


class NNPolyParam(nn.Module):
    """Partially input convex neural network (Amos et al. 2017), convex in the minors m_x of the
    signed singular values x[..., :d], without constraints in the p parameters zeta = x[..., d:]:
        u_{i+1} = act(Wtilde_i u_i + btilde_i),
        z_{i+1} = act(W^(z)_i (z_i * relu(W^(zu)_i u_i + b^(z)_i)) + W^(m)_i (m_x * (W^(mu)_i u_i + b^(m)_i))
                      + W^(u)_i u_i + b_i),   i = 0, ..., k - 1,
    with u_0 = zeta, z_0 = 0 (no W^(z)_0, W^(zu)_0), non-negative W^(z)_i for i >= 1, and without
    activation in the output layer z_k. The bias b_i belongs to Wu_layers[i].

    hiddendims: hidden layers of the convex path (z_1, ..., z_{k-1})
    hiddendims_param: hidden layers of the parameter path (u_1, ..., u_{k-1}), same number of layers
    act, posproj: as for NNPoly
    """

    def __init__(self, d, p, hiddendims=[10, 20, 20], hiddendims_param=[10, 20, 20], act="relu", posproj="relu"):
        super().__init__()
        self.sym_group = SymmetryGroup(d)
        self.d = d
        self.p = p
        self.k_d = 2**d - 1
        self.dims = [self.k_d] + hiddendims + [1]
        self.dims_param = [self.p] + hiddendims_param

        # Layers
        # 1, 2: convex path, z_0 = 0, hence no layers for i = 0
        self.Wz_layers = nn.ModuleList()
        self.Wzu_layers = nn.ModuleList()
        self.Wz_layers.append(None)
        self.Wzu_layers.append(None)
        for i in range(1, len(self.dims) - 1):
            self.Wz_layers.append(NonNegativeLinearLayer(self.dims[i], self.dims[i + 1], bias=False, posproj=posproj))
            self.Wzu_layers.append(LinearLayer(self.dims_param[i], self.dims[i], bias=True))

        # 3
        self.Wm_x_layers = nn.ModuleList(
            LinearLayer(self.k_d, self.dims[i + 1], bias=False)
            for i in range(len(self.dims) - 1)
        )

        # 4
        self.Wm_xu_layers = nn.ModuleList(
            LinearLayer(self.dims_param[i], self.k_d, bias=True)
            for i in range(len(self.dims) - 1)
        )

        # 5
        self.Wu_layers = nn.ModuleList(
            LinearLayer(self.dims_param[i], self.dims[i + 1], bias=True)
            for i in range(len(self.dims) - 1)
        )

        # 6: parameter path
        self.Wtildeu_layers = nn.ModuleList(
            LinearLayer(self.dims_param[i], self.dims_param[i + 1], bias=True)
            for i in range(len(self.dims_param) - 1)
        )

        if act == "relu":
            self.act = F.relu
        elif act == "sp":
            self.act = lambda x: F.softplus(x, beta=20)

    def forward(self, x):
        x, zeta = x[..., :self.d], x[..., self.d:]

        # Lifting of the signed singular values argument
        m_x, u = minors(x), zeta

        # first layer, z_0 = 0
        z = self.Wm_x_layers[0](m_x * self.Wm_xu_layers[0](u)) + self.Wu_layers[0](u)
        z = self.act(z)
        u = self.Wtildeu_layers[0](u)
        u = self.act(u)

        for i in range(1, len(self.Wz_layers)):
            z = self.Wz_layers[i](z * F.relu(self.Wzu_layers[i](u))) \
                + self.Wm_x_layers[i](m_x * self.Wm_xu_layers[i](u)) \
                + self.Wu_layers[i](u)

            if i < len(self.Wz_layers) - 1:
                z = self.act(z)
                u = self.Wtildeu_layers[i](u)
                u = self.act(u)
        return z


def build_model(setup):
    """FICNN (NNPoly) or, if the setup contains parameters p, PICNN (NNPolyParam)."""
    if "p" in setup:
        return NNPolyParam(setup["d"], setup["p"], setup["hiddendims"], setup["hiddendims_param"],
                           act=setup["act"], posproj=setup["posproj"])
    return NNPoly(setup["d"], setup["hiddendims"], act=setup["act"], posproj=setup["posproj"])



# #############################################################################
# Loss functions
# #############################################################################
def loss_mse(PhipcNN_x, Phipc_x):
    return torch.mean((PhipcNN_x - Phipc_x) ** 2)


def loss_ineq(PhipcNN_x, Phi_x):
    """Penalisation of the violation of the envelope inequality PhipcNN <= Phi."""
    return torch.mean(torch.clamp(PhipcNN_x - Phi_x, min=0.0) ** 2)


def loss_sym_group(model, x, d, group):
    """Penalisation of the non-symmetry, mean over all group elements and points; the group
    acts on the signed singular values x[:, :d], the parameters x[:, d:] are unchanged."""
    N, D = x.shape
    G = group.perm.shape[0]
    x_g = (x[:, :d][:, group.perm] * group.sign).permute(1, 0, 2)
    if D > d:
        x_g = torch.cat([x_g, x[:, d:].unsqueeze(0).expand(G, N, D - d)], dim=2)
    x_g = x_g.reshape(G * N, D)
    return (model(x).unsqueeze(0) - model(x_g).reshape(G, N, 1)).pow(2).mean()


def Loss(model, x, Phipc_x, Phi_x, d, lam_sym, lam_ineq):
    PhipcNN_x = model(x)
    loss = loss_mse(PhipcNN_x, Phipc_x)
    loss += lam_sym * loss_sym_group(model, x, d, model.sym_group)
    loss += lam_ineq * loss_ineq(PhipcNN_x, Phi_x)
    return loss



# #############################################################################
# Training loop
# #############################################################################
def train_model(model, dataset, n_epochs_max=500, lr=0.001, batch_size=256, patience=5, val_split=0.3,
                lam_ineq=1.0, lam_sym=1.0, silent=False):
    d = model.d
    sym_group = model.sym_group

    # split dataset
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_model_state = copy.deepcopy(model.state_dict())
    patience_counter = 0
    train_losses = {"total": [], "mse": [], "sym": [], "ineq": []}
    val_losses = {"total": [], "mse": [], "sym": [], "ineq": []}

    for epoch in range(n_epochs_max):
        # ---------------------------------------------------------------------
        # Training
        model.train()
        epoch_loss = {"total": 0.0, "mse": 0.0, "sym": 0.0, "ineq": 0.0}
        for xb, Phipc_xb, Phi_xb in train_loader:
            optimizer.zero_grad()
            loss = Loss(model, xb, Phipc_xb, Phi_xb, d, lam_sym, lam_ineq)
            loss.backward()
            optimizer.step()

            # loss and its contributions after the optimisation step
            with torch.no_grad():
                PhipcNN_xb = model(xb)
                mse = loss_mse(PhipcNN_xb, Phipc_xb)
                sym = loss_sym_group(model, xb, d, sym_group)
                ineq = loss_ineq(PhipcNN_xb, Phi_xb)
                epoch_loss["total"] += (mse + lam_sym * sym + lam_ineq * ineq).item() * xb.size(0)
                epoch_loss["mse"] += mse.item() * xb.size(0)
                epoch_loss["sym"] += sym.item() * xb.size(0)
                epoch_loss["ineq"] += ineq.item() * xb.size(0)
        for key in epoch_loss:
            train_losses[key].append(epoch_loss[key] / train_size)

        # ---------------------------------------------------------------------
        # Validation
        model.eval()
        epoch_loss = {"total": 0.0, "mse": 0.0, "sym": 0.0, "ineq": 0.0}
        with torch.no_grad():
            for xb, Phipc_xb, Phi_xb in val_loader:
                PhipcNN_xb = model(xb)
                mse = loss_mse(PhipcNN_xb, Phipc_xb)
                sym = loss_sym_group(model, xb, d, sym_group)
                ineq = loss_ineq(PhipcNN_xb, Phi_xb)
                epoch_loss["total"] += (mse + lam_sym * sym + lam_ineq * ineq).item() * xb.size(0)
                epoch_loss["mse"] += mse.item() * xb.size(0)
                epoch_loss["sym"] += sym.item() * xb.size(0)
                epoch_loss["ineq"] += ineq.item() * xb.size(0)
        for key in epoch_loss:
            val_losses[key].append(epoch_loss[key] / val_size)

        if not silent:
            print(f"Epoch {epoch}, Train Loss: {train_losses['total'][-1]:.6f}, Val Loss: {val_losses['total'][-1]:.6f}")

        # ---------------------------------------------------------------------
        # check early stopping
        if val_losses["total"][-1] < best_val_loss:
            best_val_loss = val_losses["total"][-1]
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping (patience {patience}) at epoch {epoch}")
                break

    model.load_state_dict(best_model_state)
    return train_losses, val_losses



# #############################################################################
# Saving and loading of the trained networks
# #############################################################################
def save_models(filename, learning_setup, models, train_losses, val_losses, times):
    # via a temporary file, so that an interruption of the training never leaves a damaged file
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    torch.save({"learning_setup": learning_setup,
                "models": {j: model.state_dict() for j, model in models.items()},
                "train_losses": train_losses, "val_losses": val_losses, "times": times}, filename + ".tmp")
    os.replace(filename + ".tmp", filename)


def load_models(filename, learning_setup=None):
    """Load trained networks; warns if they were trained with a different learning setup."""
    data = torch.load(filename, weights_only=True)
    setup = data["learning_setup"]
    if learning_setup is not None:
        for key, value in learning_setup.items():
            if setup.get(key) != value:
                print(f"WARNING: networks in {filename} were trained with {key} = {setup.get(key)}, not {value}")
    models = {}
    for j, state_dict in data["models"].items():
        models[j] = build_model(setup)
        models[j].load_state_dict(state_dict)
        models[j].eval()
    return setup, models, data["train_losses"], data["val_losses"], data["times"]



# #############################################################################
# Evaluation and data export
# #############################################################################
def predict(models, x):
    """Predictions of all network realisations, shape (nr_runs, number of points)."""
    with torch.no_grad():
        return torch.stack([model(x).flatten() for model in models.values()]).double().numpy()


def gradients(models, x):
    """Gradients w.r.t. the signed singular values x[:, :d] (parameters x[:, d:] excluded),
    shape (nr_runs, number of points, d)."""
    grads = []
    for model in models.values():
        x_ = x.clone().requires_grad_(True)
        grads.append(torch.autograd.grad(model(x_).sum(), x_)[0][:, :model.d])
    return torch.stack(grads).double().numpy()


def errors(pred, ref):
    """Mean error, relative quadratic and relative maximum error and mean squared error."""
    diff = pred - ref
    return {"mean": np.mean(abs(diff)),
            "rel quad": np.sqrt(np.sum(diff**2) / np.sum(ref**2)),
            "rel max": np.max(abs(diff)) / np.max(abs(ref)),
            "mse": np.mean(diff**2)}


def violations(models, x, Phi_x, d=None):
    """Largest violation of the envelope inequality and of the symmetry on the points x, per network;
    d: number of signed singular values in x (default: all columns, i.e. no parameters)."""
    d = x.shape[1] if d is None else d
    group = SymmetryGroup(d)
    ineq, sym = [], []
    for model in models.values():
        with torch.no_grad():
            PhipcNN_x = model(x).flatten()
            ineq.append(torch.clamp(PhipcNN_x - Phi_x, min=0).max().item())
            sym_g = []
            for g in range(group.perm.shape[0]):
                x_g = torch.cat([x[:, :d][:, group.perm[g]] * group.sign[g], x[:, d:]], dim=1)
                sym_g.append((PhipcNN_x - model(x_g).flatten()).abs().max().item())
            sym.append(max(sym_g))
    return np.array(ineq), np.array(sym)


def pm(values):
    """Mean and standard deviation of values in the form (a +- b) x 10^k."""
    mean, std = np.mean(values), np.std(values)
    k = int(np.floor(np.log10(abs(mean)))) if mean != 0 else 0
    if 0 <= k < 3:   # e.g. epochs or minutes, no power of ten
        k = 0
    digits = max(0, 1 - int(np.floor(np.log10(std / 10**k)))) if std > 0 else 2
    if k == 0:
        return f"{mean:.{digits}f} +- {std:.{digits}f}"
    return f"({mean / 10**k:.{digits}f} +- {std / 10**k:.{digits}f}) x 10^{k}"


def write_dat(filename, header, columns, rows=None):
    """Write columns to a .dat file for pgfplots; rows inserts an empty line after every
    `rows` lines (scanlines of a grid, e.g. for surf/mesh plots)."""
    data = np.column_stack(columns)
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    with open(filename, "w") as f:
        f.write(" ".join(header) + "\n")
        for i, line in enumerate(data):
            f.write(" ".join(f"{v:.8e}" for v in line) + "\n")
            if rows and (i + 1) % rows == 0:
                f.write("\n")
