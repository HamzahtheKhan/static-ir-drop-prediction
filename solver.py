# Author: Hamzah
# Baseline 2D power grid solver for static IR drop

import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt


def build_power_grid(N=32, vdd=1.0, r_wire=0.05, bump_pitch=8):
    num_nodes = N * N
    g = 1.0 / r_wire

    # Place VDD bumps every bump_pitch nodes along both axes
    bump_mask = np.zeros((N, N), dtype=bool)
    bump_mask[::bump_pitch, ::bump_pitch] = True
    bump_nodes = set(np.where(bump_mask.ravel())[0])

    rows, cols, vals = [], [], []
    rhs = np.zeros(num_nodes, dtype=np.float64)

    def node_id(r, c):
        return r * N + c

    for r in range(N):
        for c in range(N):
            idx = node_id(r, c)
            if idx in bump_nodes:
                # Hold bump nodes at vdd
                rows.append(idx)
                cols.append(idx)
                vals.append(1.0)
                rhs[idx] = vdd
            else:
                diag_g = 0.0
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < N and 0 <= nc < N:
                        nb_idx = node_id(nr, nc)
                        diag_g += g
                        rows.append(idx)
                        cols.append(nb_idx)
                        vals.append(-g)
                rows.append(idx)
                cols.append(idx)
                vals.append(diag_g)

    G = sp.csr_matrix((vals, (rows, cols)), shape=(num_nodes, num_nodes))
    return G, rhs, bump_mask


def create_sample_workload(N=32):
    # Background leakage plus two active blocks
    current_map = np.full((N, N), 0.0005, dtype=np.float64)
    current_map[6:14, 6:15] = 0.012
    current_map[18:27, 17:26] = 0.009
    return current_map


def solve_ir_drop(N=32, vdd=1.0, r_wire=0.05, bump_pitch=8):
    G, rhs_base, bump_mask = build_power_grid(N, vdd, r_wire, bump_pitch)
    current_map = create_sample_workload(N)

    rhs = rhs_base.copy()
    non_bump = ~bump_mask.ravel()
    rhs[non_bump] = -current_map.ravel()[non_bump]

    t0 = time.perf_counter()
    voltages = spla.spsolve(G, rhs).reshape((N, N))
    solve_ms = (time.perf_counter() - t0) * 1000.0

    # IR drop in mV relative to VDD
    ir_drop_mv = (vdd - voltages) * 1000.0
    return current_map, ir_drop_mv, bump_mask, solve_ms


if __name__ == "__main__":
    current_map, ir_drop_mv, bump_mask, solve_ms = solve_ir_drop()

    print(f"spsolve runtime: {solve_ms:.3f} ms")
    print(f"Max IR drop:     {ir_drop_mv.max():.2f} mV")
    print(f"Mean IR drop:    {ir_drop_mv.mean():.2f} mV")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    im0 = axes[0].imshow(current_map * 1000.0, cmap="viridis")
    bump_r, bump_c = np.where(bump_mask)
    axes[0].scatter(
        bump_c,
        bump_r,
        s=22,
        facecolors="none",
        edgecolors="cyan",
        linewidths=1.2,
        label="VDD bumps",
    )
    axes[0].set_title("Current Load (mA) & VDD Bumps")
    axes[0].legend(loc="upper right", fontsize=8)
    plt.colorbar(im0, ax=axes[0], label="mA")

    im1 = axes[1].imshow(ir_drop_mv, cmap="inferno")
    axes[1].set_title(
        f"Static IR Drop (mV) | Peak: {ir_drop_mv.max():.1f} mV ({solve_ms:.2f} ms)"
    )
    plt.colorbar(im1, ax=axes[1], label="mV")

    plt.tight_layout()
    plt.savefig("ir_drop_step1.png", dpi=200)
    print("Saved plot to ir_drop_step1.png")