import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded
from scipy.optimize import minimize_scalar

os.makedirs("Results_9_lab", exist_ok=True)
np.random.seed(42)

L = 10.0
D_avg = 103.0 / 3.0
t_max = 30.0 / np.sqrt(D_avg)
a_true = -1.0


def D_func(x):
    return x**2 + 1.0


def phi_func(x):
    return x * (10.0 - x) ** 5


def spatial_operator(U, D_half, h):
    res = np.zeros_like(U)
    res[1:-1] = (
        D_half[1:] * (U[2:] - U[1:-1]) - D_half[:-1] * (U[1:-1] - U[:-2])
    ) / (h**2)
    return res


def solve_explicit(N, M, a_val, phi_arr=None, psi_arr=None, store_all=False):
    h = L / N
    tau = t_max / M
    x = np.linspace(0.0, L, N + 1)
    x_half = x[:-1] + 0.5 * h
    D_half = D_func(x_half)

    U0 = phi_func(x) if phi_arr is None else phi_arr.copy()
    V0 = np.zeros_like(x) if psi_arr is None else psi_arr.copy()
    U0[0] = 0.0
    U0[-1] = 0.0

    U1 = U0 + tau * V0 + 0.5 * (tau**2) * (spatial_operator(U0, D_half, h) + a_val * U0)
    U1[0] = 0.0
    U1[-1] = 0.0

    if store_all:
        U_all = np.zeros((M + 1, N + 1))
        U_all[0] = U0
        U_all[1] = U1

    U_prev = U0
    U_curr = U1
    for n in range(1, M):
        U_next = (
            2.0 * U_curr
            - U_prev
            + (tau**2) * (spatial_operator(U_curr, D_half, h) + a_val * U_curr)
        )
        U_next[0] = 0.0
        U_next[-1] = 0.0
        if store_all:
            U_all[n + 1] = U_next
        U_prev, U_curr = U_curr, U_next

    if store_all:
        return x, np.linspace(0.0, t_max, M + 1), U_all
    return x, U_curr, U_prev


def solve_implicit(N, M, a_val, phi_arr=None, psi_arr=None, store_all=False):
    h = L / N
    tau = t_max / M
    x = np.linspace(0.0, L, N + 1)
    x_half = x[:-1] + 0.5 * h
    D_half = D_func(x_half)

    U0 = phi_func(x) if phi_arr is None else phi_arr.copy()
    V0 = np.zeros_like(x) if psi_arr is None else psi_arr.copy()
    U0[0] = 0.0
    U0[-1] = 0.0

    U1 = U0 + tau * V0 + 0.5 * (tau**2) * (spatial_operator(U0, D_half, h) + a_val * U0)
    U1[0] = 0.0
    U1[-1] = 0.0

    coef = 0.5 * (tau**2) / (h**2)
    n_in = N - 1
    ab = np.zeros((3, n_in))
    ab[0, 1:] = -coef * D_half[1:-1]
    ab[1, :] = 1.0 + coef * (D_half[1:] + D_half[:-1]) - 0.5 * a_val * (tau**2)
    ab[2, :-1] = -coef * D_half[1:-1]

    if store_all:
        U_all = np.zeros((M + 1, N + 1))
        U_all[0] = U0
        U_all[1] = U1

    U_prev = U0
    U_curr = U1
    for n in range(1, M):
        rhs = (
            2.0 * U_curr[1:-1]
            - U_prev[1:-1]
            + 0.5 * (tau**2) * (spatial_operator(U_prev, D_half, h)[1:-1] + a_val * U_prev[1:-1])
        )
        U_next = np.zeros_like(U_curr)
        U_next[1:-1] = solve_banded((1, 1), ab, rhs)
        if store_all:
            U_all[n + 1] = U_next
        U_prev, U_curr = U_curr, U_next

    if store_all:
        return x, np.linspace(0.0, t_max, M + 1), U_all
    return x, U_curr, U_prev


print(f"D_среднее = {D_avg:.4f}, t_max = {t_max:.4f}, a = {a_true}")

N_main, M_main = 100, 1200
x_main, t_main, U_exp_all = solve_explicit(N_main, M_main, a_true, store_all=True)
_, _, U_imp_all = solve_implicit(N_main, M_main, a_true, store_all=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
time_indices = [0, M_main // 4, M_main // 2, (3 * M_main) // 4, M_main]
for idx in time_indices:
    axes[0].plot(x_main, U_exp_all[idx], label=f"t = {t_main[idx]:.2f}")
axes[0].set_title("Эволюция волны U(t, x) (явная схема)")
axes[0].set_xlabel("Координата x")
axes[0].set_ylabel("U(t, x)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

T_grid, X_grid = np.meshgrid(t_main[::10], x_main, indexing="ij")
pcm = axes[1].pcolormesh(X_grid, T_grid, U_exp_all[::10, :], shading="auto", cmap="coolwarm")
fig.colorbar(pcm, ax=axes[1], label="Амплитуда U(t, x)")
axes[1].set_title("Пространственно-временная карта решения U(t, x)")
axes[1].set_xlabel("Координата x")
axes[1].set_ylabel("Время t")
plt.tight_layout()
plt.savefig("Results_9_lab/1_wave_solution.png", dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(x_main, U_exp_all[-1], label="Явная схема (крест)", linewidth=2.5)
ax.plot(x_main, U_imp_all[-1], "--", label="Неявная симметричная схема (σ = 0.5)", linewidth=2)
ax.set_title(f"Сравнение явной и неявной схем при t = {t_max:.2f}")
ax.set_xlabel("Координата x")
ax.set_ylabel("U(t_max, x)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("Results_9_lab/2_explicit_vs_implicit.png", dpi=150)
plt.show()

grids = [(25, 300), (50, 600), (100, 1200), (200, 2400)]
sols_exp = []
sols_imp = []
hs = []
for N_g, M_g in grids:
    hs.append(L / N_g)
    _, U_e, _ = solve_explicit(N_g, M_g, a_true)
    _, U_i, _ = solve_implicit(N_g, M_g, a_true)
    sols_exp.append(U_e)
    sols_imp.append(U_i)

def compute_runge_stats(sols, name):
    errs_l2 = []
    errs_inf = []
    for k in range(len(sols) - 1):
        diff = sols[k] - sols[k + 1][::2]
        errs_l2.append(np.sqrt(np.mean(diff**2)))
        errs_inf.append(np.max(np.abs(diff)))
    orders_l2 = [np.log2(errs_l2[k] / errs_l2[k + 1]) for k in range(len(errs_l2) - 1)]
    orders_inf = [np.log2(errs_inf[k] / errs_inf[k + 1]) for k in range(len(errs_inf) - 1)]
    print(f"\nПроверка порядка аппроксимации ({name}):")
    for k in range(len(errs_l2)):
        print(f"  Сетка {grids[k]} vs {grids[k+1]}: L2 = {errs_l2[k]:.4e}, Linf = {errs_inf[k]:.4e}")
    print(f"  Эмпирический порядок p (L2):   {[round(p, 3) for p in orders_l2]}")
    print(f"  Эмпирический порядок p (Linf): {[round(p, 3) for p in orders_inf]}")
    return errs_l2, errs_inf

e_exp_l2, e_exp_inf = compute_runge_stats(sols_exp, "Явная схема")
e_imp_l2, e_imp_inf = compute_runge_stats(sols_imp, "Неявная схема")

h_plot = np.array(hs[:-1])
fig, ax = plt.subplots(figsize=(9, 6))
ax.loglog(h_plot, e_exp_l2, "o-", label="Явная схема (L2)", linewidth=2)
ax.loglog(h_plot, e_imp_l2, "s--", label="Неявная схема (L2)", linewidth=2)
ref_line = e_exp_l2[0] * (h_plot / h_plot[0]) ** 2
ax.loglog(h_plot, ref_line, "k:", label="Теоретический наклон O(h²)", linewidth=1.8)
ax.set_title("Экспериментальная проверка 2-го порядка аппроксимации (правило Рунге)")
ax.set_xlabel("Шаг по пространству h (log)")
ax.set_ylabel("Норма разности ||U_h - U_{h/2}||_L2 (log)")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("Results_9_lab/3_convergence_order.png", dpi=150)
plt.show()

N_stab = 50
h_stab = L / N_stab
tau_crit = h_stab / np.sqrt(101.0 - a_true * (h_stab**2) / 4.0)
M_stable = int(np.ceil(t_max / (0.8 * tau_crit)))
M_unstable = int(np.floor(t_max / (1.05 * tau_crit)))

x_s, _, U_exp_stab = solve_explicit(N_stab, M_stable, a_true, store_all=True)
_, _, U_exp_unstab = solve_explicit(N_stab, M_unstable, a_true, store_all=True)
_, _, U_imp_large_tau = solve_implicit(N_stab, M_unstable // 2, a_true, store_all=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].semilogy(np.linspace(0, t_max, M_stable + 1), np.max(np.abs(U_exp_stab), axis=1), label=f"Явная (CFL ≈ 0.8, M={M_stable})")
axes[0].semilogy(np.linspace(0, t_max, M_unstable + 1), np.max(np.abs(U_exp_unstab), axis=1), label=f"Явная (CFL ≈ 1.05, M={M_unstable})")
axes[0].semilogy(np.linspace(0, t_max, M_unstable // 2 + 1), np.max(np.abs(U_imp_large_tau), axis=1), "--", label=f"Неявная (CFL ≈ 2.1, M={M_unstable//2})")
axes[0].set_title("Проверка устойчивости: рост max|U(t, x)| по времени")
axes[0].set_xlabel("Время t")
axes[0].set_ylabel("max |U(t, x)| (log)")
axes[0].set_ylim(1e2, 1e12)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(x_s, U_exp_stab[-1], label="Явная (CFL = 0.8)", linewidth=2)
axes[1].plot(x_s, U_imp_large_tau[-1], "--", label="Неявная (CFL = 2.1, устойчива!)", linewidth=2)
axes[1].set_title(f"Сравнение профилей при нарушении CFL для явной (t = {t_max:.2f})")
axes[1].set_xlabel("Координата x")
axes[1].set_ylabel("U(t_max, x)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("Results_9_lab/4_stability_experiment.png", dpi=150)
plt.show()

N_inv, M_inv = 50, 600
x_inv, t_inv, U_exact_inv = solve_explicit(N_inv, M_inv, a_true, store_all=True)
U_final_exact = U_exact_inv[-1]
amp_scale = np.max(np.abs(U_final_exact))

print("\n--- ОБРАТНАЯ ЗАДАЧА 1: Восстановление параметра a ---")
noise_levels_1 = [0.0, 0.01, 0.05]
a_grid = np.linspace(-3.0, 1.0, 41)
fig, ax = plt.subplots(figsize=(9, 5))
for nl in noise_levels_1:
    U_meas = U_final_exact + nl * amp_scale * np.random.randn(*U_final_exact.shape)
    U_meas[0] = 0.0
    U_meas[-1] = 0.0

    def obj_a(a_cand):
        _, U_c, _ = solve_explicit(N_inv, M_inv, a_cand)
        return np.mean((U_c - U_meas) ** 2)

    res_a = minimize_scalar(obj_a, bounds=(-3.0, 1.0), method="bounded")
    print(f"  Шум {nl*100:.0f}%: a_ист = {a_true:.4f}, a_вост = {res_a.x:.4f}, отн. ошибка = {abs(res_a.x - a_true)/abs(a_true)*100:.2f}%")
    vals = [obj_a(av) for av in a_grid]
    ax.plot(a_grid, vals, label=f"Шум {nl*100:.0f}% (найдено a = {res_a.x:.3f})")

ax.axvline(a_true, color="k", linestyle=":", label=f"Истинное a = {a_true}")
ax.set_title("Обратная задача 1: функционал невязки J(a) при разном шуме")
ax.set_xlabel("Параметр a")
ax.set_ylabel("Функционал невязки J(a)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("Results_9_lab/5_inverse_param_a.png", dpi=150)
plt.show()

print("\n--- ОБРАТНАЯ ЗАДАЧА 2: Восстановление начального условия U(0, x) ---")
tau_inv = t_max / M_inv
Ut_final_exact = (3.0 * U_exact_inv[-1] - 4.0 * U_exact_inv[-2] + U_exact_inv[-3]) / (2.0 * tau_inv)
vel_scale = np.max(np.abs(Ut_final_exact))
phi_exact = phi_func(x_inv)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(x_inv, phi_exact, "k-", linewidth=2.5, label="Истинное U(0, x)")
for nl in [0.0, 0.01, 0.05]:
    U_f_noisy = U_final_exact + nl * amp_scale * np.random.randn(*U_final_exact.shape)
    Ut_f_noisy = Ut_final_exact + nl * vel_scale * np.random.randn(*Ut_final_exact.shape)
    _, U_rec, _ = solve_explicit(N_inv, M_inv, a_true, phi_arr=U_f_noisy, psi_arr=-Ut_f_noisy)
    rel_err = np.linalg.norm(U_rec - phi_exact) / np.linalg.norm(phi_exact) * 100.0
    print(f"  Шум {nl*100:.0f}%: относительная ошибка восстановления U(0, x) = {rel_err:.2f}%")
    ax.plot(x_inv, U_rec, "--", label=f"Восстановлено (шум {nl*100:.0f}%, ош. {rel_err:.1f}%)")

ax.set_title("Обратная задача 2: ретроспективное восстановление U(0, x) (корректна)")
ax.set_xlabel("Координата x")
ax.set_ylabel("U(0, x)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("Results_9_lab/6_inverse_initial_U0.png", dpi=150)
plt.show()

print("\n--- ОБРАТНАЯ ЗАДАЧА 3: Восстановление функции D(x) ---")
h_inv = L / N_inv
D_exact_arr = D_func(x_inv)


def recover_D(U_field, reg_gamma=0.0):
    U_tt = (U_field[2:, :] - 2.0 * U_field[1:-1, :] + U_field[:-2, :]) / (tau_inv**2)
    U_mid = U_field[1:-1, :]
    rhs_pde = U_tt - a_true * U_mid

    U_x = np.zeros_like(U_mid)
    U_x[:, 1:-1] = (U_mid[:, 2:] - U_mid[:, :-2]) / (2.0 * h_inv)
    U_x[:, 0] = (-3.0 * U_mid[:, 0] + 4.0 * U_mid[:, 1] - U_mid[:, 2]) / (2.0 * h_inv)
    U_x[:, -1] = (3.0 * U_mid[:, -1] - 4.0 * U_mid[:, -2] + U_mid[:, -3]) / (2.0 * h_inv)

    integral = np.zeros_like(U_mid)
    integral[:, 1:] = np.cumsum(0.5 * (rhs_pde[:, :-1] + rhs_pde[:, 1:]) * h_inv, axis=1)
    R_field = D_func(0.0) * U_x[:, [0]] + integral

    W_diag = np.sum(U_x**2, axis=0)
    b_vec = np.sum(U_x * R_field, axis=0)

    if reg_gamma == 0.0:
        return b_vec / (W_diag + 1e-12)

    n_pts = len(x_inv)
    L2 = np.zeros((n_pts - 2, n_pts))
    for i in range(n_pts - 2):
        L2[i, i] = 1.0
        L2[i, i + 1] = -2.0
        L2[i, i + 2] = 1.0
    alpha = reg_gamma * np.mean(W_diag)
    A_mat = np.diag(W_diag) + alpha * (L2.T @ L2)
    return np.linalg.solve(A_mat, b_vec)


D_clean = recover_D(U_exact_inv, reg_gamma=0.0)
noise_D = 0.001
U_noisy_D = U_exact_inv + noise_D * np.max(np.abs(U_exact_inv)) * np.random.randn(*U_exact_inv.shape)
D_noisy_raw = recover_D(U_noisy_D, reg_gamma=0.0)
D_noisy_reg = recover_D(U_noisy_D, reg_gamma=50.0)

err_clean = np.linalg.norm(D_clean - D_exact_arr) / np.linalg.norm(D_exact_arr) * 100.0
err_raw = np.linalg.norm(D_noisy_raw - D_exact_arr) / np.linalg.norm(D_exact_arr) * 100.0
err_reg = np.linalg.norm(D_noisy_reg - D_exact_arr) / np.linalg.norm(D_exact_arr) * 100.0
print(f"  Без шума (без регуляризации):       отн. ошибка = {err_clean:.2f}%")
print(f"  Шум 0.1% (без регуляризации):       отн. ошибка = {err_raw:.2f}%")
print(f"  Шум 0.1% (регуляризация Тихонова):  отн. ошибка = {err_reg:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(x_inv, D_exact_arr, "k-", linewidth=2.5, label="Истинное D(x) = x² + 1")
axes[0].plot(x_inv, D_clean, "--", linewidth=2, label=f"Без шума (ош. {err_clean:.1f}%)")
axes[0].plot(x_inv, D_noisy_raw, alpha=0.8, label=f"Шум 0.1% без рег. (ош. {err_raw:.0f}%)")
axes[0].set_title("Обратная задача 3: неустойчивость без регуляризации")
axes[0].set_xlabel("Координата x")
axes[0].set_ylabel("D(x)")
axes[0].set_ylim(-50, 200)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(x_inv, D_exact_arr, "k-", linewidth=2.5, label="Истинное D(x) = x² + 1")
axes[1].plot(x_inv, D_noisy_reg, "r--", linewidth=2, label=f"Шум 0.1% + Тихонов (ош. {err_reg:.1f}%)")
axes[1].set_title("Обратная задача 3: стабилизация регуляризацией Тихонова")
axes[1].set_xlabel("Координата x")
axes[1].set_ylabel("D(x)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("Results_9_lab/7_inverse_D_x.png", dpi=150)
plt.show()