"""Run configurations. A = paper specification (linear eps in [0.05, 2], rho <= 0.45).
B = revised search space (log-scale eps in [0.05, 100], rho <= 1.0, f2 scale 1000)."""
import os
CONFIGS = {
    "A": dict(P=45, G=100, R_fit=2, eps_min=0.05, eps_max=2.0, log_eps=False,
              rho_min=0.03, rho_max=0.45, k_min=3, tau=0.98, eta_c=15, eta_m=20,
              lam=(0.5, 0.25, 0.25), T=10, H_dd=8, f2_scale=100.0),
    "B": dict(P=45, G=100, R_fit=2, eps_min=0.05, eps_max=100.0, log_eps=True,
              rho_min=0.03, rho_max=1.0, k_min=3, tau=0.98, eta_c=15, eta_m=20,
              lam=(0.5, 0.25, 0.25), T=10, H_dd=8, f2_scale=1000.0),
    "B200": dict(P=45, G=200, R_fit=2, eps_min=0.05, eps_max=100.0, log_eps=True,
                 rho_min=0.03, rho_max=1.0, k_min=3, tau=0.98, eta_c=15, eta_m=20,
                 lam=(0.5, 0.25, 0.25), T=10, H_dd=8, f2_scale=1000.0),
}
NAME = os.environ.get("CRH_CFG", "B")
CFG = CONFIGS[NAME]
RESDIR = f"/home/claude/work/results/{NAME}"
