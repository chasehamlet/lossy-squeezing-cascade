#!/usr/bin/env python3
"""
Numerical verification for
  "Entanglement Persistence and Critical Transmission Thresholds in Cascaded
   Lossy Two-Mode Squeezing Networks"

Every closed formula in the note is compared with a brute-force propagation of
the full 2(N+1) x 2(N+1) Gaussian covariance matrix (hbar = 1, vacuum = 1/2).

Routings of the two-mode squeezer that follows the propagating mode b:
  "S"  signal port    : b -> cosh b + sinh e^+ ,  e -> cosh e + sinh b^+
  "C"  conjugate port : b -> cosh e + sinh b^+ ,  e -> cosh b + sinh e^+
Each squeezer is followed by pure loss (transmissivity eta) on mode b.

Usage:  python3 verify_cascade.py          (checks, Table I, fig1.pdf)
Needs:  numpy, mpmath, matplotlib.         Exit code 0 = all checks passed.
"""
import sys
import numpy as np
from mpmath import mp, mpf

mp.dps = 40
FAILED = []


def check(label, worst, tol):
    ok = bool(worst <= tol)
    print(f"  [{'ok' if ok else 'FAIL'}] {label:<66s} {float(worst):.1e}")
    if not ok:
        FAILED.append(label)


# --------------------------------------------------------------------------
# 1. Brute force: full phase-space covariance matrix (mode 0 = b, j = e_j)
# --------------------------------------------------------------------------
def cascade(k, eta, s, routing="S"):
    """Covariance matrix after k stages, ordering (x_b,p_b,x_1,p_1,...)."""
    c, d = np.sqrt(1 + s * s), 2 * (k + 1)
    I2, Z = np.eye(2), np.diag([1.0, -1.0])
    V = 0.5 * np.eye(d)
    for j in range(1, k + 1):
        b, e = slice(0, 2), slice(2 * j, 2 * j + 2)
        S = np.eye(d)
        if routing == "S":
            S[b, b], S[b, e], S[e, b], S[e, e] = c * I2, s * Z, s * Z, c * I2
        else:
            S[b, b], S[b, e], S[e, b], S[e, e] = s * Z, c * I2, c * I2, s * Z
        V = S @ V @ S.T
        V[b, :] *= np.sqrt(eta)
        V[:, b] *= np.sqrt(eta)
        V[b, b] += 0.5 * (1 - eta) * I2
    return V


def symplectic(V, modes, transpose=()):
    """Symplectic spectrum of the reduced (optionally partially transposed) state."""
    idx = [q for m in modes for q in (2 * m, 2 * m + 1)]
    sign = np.ones(len(idx))
    for a, m in enumerate(modes):
        if m in transpose:
            sign[2 * a + 1] = -1
    W = sign[:, None] * V[np.ix_(idx, idx)] * sign[None, :]
    Om = np.kron(np.eye(len(modes)), [[0, 1], [-1, 0]])
    return np.sort(np.abs(np.linalg.eigvals(1j * Om @ W)))[::2]


def logneg(V, A, B):
    nu = symplectic(V, list(A) + list(B), transpose=set(A))
    return float(sum(max(0.0, -np.log2(2 * v)) for v in nu))


def g(n):
    n = max(float(n), 0.0)
    return 0.0 if n < 1e-13 else (n + 1) * np.log2(n + 1) - n * np.log2(n)


def entropy(V, modes):
    return sum(g(v - 0.5) for v in symplectic(V, list(modes)))


def mutual_info(V, A, B):
    return entropy(V, A) + entropy(V, B) - entropy(V, list(A) + list(B))


# --- the same propagation in 40-digit arithmetic, for exponentially small
#     violations across cuts (x and p sectors decouple) -----------------------
def cut_nu_min(k, j, eta, s, routing):
    """Smallest PT symplectic eigenvalue for {e_1..e_j} | {b_k, e_{j+1}..e_k}."""
    eta, s = mpf(eta), mpf(s)
    c, d, sec = mp.sqrt(1 + s * s), k + 1, []
    for sg in (1, -1):
        M = mp.eye(d) / 2
        for i in range(1, k + 1):
            S = mp.eye(d)
            if routing == "S":
                S[0, 0] = S[i, i] = c
                S[0, i] = S[i, 0] = sg * s
            else:
                S[0, 0] = S[i, i] = sg * s
                S[0, i] = S[i, 0] = c
            S[0, :] = S[0, :] * mp.sqrt(eta)
            M = S * M * S.T
            M[0, 0] += (1 - eta) / 2
        sec.append(M)
    T = mp.diag([-1 if 1 <= i <= j else 1 for i in range(d)])
    ev, _ = mp.eig(sec[0] * T * sec[1] * T)
    return min(mp.sqrt(abs(mp.re(x))) for x in ev)


# --------------------------------------------------------------------------
# 2. Closed forms of the note
# --------------------------------------------------------------------------
def geo(x, m):
    return float(m) if abs(x - 1) < 1e-12 else (x**m - 1) / (x - 1)


def par(eta, s):
    c2 = 1 + s * s
    return c2, eta * c2, eta * s * s                       # c^2, lambda, mu


def n_b(k, eta, s, r):                                     # Eq. (5)
    _, lam, mu = par(eta, s)
    return mu * geo(lam if r == "S" else mu, k)


def N_in(j, eta, s, r):
    return n_b(j - 1, eta, s, r) + 1


def m_e(j, eta, s, r):                                     # Eq. (6)
    c2, N = 1 + s * s, N_in(j, eta, s, r)
    return s * s * N if r == "S" else c2 * N - 1


def K_be(k, j, eta, s, r):                                 # Eq. (7)
    c2, lam, mu = par(eta, s)
    x = lam if r == "S" else mu
    return np.sqrt(eta * c2) * s * N_in(j, eta, s, r) * x ** ((k - j) / 2)


def K_ee(i, j, eta, s, r):                                 # Eq. (8), i < j
    c2, lam, mu = par(eta, s)
    x, f = (lam, s) if r == "S" else (mu, np.sqrt(c2))
    return f * np.sqrt(eta * c2) * s * N_in(i, eta, s, r) * x ** ((j - i - 1) / 2)


def E_pair(k, j, eta, s, r):                               # Eq. (9)
    if r == "C" and k > j:
        return 0.0
    n, m, K = n_b(k, eta, s, r), m_e(j, eta, s, r), K_be(k, j, eta, s, r)
    # 2 nu = X - R with X = n+m+1, R = sqrt((n-m)^2+4K^2).  Written as
    # (X^2-R^2)/(X+R) with the identity (12) for K^2-nm, to avoid cancellation.
    X, R = n + m + 1, np.hypot(n - m, 2 * K)
    det = eta * s * s * N_in(j, eta, s, r) * (1 - D(k - j, eta, s))
    two_nu = (2 * (n + m) + 1 - 4 * det) / (X + R)
    return max(0.0, -np.log2(two_nu))


def D(m, eta, s):                                          # Eq. (13)
    c2, lam, _ = par(eta, s)
    return (1 - eta) * c2 * geo(lam, m)


def k_max(j, eta, s):                                      # Eq. (14)
    c2, lam, mu = par(eta, s)
    if eta == 1:
        return np.inf
    rho = c2 / s**2 if abs(lam - 1) < 1e-12 else np.log(mu / (1 - eta)) / np.log(lam)
    return j + int(np.ceil(rho - 1e-12)) - 2


def eta_cut(s):                                            # Eq. (16)
    return np.exp(-2 * np.arcsinh(1 / (2 * s)))


def J_max(eta, s, cap=100000):
    """Last j for which neighbours (e_j, e_{j+1}) are entangled, routing C."""
    if eta == 1:
        return np.inf
    c2, j = 1 + s * s, 0
    while j < cap and (1 - eta) * c2 * N_in(j + 1, eta, s, "C") < 1 - 1e-12:
        j += 1
    return j


# --------------------------------------------------------------------------
# 3. Checks
# --------------------------------------------------------------------------
def run_checks():
    rng = np.random.default_rng(20261230)
    pts = [(rng.uniform(0.05, 1), rng.uniform(0.2, 2.2)) for _ in range(150)]
    pts += [(1.0, 1.0), (0.5, 1.0), (1.0, 0.6), (0.9, 1.0)]

    print("Sec. II: covariance elements (random eta, sigma; k <= 7)")
    w = dict(n=0, m=0, K=0, KE=0, typ=0)
    for eta, s in pts:
        for r in "SC":
            V = cascade(7, eta, s, r)
            for k in range(1, 8):
                Vk = cascade(k, eta, s, r)
                w["n"] = max(w["n"], abs(Vk[0, 0] - .5 - n_b(k, eta, s, r)) / Vk[0, 0])
                for j in range(1, k + 1):
                    K, a = K_be(k, j, eta, s, r), abs(Vk[0, 2 * j])
                    w["K"] = max(w["K"], abs(a - K) / (1 + K))
                    # sign(xx) = -sign(pp): <b e>;  equal signs: <b^+ e>
                    anom = r == "S" or (k - j) % 2 == 0
                    w["typ"] = max(w["typ"], abs(Vk[0, 2*j] + (1 if anom else -1) * Vk[1, 2*j+1]) / (1 + K))
            for j in range(1, 8):
                w["m"] = max(w["m"], abs(V[2*j, 2*j] - .5 - m_e(j, eta, s, r)) / V[2*j, 2*j])
                for i in range(1, j):
                    K = K_ee(i, j, eta, s, r)
                    w["KE"] = max(w["KE"], abs(abs(V[2*i, 2*j]) - K) / (1 + K))
    check("<b_k^+ b_k>", w["n"], 1e-11)
    check("<e_j^+ e_j>", w["m"], 1e-11)
    check("K(b_k,e_j)", w["K"], 1e-11)
    check("type of the (b_k,e_j) correlation, <be> or <b^+e>", w["typ"], 1e-11)
    check("K(e_i,e_j)", w["KE"], 1e-11)
    check("s=1, eta=1, C: K(b_k,e_j)=sqrt2 j and K(e_i,e_j)=2 min(i,j)",
          max(max(abs(K_be(k, j, 1, 1, "C") - np.sqrt(2) * j) for k in range(1, 9) for j in range(1, k + 1)),
              max(abs(K_ee(i, j, 1, 1, "C") - 2 * i) for j in range(2, 9) for i in range(1, j))), 1e-12)

    print("Sec. III A: logarithmic negativity of pairs")
    err = 0
    for eta, s in pts:
        for r in "SC":
            for k in range(1, 7):
                V = cascade(k, eta, s, r)
                for j in range(1, k + 1):
                    err = max(err, abs(logneg(V, [0], [j]) - E_pair(k, j, eta, s, r)))
    check("E(b_k,e_j) closed form", err, 1e-8)
    eq29 = lambda x: -np.log2(3 * x - np.sqrt(9 * x * x - 2 * x + 1))
    check("eta=1, s=1, C, k=j: Eq. (29) of Hamlet 2026b with argument j",
          max(abs(logneg(cascade(j, 1, 1, "C"), [0], [j]) - eq29(j)) for j in range(1, 12)), 1e-8)
    check("eta=1, s=1, S, k=j: same function with argument 2^(j-1)",
          max(abs(logneg(cascade(j, 1, 1, "S"), [0], [j]) - eq29(2.0 ** (j - 1))) for j in range(1, 10)), 1e-8)
    err = 0
    for eta, s in pts:
        c2, lam, mu = par(eta, s)
        if lam > 1.05:
            k = int(25 / np.log(lam))
            err = max(err, abs(E_pair(k, k, eta, s, "S") - np.log2((lam + s*s) / (lam + s*s - 2*mu))))
        if mu < 0.95:
            err = max(err, abs(E_pair(900, 900, eta, s, "C")
                               + np.log2((mu + c2 - np.sqrt(s**4 + 4*mu*c2)) / (1 - mu))))
    check("k=j -> infinity limits, both routings", err, 1e-6)
    check("eta=1, S: E(b_k,e_1) -> (2 s^2/ln2) c^{-2k}   (k=20, rel.)",
          max(abs(E_pair(20, 1, 1, s, "S") / (2*s*s/np.log(2) * (1+s*s)**-20.) - 1) for s in (0.8, 1, 1.3)), 2e-3)

    print("Sec. III B: pair threshold")
    err, bad, n = 0, 0, 0
    for eta, s in pts:
        for k in range(1, 8):
            V = cascade(k, eta, s, "S")
            for j in range(1, k + 1):
                nb, me, K = V[0, 0] - .5, V[2*j, 2*j] - .5, V[0, 2*j]
                rhs = eta * s*s * N_in(j, eta, s, "S") * (1 - D(k - j, eta, s))
                err = max(err, abs(K*K - nb*me - rhs) / (1 + K*K))
                if abs(1 - D(k - j, eta, s)) > 1e-7:
                    n += 1
                    bad += (logneg(V, [0], [j]) > 1e-10) != (k <= k_max(j, eta, s))
    check("identity K^2 - n m = eta s^2 N_j (1 - D_{k-j})", err, 1e-10)
    check(f"k_max(j) against brute force, mismatches in {n} pairs", bad, 0)
    bad = 0
    for eta, s in pts:
        V, W = cascade(7, eta, s, "S"), cascade(7, eta, s, "C")
        for i in range(1, 7):
            for j in range(i + 1, 8):
                bad += logneg(V, [i], [j]) > 1e-9
                bad += (logneg(W, [i], [j]) > 1e-9) != (j == i + 1 and i <= J_max(eta, s))
    check("emitted pairs: none in S, neighbours j <= J only in C, mismatches", bad, 0)

    print("Sec. III C: cuts {e_1..e_j} | rest")
    bad, sub = 0, pts[:25] + [(0.383, 1.0), (0.381, 1.0), (0.3, 1.0)]
    for eta, s in sub:
        for j in (1, 2):
            for k in (j + 1, j + 2, j + 4):
                bad += not (1 - 2 * cut_nu_min(k, j, eta, s, "S") > mpf(10) ** -30)
                bad += (1 - 2 * cut_nu_min(k, j, eta, s, "C") > mpf(10) ** -30) != (eta > eta_cut(s))
    check("S: NPT at every depth;  C: NPT iff eta > eta_c, mismatches", bad, 0)
    check("eta_c(sinh=1) = (3-sqrt5)/2", abs(eta_cut(1.0) - (3 - 5**.5) / 2), 1e-14)
    err = 0
    for eta, s, j, k in ((.75, 1, 1, 16), (.6, .5, 2, 20), (.5, 1.7, 1, 12), (.4, 1, 3, 16)):
        c2 = 1 + s * s
        pred = 2*eta*(c2-eta)**2 / ((1-eta)**2 * c2**2) * (eta/c2)**(k-j)
        err = max(err, abs(float(1 - 2 * cut_nu_min(k, j, eta, s, "S")) / pred - 1))
    check("S: asymptotic decay (eta/c^2)^{k-j} with prefactor (rel.)", err, 1e-4)

    print("Sec. III D: entropy and mutual information")
    err = 0
    for r in "SC":
        for j in range(1, 5):
            V = cascade(6, 1.0, 1.0, r)
            err = max(err, abs(entropy(V, range(1, j + 1)) - g(n_b(j, 1, 1, r))))
    check("eta=1: S(e_1..e_j) = g(n_j) for all later k", err, 1e-6)
    err = 0
    for eta, s, j in ((.95, 1, 1), (.75, 1, 2), (.8, 1.4, 1), (.9, .8, 3)):
        c2, lam, mu = par(eta, s)
        N, m = N_in(j, eta, s, "S"), m_e(j, eta, s, "S")
        lim = g(m) - g(m - s*s*N*N / (N - 1 + mu / (lam - 1)))
        kk = j + int(np.ceil(13 * np.log(10) / np.log(lam) / 2))
        err = max(err, abs(mutual_info(cascade(kk, eta, s, "S"), [0], [j]) - lim))
    check("S, lambda>1: I(b_k:e_j) -> g(m_j) - g(m_j - chi_j) > 0", err, 1e-4)


# --------------------------------------------------------------------------
# 4. Table I and figure
# --------------------------------------------------------------------------
ETAS = (1.00, 0.95, 0.90, 0.75, 0.60, 0.50, 0.40, 0.35)


def table():
    print("\nTable I (sinh sigma = 1, first emitted mode j = 1)")
    print(" eta | S: lam kmax lim_k E1  E(j,j)  Ecut10  Icut10 | C: E(j,j)   J  Ecut_inf Icut10")
    rows = []
    for eta in ETAS:
        c2, lam, mu = par(eta, 1.0)
        frS = np.log2((lam+1)/(lam+1-2*mu)) if lam >= 1 else E_pair(400, 400, eta, 1.0, "S")
        frC = np.log2(3) if eta == 1 else -np.log2((mu+c2-np.sqrt(1+4*mu*c2))/(1-mu))
        rest = [0] + list(range(2, 11))
        cS = float(-mp.log(2 * cut_nu_min(10, 1, eta, 1, "S"), 2))
        iS = mutual_info(cascade(10, eta, 1.0, "S"), [1], rest)
        kk = 10 if eta == 1 else 150
        cC = logneg(cascade(kk, eta, 1.0, "C"), [1], [0] + list(range(2, kk + 1)))
        iC = mutual_info(cascade(10, eta, 1.0, "C"), [1], rest)
        km, J = k_max(1, eta, 1.0), J_max(eta, 1.0)
        rows.append((eta, lam, km, frS, cS, iS, frC, J, cC, iC))
        print(f"{eta:4.2f} | {lam:4.2f} {km!s:>4} {'0+' if eta == 1 else '0':>6} {frS:8.4f} {cS:9.3e} {iS:7.4f}"
              f" | {frC:7.4f} {J!s:>4} {cC:7.4f} {iC:7.4f}")
    print("\n E(b_k,e_1), S, k=1..6")
    for eta in ETAS:
        print(f"  {eta:4.2f} ", "  ".join(f"{E_pair(k, 1, eta, 1.0, 'S'):.4f}" for k in range(1, 7)))
    print(" k_max(1) at eta = 0.99, 0.98:", k_max(1, .99, 1), k_max(1, .98, 1),
          "  J at 0.99, 0.98:", J_max(.99, 1.0), J_max(.98, 1.0))
    lad = []
    for m in range(1, 7):
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if D(m, mid, 1.0) > 1 else (lo, mid)
        lad.append(hi)
    print(" ladder eta_m (s=1), m=1..6:", "  ".join(f"{x:.4f}" for x in lad))
    return rows


def figure(fname="fig1.pdf"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
                         "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
                         "pdf.fonttype": 42})
    ink, ink2, orange = "#191919", "#666666", "#c2500f"
    blues = ["#0e3d7e", "#1757ac", "#257de0", "#6aabf1"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw=dict(wspace=0.24, left=.07, right=.985, bottom=.155, top=.975))

    # (a) pair negativity and cut negativity against depth
    floor, K = 2e-3, 10
    ks = np.arange(1, K + 1)
    a.plot(ks, [E_pair(k, 1, 1.0, 1.0, "S") for k in ks], "-o", color=ink, ms=3, lw=1.3)
    for eta, col in zip((0.99, 0.95, 0.90, 0.75), blues):
        km = k_max(1, eta, 1.0)
        kk = np.arange(1, km + 1)
        E = [E_pair(k, 1, eta, 1.0, "S") for k in kk]
        a.plot(list(kk) + [km + 1], E + [floor], "-", color=col, lw=1.3)
        a.plot(kk, E, "o", color=col, ms=3)
        a.plot([km + 1], [floor], "x", color=col, ms=5, mew=1.3, clip_on=False, zorder=5)
    cutS = [float(-mp.log(2 * cut_nu_min(int(k), 1, .75, 1, "S"), 2)) for k in ks]
    cutC = [logneg(cascade(k, .75, 1.0, "C"), [1], [0] + list(range(2, k + 1))) for k in ks]
    a.plot(ks, cutS, "--", color=orange, lw=1.2)
    a.plot(ks, cutC, ":", color=orange, lw=1.6)
    a.set_yscale("log"); a.set_ylim(floor, 4); a.set_xlim(0.6, K + .4); a.set_xticks(range(1, K + 1))
    a.set_xlabel("cascade stage $k$"); a.set_ylabel("logarithmic negativity (bits)")
    for x, t in ((3, "0.75"), (4, "0.90"), (5, "0.95"), (7, "0.99")):
        a.text(x + .13, floor * 1.12, t, fontsize=7, color=ink)
    a.text(8.55, 1.05e-2, "$\\eta=1$", fontsize=7.5, color=ink)
    a.text(6.15, .66, "cut, routing C, $\\eta=0.75$", fontsize=7.5, color=ink)
    a.text(5.55, 1.5e-1, "cut, routing S, $\\eta=0.75$", fontsize=7.5, color=ink)
    a.text(0.945, 0.92, "(a)", transform=a.transAxes, fontsize=9, ha="center")

    # (b) phase diagram
    sig, et = np.linspace(0.02, 2.0, 500), np.linspace(0.002, 0.9995, 500)
    Z = np.zeros((len(et), len(sig)))
    for p, x in enumerate(sig):
        s = np.sinh(x)
        for q, y in enumerate(et):
            Z[q, p] = min(k_max(1, y, s) - 1, 5)
    ramp = ListedColormap(["#ffffff", "#e3effd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced"])
    b.pcolormesh(sig, et, Z, cmap=ramp, vmin=-.5, vmax=5.5, rasterized=True)
    b.contour(sig, et, Z, levels=[.5, 1.5, 2.5, 3.5, 4.5], colors="white", linewidths=.7)
    b.plot(sig, 1 / np.cosh(sig) ** 2, "--", color=ink, lw=1.1)
    b.plot(sig, eta_cut(np.sinh(sig)), "-", color=orange, lw=1.6)
    x1 = np.arcsinh(1.0)
    b.axvline(x1, color=ink2, lw=.6, ls=":")
    b.set_xlim(0.02, 2); b.set_ylim(0, 1); b.set_xticks([.5, 1, 1.5, 2])
    b.set_xlabel("squeezing parameter $\\sigma$"); b.set_ylabel("transmissivity per stage $\\eta$")
    for x, y, t in ((1.52, .73, "0"), (1.17, .775, "1"), (.95, .87, "2")):
        b.text(x, y, t, fontsize=8, color=ink, ha="center", va="center")
    b.text(.17, .72, "$\\geq 5$", fontsize=8, color=ink, ha="center", va="center")
    b.text(1.24, .325, "$\\eta\\cosh^2\\!\\sigma=1$", fontsize=7.5, color=ink)
    b.text(1.42, .47, "$\\eta_c(\\sigma)$", fontsize=8, color=ink)
    b.text(x1 - .02, .015, "$\\sinh\\sigma=1$", fontsize=7, color=ink2, ha="right", va="bottom", rotation=90)
    b.text(0.955, 0.03, "(b)", transform=b.transAxes, fontsize=9, ha="center")
    fig.savefig(fname, dpi=400)
    fig.savefig(fname.replace(".pdf", ".png"), dpi=200)


if __name__ == "__main__":
    run_checks()
    table()
    figure()
    print("\nRESULT:", "all checks passed" if not FAILED else f"FAILED: {FAILED}")
    sys.exit(bool(FAILED))
