# -*- coding: utf-8 -*-
"""傅里叶定价库：COS（Fang-Schwert 2009）与 Carr-Madan FFT（1999）。

约定：所有特征函数按 phi(u) = E[exp(i u X_T)]，X_T = log S_T，S0 由全局 X0 给。
折扣单独乘 exp(-rT)，因此各 cf 只需写测度下漂移（SDE 里 dS/S = r dt + ...）。
"""
import numpy as np


def cos_call(cf, K, x0, r, T, N=128, L=8.0, scale=0.2):
    """COS 方法欧式看涨。截断区间 [x0-L*scale, x0+L*scale]。"""
    a, b = x0 - L * scale, x0 + L * scale
    lka = np.log(K) - a
    if lka >= (b - a):
        return 0.0
    j = np.arange(N)
    u = j * np.pi / (b - a)
    phi = cf(u) * np.exp(-1j * u * a)              # 中心化到 [a,b]
    Vu = np.zeros(N)
    Vu[0] = _Vm0(u[0], a, b, K)
    Vu[1:] = _Vm(u[1:], a, b, K)
    eps = np.ones(N)
    eps[0] = 0.5
    an = 2.0 / (b - a) * Vu
    return float(np.exp(-r * T) * np.dot(eps, an * np.real(phi)))


def _Vm(u, a, b, K):
    """int_a^b (e^x-K)^+ cos(u(x-a)) dx, u>0。"""
    ka = np.maximum(np.log(K) - a, 0.0)
    ba = b - a
    den = 1.0 + u * u
    # int e^x cos(u(x-a)) dx = e^x (cos(u(x-a)) + u sin(u(x-a))) / (1+u^2)
    E1 = (np.exp(b) * (np.cos(u * ba) + u * np.sin(u * ba))
          - np.exp(a + ka) * (np.cos(u * ka) + u * np.sin(u * ka))) / den
    E2 = K * (np.sin(u * ba) - np.sin(u * ka)) / u
    return E1 - E2


def _Vm0(u0, a, b, K):
    """u=0 的矩：int_{max(a,lnK)}^b (e^x-K) dx。"""
    x1 = max(a, np.log(K))
    return (np.exp(b) - np.exp(x1)) - K * (b - x1)


def cm_fft_calls(cf, r, T, N_fft=4096, delta=0.25, alpha=1.5, x0=0.0):
    """Carr-Madan FFT：一次算整条对数行权价阶梯 k_j = x0 + j*delta。

    返回 (K 数组, call 价数组)。D_n = phi(v_n)*e^{(1-alpha)iv_n x0}/((alpha+i)(1-...))
    采用显式阻尼积分因子（见函数体注释）。"""
    M = N_fft
    eta = 2.0 * np.pi / (M * delta)
    jj = np.arange(M)
    k = x0 + jj * delta
    v = jj * eta
    # 修正被积函数 D(v)=int e^{(i v - alpha)x} C(x) dx 的离散化：
    # C_hat(v_n) = e^{-rT} phi(v_n) * e^{(i v_n - alpha)? ...} 用 Le Floc'h 版
    damp = np.exp((1.0 - alpha) * (1j * v) * x0)
    phi = cf(v) * damp
    # 修正因子：int_0^inf (1-cos)/... 形式（Fukushige 2010 修正）
    corr = 1.0 / (alpha ** 2 + alpha - v * v + 2.0 * 1j * v * (alpha - 1.0))
    D = phi * corr
    Cmod = np.real(np.exp(-1j * np.pi * jj) * np.fft.fft(D))
    C = np.exp(-alpha * (k - x0)) * Cmod * delta / np.pi * np.exp(-r * T)
    return np.exp(k), C


def gilpelaez_call(cf, K, r, T, x0=0.0, U=300.0):
    """Gil-Pelaez 反演参考解（scipy quad，独立于 COS/FFT 的第三方对拍）。

    C = e^{-rT} P1 - K P2，P_j = 1/2 + (1/pi)int Im(e^{-iu k} phi_j(u))/u du，
    phi_1(u) = phi(u - i)/e^{rT}（资产计价测度换底），phi_2 = phi。"""
    from scipy.integrate import quad
    lk, x0e = np.log(K), x0
    kk = lk - x0e

    def prob(shift):
        """P = 1/2 + (1/pi) int_0^inf Im(e^{-i u k} phi(u-shift i))/u du."""
        def phi(u):
            ph = cf(np.array([u - 1j * shift]))[0]
            return ph / np.exp(r * T) if shift else ph

        def f_cos(u):                      # Im(phi)/u，配 cos(k u) 权重
            ph = phi(u)
            return float(np.imag(ph) / u) if u > 1e-12 else float(
                np.real(1j * phi(1e-12)) )

        def f_sin(u):                      # (Re(phi)-1)/u，配 sin(k u) 权重
            if u < 1e-8:
                return 0.0
            return float((np.real(phi(u)) - 1.0) / u)

        # int Im(e^{-iuk}phi)/u = int (Im phi/u) cos(ku) - int (Re phi/u) sin(ku)
        # 第二项拆成 (Re phi - 1)/u 的加权积分 + int sin(ku)/u = pi/2 (k>0)
        i_c, _ = quad(f_cos, 0.0, np.inf, weight="cos", wvar=kk, limit=400,
                      limlst=200, epsabs=1e-11, maxp1=80)
        i_s, _ = quad(f_sin, 0.0, np.inf, weight="sin", wvar=kk, limit=400,
                      limlst=200, epsabs=1e-11, maxp1=80)
        return 0.5 + (i_c - (i_s + (np.pi / 2 if kk > 0 else -np.pi / 2))) / np.pi

    P1, P2 = prob(1.0), prob(0.0)
    return float(np.exp(-r * T) * np.exp(x0) * P1 - K * P2)


def bs_call(K, r, T, sigma, x0=0.0):
    from math import erf, sqrt, log, exp
    N = lambda z: 0.5 * (1.0 + erf(z / sqrt(2.0)))  # noqa: E731
    d1 = (x0 - log(K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    return exp(x0) * N(d1) - exp(-r * T) * K * N(d2)
