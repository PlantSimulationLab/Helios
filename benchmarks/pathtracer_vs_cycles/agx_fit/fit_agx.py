# Fit Helios' AgX approximation to Blender's AgX view, measured by measure_agx.py, and write the constants of
# plugins/visualizer/src/PathTracerFilm.cpp (agx_tables.inc, to paste there) and fit.json. Run with a Python that has numpy:
#   python3 fit_agx.py <directory written by measure_agx.py>
# The model:
#   display = sRGB_OETF( clip( M_out @ T( n( M_in @ x ) ), 0, 1 ) ),  n(v) = clip((log2 v + 12.47393) / 16.5, 0, 1)
# T is the tone curve in display-linear values, tabulated from Blender's output for grey (where both matrices, whose rows sum to 1, are
# the identity); M_in and M_out are fitted to the coloured samples by Levenberg-Marquardt on display-encoded error.
import sys, json, numpy as np

d = sys.argv[1]
x_all = np.load(d + "/input_linear_rec709.npy").astype(np.float64)
y_all = np.load(d + "/output_AgX.npy").astype(np.float64)
neutral_count = 2401
LOG_MIN, LOG_RANGE = -12.47393, 16.5


def oetf(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)


def eotf(e):
    return np.where(e <= 0.04045, e / 12.92, np.power((e + 0.055) / 1.055, 2.4))


# Tone curve table over n in [0,1]: grey g = 2^(n*16.5 - 12.47393) = 0.18 * 2^(16.5 n - 10)
k = np.linspace(-14, 10, neutral_count)
n_ramp = (k + 10.0) / LOG_RANGE
t_ramp = eotf(y_all[:neutral_count, 1])
TABLE_SIZE = 256
n_table = np.linspace(0, 1, TABLE_SIZE)
t_table = np.interp(n_table, n_ramp, t_ramp)
t_table = np.maximum.accumulate(np.clip(t_table, 0, 1))  # monotone, as measured


def curve(n):
    return np.interp(n, n_table, t_table)


def model(params, x):
    m_in = matrix(params[:6])
    m_out = matrix(params[6:])
    v = x @ m_in.T
    n = np.clip((np.log2(np.maximum(v, 1e-10)) - LOG_MIN) / LOG_RANGE, 0, 1)
    return oetf(curve(n) @ m_out.T)


def matrix(p):
    # Rows sum to 1: the free parameters are the off-diagonal entries
    m = np.array([[0, p[0], p[1]], [p[2], 0, p[3]], [p[4], p[5], 0]], dtype=np.float64)
    m[np.diag_indices(3)] = 1.0 - m.sum(axis=1)
    return m


x = x_all[neutral_count:]
y = y_all[neutral_count:]
params = np.zeros(12)
lam = 1e-3
def residual(p):
    return (model(p, x) - y).ravel()
r = residual(params)
cost = r @ r
for iteration in range(60):
    jac = np.empty((r.size, 12))
    for j in range(12):
        step = np.zeros(12)
        step[j] = 1e-5
        jac[:, j] = (residual(params + step) - r) / 1e-5
    jtj = jac.T @ jac
    g = jac.T @ r
    while True:
        delta = np.linalg.solve(jtj + lam * np.diag(np.diag(jtj)), -g)
        r_new = residual(params + delta)
        cost_new = r_new @ r_new
        if cost_new < cost:
            params, r, cost = params + delta, r_new, cost_new
            lam = max(lam / 3, 1e-9)
            break
        lam *= 4
        if lam > 1e8:
            break
    if np.abs(delta).max() < 1e-7:
        break

pred = model(params, x)
err = np.abs(pred - y)
rms = np.sqrt(np.mean((pred - y) ** 2))
print(f"iterations {iteration + 1}: rms {rms:.5f}  mean abs {err.mean():.5f}  95% {np.percentile(err, 95):.5f}  99% {np.percentile(err, 99):.5f}  max {err.max():.5f}  (display-encoded, 0..1)")
# Neutral check
pred_n = model(params, x_all[:neutral_count])
print("neutral max error", np.abs(pred_n - y_all[:neutral_count]).max())
# Error by saturation: near-neutral vs strongly coloured
chroma = (x.max(axis=1) - x.min(axis=1)) / np.maximum(x.max(axis=1), 1e-12)
for lo, hi in [(0, 0.3), (0.3, 0.7), (0.7, 1.01)]:
    sel = (chroma >= lo) & (chroma < hi)
    print(f"  chroma {lo}-{hi}: n={sel.sum()} mean abs {err[sel].mean():.5f}  99% {np.percentile(err[sel], 99):.5f}")
print("M_in =", np.array2string(matrix(params[:6]), precision=6))
print("M_out =", np.array2string(matrix(params[6:]), precision=6))
json.dump({"m_in": matrix(params[:6]).tolist(), "m_out": matrix(params[6:]).tolist(), "table": t_table.tolist(), "log_min": LOG_MIN, "log_range": LOG_RANGE}, open(d + "/fit.json", "w"))


def matrix_text(name, m):
    rows = ',\n'.join('        {' + ', '.join('%.9ff' % v for v in row) + '}' for row in m)
    return '    constexpr float %s[3][3] = {\n%s};\n' % (name, rows)


lines = ['        ' + ', '.join('%.7ff' % v for v in t_table[i:i + 8]) for i in range(0, TABLE_SIZE, 8)]
with open(d + "/agx_tables.inc", "w") as tables:
    tables.write(matrix_text('AGX_INPUT_MATRIX', matrix(params[:6])) + matrix_text('AGX_OUTPUT_MATRIX', matrix(params[6:])))
    tables.write('    constexpr int AGX_CURVE_SIZE = %d;\n    constexpr float AGX_CURVE[AGX_CURVE_SIZE] = {\n%s};\n' % (TABLE_SIZE, ',\n'.join(lines)))
print("wrote", d + "/fit.json and", d + "/agx_tables.inc")
