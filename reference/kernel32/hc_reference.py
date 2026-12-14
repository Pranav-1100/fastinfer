"""Float64 HC oracle with the CUDA path's BF16 tensor boundaries."""
import numpy as np


def bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def hc(residual, norm, down, up, *, block=None, shared=None, gate=None,
       previous=None, eps=1e-6, inject=True, stock_final=False):
    m = residual.shape[0]
    x = residual.astype(np.float64).reshape(m, 4, 2048)
    if block is not None:
        b = block.astype(np.float64)
        if shared is not None:
            b = b + shared * sigmoid(gate.astype(np.float64))
        factor = 1.0 if previous is None else (2.0 * sigmoid(previous.astype(np.float64) / 4))[..., None]
        x = bf16(x + b[:, None, :] * factor).astype(np.float64)
    inverse = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    xn = bf16(x * inverse * (1.0 + norm.astype(np.float64).reshape(-1, 2048)))
    logits = xn.reshape(m, 8192).astype(np.float64) @ down.astype(np.float64).T
    d = logits[:, :256]
    if stock_final:
        d = bf16(d).astype(np.float64)
    z = d / 4
    latent = bf16(z * sigmoid(z))
    weights = up.astype(np.float64)
    u = latent.astype(np.float64) @ weights.T
    mixed = bf16(np.mean(xn * sigmoid(u.reshape(m, 4, 2048)), axis=1))
    injection = bf16(logits[:, 256:260]) if inject else None
    return x.reshape(m, 8192), mixed, injection
