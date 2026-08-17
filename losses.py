import torch
from torch.autograd import grad


def physics_loss(model, x_f, Re):
    # MODIFIED: unsteady incompressible Navier-Stokes residuals on (x, y, t)
    x_f = x_f.detach().requires_grad_(True)
    outputs = model(x_f)
    u_star = outputs[:, 0:1]
    v_star = outputs[:, 1:2]
    p_star = outputs[:, 2:3]

    u_grads = grad(u_star.sum(), x_f, create_graph=True)[0]
    v_grads = grad(v_star.sum(), x_f, create_graph=True)[0]
    p_grads = grad(p_star.sum(), x_f, create_graph=True)[0]

    u_x, u_y, u_t = u_grads[:, 0:1], u_grads[:, 1:2], u_grads[:, 2:3]
    v_x, v_y, v_t = v_grads[:, 0:1], v_grads[:, 1:2], v_grads[:, 2:3]
    p_x, p_y = p_grads[:, 0:1], p_grads[:, 1:2]

    u_xx = grad(u_x.sum(), x_f, create_graph=True)[0][:, 0:1]
    u_yy = grad(u_y.sum(), x_f, create_graph=True)[0][:, 1:2]
    v_xx = grad(v_x.sum(), x_f, create_graph=True)[0][:, 0:1]
    v_yy = grad(v_y.sum(), x_f, create_graph=True)[0][:, 1:2]

    continuity = u_x + v_y
    momentum_x = u_t + u_star * u_x + v_star * u_y + p_x - (1.0 / Re) * (u_xx + u_yy)
    momentum_y = v_t + u_star * v_x + v_star * v_y + p_y - (1.0 / Re) * (v_xx + v_yy)

    loss_continuity = torch.mean(continuity ** 2)
    loss_momentum_x = torch.mean(momentum_x ** 2)
    loss_momentum_y = torch.mean(momentum_y ** 2)

    return loss_continuity + loss_momentum_x + loss_momentum_y


def boundary_loss(model, x_b, x_inlet, x_outlet, x_top, x_bottom, U_inf, p_inf, rho):
    # MODIFIED: time-dependent boundaries with fixed freestream direction for x-y-t input

    def freestream_target(x):
        target = torch.zeros((x.shape[0], 2), dtype=x.dtype, device=x.device)
        target[:, 0] = 1.0  # nondimensional u/U_inf
        return target

    pred_b = model(x_b)
    loss_b = torch.mean(pred_b[:, 0] ** 2 + pred_b[:, 1] ** 2)

    pred_inlet = model(x_inlet)
    inlet_target = freestream_target(x_inlet)
    loss_inlet = torch.mean((pred_inlet[:, 0:2] - inlet_target) ** 2)

    pred_outlet = model(x_outlet)
    p_inf_star = p_inf / (rho * U_inf ** 2)
    loss_outlet = torch.mean((pred_outlet[:, 2] - p_inf_star) ** 2)

    pred_top = model(x_top)
    top_target = freestream_target(x_top)
    loss_top = torch.mean((pred_top[:, 0:2] - top_target) ** 2)

    pred_bottom = model(x_bottom)
    bottom_target = freestream_target(x_bottom)
    loss_bottom = torch.mean((pred_bottom[:, 0:2] - bottom_target) ** 2)

    N_b = max(x_b.shape[0], 1)
    N_fs = max(x_inlet.shape[0], 1)

    w_b = 100.0 / N_b
    w_inlet = 100.0 / N_fs
    w_outlet = 1.0 / N_fs
    w_top = 1.0 / N_fs
    w_bottom = 1.0 / N_fs

    return w_b * loss_b + w_inlet * loss_inlet + w_outlet * loss_outlet + w_top * loss_top + w_bottom * loss_bottom


def initial_condition_loss(model, x_ic, ic_values=None, u0=1.0, v0=0.0, p0=0.0, enforce_pressure=False):
    # MODIFIED: explicit t=0 initial-condition loss
    pred_ic = model(x_ic)

    if ic_values is not None:
        target = ic_values.to(pred_ic.device)
        return torch.mean((pred_ic - target) ** 2)

    target_u = torch.full_like(pred_ic[:, 0:1], u0)
    target_v = torch.full_like(pred_ic[:, 1:2], v0)
    loss_uv = torch.mean((pred_ic[:, 0:1] - target_u) ** 2 + (pred_ic[:, 1:2] - target_v) ** 2)

    if enforce_pressure:
        target_p = torch.full_like(pred_ic[:, 2:3], p0)
        return loss_uv + torch.mean((pred_ic[:, 2:3] - target_p) ** 2)

    return loss_uv
