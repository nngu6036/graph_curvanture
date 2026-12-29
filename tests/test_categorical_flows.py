"""Endpoint, equivariance, degree and rollout checks for the two pilot paths."""
import numpy as np
import pytest
import torch

from af4_flow.flows import GraphFlow, bridge, decode, encode, flow_losses, jump_step, sample


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _fixture():
    # Two different four-cycles with one typed edge exchange per vertex.
    a = np.array([[0, 1, 0, 2], [1, 0, 1, 0], [0, 1, 0, 2], [2, 0, 2, 0]])
    b = a[[1, 0, 2, 3]][:, [1, 0, 2, 3]]
    x = np.array([0, 1, 0, 2])
    return encode(x, a, 3, 3, "cpu"), encode(x[::-1].copy(), b, 3, 3, "cpu")


@pytest.mark.parametrize("flow", ["continuous", "discrete"])
def test_endpoints_and_typed_gradients(flow):
    torch.manual_seed(113)
    net = GraphFlow(3, 3, hidden=8, layers=1, pair_chunk=3)
    src, dst = _fixture()
    for t, truth in ((0.0, src), (1.0, dst)):
        torch.testing.assert_close(bridge(src, dst, t, flow), truth)
    d = torch.full((4,), 2.0)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    losses = []
    for _ in range(16):
        optimizer.zero_grad()
        parts = flow_losses(net, src, dst, d, 0.25, flow, torch.Generator().manual_seed(1))
        loss = sum(parts) / 2
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_weighted_degrees_and_discrete_marginals():
    src, dst = _fixture()
    _, e = bridge(src, dst, 0.25, "continuous")
    i, j = torch.triu_indices(4, 4, 1)
    a = torch.zeros(4, 4)
    a[i, j] = e[:, 1:].sum(-1)
    torch.testing.assert_close((a + a.T).sum(1), torch.full((4,), 2.0))
    x = src[0][0].expand(10000, -1)
    y = dst[0][0].expand_as(x)
    gen = torch.Generator().manual_seed(7)
    observed = bridge((x,), (y,), 0.25, "discrete", gen)[0]
    torch.testing.assert_close(observed.mean(0), x[0] * 0.75 + y[0] * 0.25, atol=0.02, rtol=0.0)
    for p in (0.0, 0.25, 1.0):
        stepped = jump_step(x, torch.log(y), p, gen)
        torch.testing.assert_close(stepped.mean(0), x[0] * (1 - p) + y[0] * p, atol=0.02, rtol=0.0)
    with pytest.raises(ValueError):
        jump_step(x, y, 1.1)


@pytest.mark.parametrize(
    "flow,method,nfe",
    [("continuous", "euler", 5), ("continuous", "heun", 10), ("discrete", "categorical", 5)],
)
def test_oracle_sampling(flow, method, nfe):
    src, dst = _fixture()
    times = []

    def oracle(state, t, d):
        times.append(t)
        if flow == "discrete":
            return tuple(torch.log(z) for z in dst)
        return tuple(y - x for x, y in zip(src, dst))

    recovered, calls = sample(oracle, src, torch.full((4,), 2.0), 5, flow, method)
    assert calls == nfe == len(times)
    if flow == "discrete":
        assert max(times) < 1.0
    for actual, truth in zip(recovered, decode(dst)):
        np.testing.assert_array_equal(actual, truth)


@pytest.mark.parametrize("method,nfe", [("euler", 32), ("heun", 64)])
def test_binary_continuous_rollout_stays_on_simplex(method, nfe):
    src = encode(np.zeros(3), np.zeros((3, 3)), 1, 2, "cpu")
    seen = []

    def unstable(state, t, degrees):
        x, pairs = state
        seen.append(pairs)
        # Quadratic feedback explodes without projection. The second pair has
        # only a common offset, and the third should move smoothly to p=0.75.
        v = 32 * (pairs[0, 1] + 1).square()
        return x, torch.tensor([[v, 3 * v], [2, 2], [0, 1.5]])

    unstable.node_head = None
    (nodes, a), calls = sample(unstable, src, torch.ones(3), 32, "continuous", method)
    assert calls == len(seen) == nfe
    states = torch.stack(seen)
    assert torch.isfinite(states).all() and states.min() >= 0 and states.max() <= 1
    torch.testing.assert_close(states.sum(-1), torch.ones(nfe, 3))
    torch.testing.assert_close(states[1, :, 1], torch.tensor([1.0, 0.0, 0.75 / 32]))
    assert not nodes.any()
    np.testing.assert_array_equal(a, [[0, 1, 0], [1, 0, 1], [0, 1, 0]])


@pytest.mark.parametrize(
    "method,stage,bad",
    [("euler", "predictor", float("inf")), ("heun", "corrector", float("nan"))],
)
def test_binary_projection_rejects_nonfinite_velocities(method, stage, bad):
    src = encode(np.zeros(2), np.zeros((2, 2)), 1, 2, "cpu")
    calls = []

    def invalid(state, t, degrees):
        calls.append(t)
        velocity = torch.zeros_like(state[1])
        if len(calls) == (2 if method == "euler" else 4):
            velocity[0, 1] = bad
        return state[0], velocity

    invalid.node_head = None
    with pytest.raises(FloatingPointError, match=rf"{method} step 2/4 .*{stage}"):
        sample(invalid, src, torch.ones(2), 4, "continuous", method)


def test_joint_permutation_and_chunking():
    net = GraphFlow(3, 3, hidden=12, layers=2, pair_chunk=2).eval()
    d = torch.full((4,), 2.0)
    source, target = _fixture()
    perm = np.array([2, 1, 3, 0])
    x, e = decode(source)
    other = encode(x[perm], e[np.ix_(perm, perm)], 3, 3, "cpu")
    a, b = net(source, 0.6, d)
    net.chunk = 32
    c, z = net(other, 0.6, d[perm])
    torch.testing.assert_close(c, a[perm])
    i, j = torch.triu_indices(4, 4, 1)
    full = torch.zeros(4, 4, 3)
    full[i, j] = b
    full = full + full.transpose(0, 1)
    torch.testing.assert_close(z, full[perm][:, perm][i, j])
    with pytest.raises(ValueError):
        sample(net, target, d, 4, "discrete", "heun")
