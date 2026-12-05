# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason='BEVFusion pooling requires CUDA')


def test_bev_pool_forward_backward():
    from projects.BEVFusion.bevfusion.ops import bev_pool

    feats = torch.tensor([[2.], [3.], [5.]], device='cuda', requires_grad=True)
    coords = torch.tensor([[0, 1, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]],
                          dtype=torch.int32,
                          device='cuda')
    out = bev_pool(feats, coords, 2, 1, 1, 2)
    assert out.shape == (2, 1, 1, 1, 2)
    assert out.flatten().tolist() == [3., 7., 0., 0.]
    out.backward(torch.arange(1., 5., device='cuda').view_as(out))
    assert feats.grad.flatten().tolist() == [2., 1., 2.]


def test_bev_pool_empty_input():
    from projects.BEVFusion.bevfusion.ops import bev_pool

    feats = torch.empty((0, 3), device='cuda', requires_grad=True)
    coords = torch.empty((0, 4), dtype=torch.int32, device='cuda')
    out = bev_pool(feats, coords, 2, 2, 3, 4)
    assert out.shape == (2, 3, 2, 3, 4)
    assert torch.equal(out, torch.zeros_like(out))
    out.sum().backward()
    assert feats.grad is not None and feats.grad.shape == feats.shape


@pytest.mark.skipif(
    not hasattr(torch.cuda, 'CUDAGraph'), reason='requires CUDA graph replay')
def test_bev_pool_kernels_use_current_stream():
    from projects.BEVFusion.bevfusion.ops.bev_pool import bev_pool_ext

    feats = torch.ones((1, 1), device='cuda')
    grad = torch.ones((1, 1, 1, 1, 1), device='cuda')
    coords = torch.zeros((1, 4), dtype=torch.int32, device='cuda')
    starts = torch.zeros(1, dtype=torch.int32, device='cuda')
    lengths = torch.ones_like(starts)
    args = (coords, lengths, starts, 1, 1, 1, 1)

    # Only kernels launched on the capture stream will replay on the new data.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        out = bev_pool_ext.bev_pool_forward(feats, *args)
        grad_feats = bev_pool_ext.bev_pool_backward(grad, *args)
    feats.fill_(7.)
    grad.fill_(11.)
    graph.replay()
    assert out.item() == 7.
    assert grad_feats.item() == 11.
