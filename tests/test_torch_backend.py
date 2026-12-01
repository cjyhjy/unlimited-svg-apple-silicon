import pytest

torch = pytest.importorskip("torch")
from unlimited_svg.torch_backend import resize_positions


@pytest.mark.parametrize("n,m", [(16, 32), (64, 128)])
def test_position_resize(n, m):
    torch.manual_seed(91)
    x = torch.randn(1, n, n, 4)
    ref = torch.nn.functional.interpolate(
        x.permute(0, 3, 1, 2),
        size=(m, m),
        mode="bicubic",
        antialias=True,
        align_corners=False,
    )
    torch.testing.assert_close(
        resize_positions(x, m).permute(0, 3, 1, 2), ref, atol=2e-6, rtol=1e-5
    )
