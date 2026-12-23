import torch

from isaaclab_ext.probe_joint_policy import measured_box_pixels


def test_box_depth_matches_the_surface_in_front_of_the_camera():
    depth = torch.tensor([[[1.8, .8, 2.5], [1.8, 1.8, 1.8]]])
    intrinsic = torch.tensor([[[4., 0., 1.5], [0., 4., 1.], [0., 0., 1.]]])
    projected, measured = measured_box_pixels(
        depth, intrinsic, torch.zeros((1, 3)), torch.eye(3)[None],
        torch.tensor([[0., 0., 2.]]), torch.tensor([[1.4, 1., .4]]),
    )
    assert projected.all()
    assert measured.tolist() == [[[True, False, False], [True, True, True]]]


def test_box_behind_camera_has_no_projected_pixels():
    projected, measured = measured_box_pixels(
        torch.ones((1, 1, 1)), torch.eye(3)[None], torch.zeros((1, 3)), torch.eye(3)[None],
        torch.tensor([[0., 0., -2.]]), torch.ones((1, 3)),
    )
    assert not projected.any()
    assert not measured.any()
