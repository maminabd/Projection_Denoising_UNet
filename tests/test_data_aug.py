import torch
from projection_denoising_unet.data_augmentation import rotation_augmentation, flipping_augmentation
import pytest

# define the rotation angles parameter for the tests
ROTATION_KS = [1, 2, 3] # Rotation angles: k=1: 90° , k=2: 180° , k=3: 270°

# define the flip types parameter for the tests
FLIP_TYPES = [0, 1, 2] # Flip types: 0: horizontal , 1: vertical , 2: both

# ----------------------------------------------------
# tests for rotation_augmentation function
# ----------------------------------------------------

@pytest.mark.parametrize("k", ROTATION_KS)
def test_rotation_returns_tensor(k):

    """
    GIVEN: mouse input and target projection
    WHEN: the rotation_augmentation is applied
    THEN: it returns two torch tensors
    """
    inp = torch.full((2, 300, 300), 0.5)
    tgt = torch.full((2, 300, 300), 0.5)

    inp_aug, tgt_aug = rotation_augmentation(inp, tgt, k)
    
    assert isinstance(inp_aug, torch.Tensor), f"Expected rotation_augmentation returns a tensor, got {type(inp_aug)}"
    assert isinstance(tgt_aug, torch.Tensor), f"Expected rotation_augmentation returns a tensor, got {type(tgt_aug)}"

@pytest.mark.parametrize("k", ROTATION_KS)
def test_rotation_output_is_float32(k):
    """
    GIVEN: mouse input and target projection, both float32
    WHEN: the rotation_augmentation is applied
    THEN: both outputs are float32 as well
    """
    inp = torch.full((2, 300, 300), 0.5, dtype=torch.float32)
    tgt = torch.full((2, 300, 300), 0.5, dtype=torch.float32)

    inp_aug, tgt_aug = rotation_augmentation(inp, tgt, k)
    assert inp_aug.dtype == torch.float32, f"Expected rotation_augmentation returns a float32, got {inp_aug.dtype}"
    assert tgt_aug.dtype == torch.float32, f"Expected rotation_augmentation returns a float32, got {tgt_aug.dtype}"

@pytest.mark.parametrize("k", ROTATION_KS)
def test_rotation_output_has_the_shape_of_original_ones(k):
    """
    GIVEN: mouse input and target projection of shape (2, 300, 300)
    WHEN: the rotation_augmentation is applied
    THEN: both outputs keep the shape (2, 300, 300)
    """
    inp = torch.full((2, 300, 300), 0.5)
    tgt = torch.full((2, 300, 300), 0.5)
    
    inp_aug, tgt_aug = rotation_augmentation(inp, tgt, k)
    assert inp_aug.shape == inp.shape, \
        f"Expected rotation_augmentation returns a shape {tuple(inp.shape)}, got {tuple(inp_aug.shape)}"
    assert tgt_aug.shape == tgt.shape, \
        f"Expected rotation_augmentation returns a shape {tuple(tgt.shape)}, got {tuple(tgt_aug.shape)}"


@pytest.mark.parametrize("k", ROTATION_KS)
def test_rotation_function_keeps_minimum_of_original_ones(k):
    """
    GIVEN: mouse input and target projection
    WHEN: the rotation_augmentation is applied
    THEN: After rotation, minimum of output value are the same as the input ones
          (rotation only moves the pixels)
    """
    torch.manual_seed(42) # set a random seed for reproducibility
    tgt = torch.rand(2, 300, 300) # create a target and a noisy input
    inp = tgt + 0.1 * torch.randn(2, 300, 300) # add Gaussian noise to the target to create an input

    inp_aug, tgt_aug = rotation_augmentation(inp, tgt, k)

    assert inp_aug.min() == inp.min(), \
        f"After rotation input the minimum changed from {inp.min().item()} to {inp_aug.min().item()}"

    assert tgt_aug.min() == tgt.min(), \
        f"After rotation target the minimum changed from {tgt.min().item()} to {tgt_aug.min().item()}"


@pytest.mark.parametrize("k", ROTATION_KS)
def test_rotation_function_keeps_maximum_of_original_ones(k):
    """
    GIVEN: mouse input and target projection
    WHEN: the rotation_augmentation is applied
    THEN: After rotation, maximum of output value are the same as the input ones
          (rotation only moves the pixels)
    """
    torch.manual_seed(42) # set a random seed for reproducibility
    tgt = torch.rand(2, 300, 300) # create a target and a noisy input
    inp = tgt + 0.1 * torch.randn(2, 300, 300) # add Gaussian noise to the target to create an input

    inp_aug, tgt_aug = rotation_augmentation(inp, tgt, k)

    assert inp_aug.max() == inp.max(), \
        f"After rotation input the maximum changed from {inp.max().item()} to {inp_aug.max().item()}"

    assert tgt_aug.max() == tgt.max(), \
        f"After rotation target the maximum changed from {tgt.max().item()} to {tgt_aug.max().item()}"


@pytest.mark.parametrize("k", ROTATION_KS)
def test_rotation_function_keeps_mean_intensity_of_original_ones(k):
    """
    GIVEN: mouse input and target projection
    WHEN: the rotation_augmentation is applied
    THEN: After rotation, mean intensity of output values are the same as the input ones
          (rotation only moves the pixels)
    """
    torch.manual_seed(42) # set a random seed for reproducibility
    tgt = torch.rand(2, 300, 300) # create a target and a noisy input
    inp = tgt + 0.1 * torch.randn(2, 300, 300) # add Gaussian noise to the target to create an input

    inp_aug, tgt_aug = rotation_augmentation(inp, tgt, k)

    assert torch.isclose(inp_aug.mean(), inp.mean(), atol=1e-6), \
        f"After rotation the mean intensity of input changed from {inp.mean().item()} to {inp_aug.mean().item()}"

    assert torch.isclose(tgt_aug.mean(), tgt.mean(), atol=1e-6), \
        f"After rotation the mean intensity of target changed from {tgt.mean().item()} to {tgt_aug.mean().item()}"


@pytest.mark.parametrize("k", ROTATION_KS)
def test_data_aug_input_and_target_get_the_same_transformation(k):
    """
    GIVEN: the same projections are used as input and as target
    WHEN: the rotation_augmentation is applied
    THEN: both rotated input and target are similar to each other, 
          so a pair is rotated in the same way
    """

    torch.manual_seed(42) # set a random seed for reproducibility
    tgt = torch.rand(2, 300, 300) # create a target and a noisy input
    inp = tgt + 0.1 * torch.randn(2, 300, 300) # add Gaussian noise to the target to create an input

    # the intesity values of inp and tgt are different because inp has noise (test would fail)
    # so we use inp as tgt to just check if the same rotation is applied to both
    inp_aug, tgt_aug = rotation_augmentation(inp, inp, k)
    
    assert torch.equal(inp_aug, tgt_aug), "Input and target were rotated differently"


@pytest.mark.parametrize("k", ROTATION_KS)
def test_rotation_respects_the_channels_order(k):
    """
    GIVEN: an input and a target whose channels are each filled with a distinct constant value
    WHEN: the rotation_augmentation is applied
    THEN: every channel still holds its own constant value, so the channels order is (LE and HE)
    """

    inp = torch.stack([
        torch.full((300, 300), 1.0),
        torch.full((300, 300), 2.0),
    ])
    tgt = torch.stack([
        torch.full((300, 300), 3.0),
        torch.full((300, 300), 4.0),
    ])

    inp_aug, tgt_aug = rotation_augmentation(inp, tgt, k)

    assert torch.allclose(
        inp_aug,
        torch.stack([
            torch.full((300, 300), 1.0),
            torch.full((300, 300), 2.0),
        ])
    ), "rotation changes the channels order of input"

    assert torch.allclose(
        tgt_aug,
        torch.stack([
            torch.full((300, 300), 3.0),
            torch.full((300, 300), 4.0),
        ])
    ), "rotation changes the channels order of target"



def test_rotation_no_loss_of_body_texture2():
    """
    GIVEN: a noiseless target projection containing a centered oval (represents a mouse) 
           whose vertical radius 100, horizontal radius 50, interior value 0.5, periphery value 1.0, 
           and a noisy input projection created by adding Gaussian noise (std 0.1) to the target
    WHEN: rotation_augmentation is applied stepwise 4 times by 90 degrees (360 degrees total)
    THEN: the final target and input projections are identical to their original versions,

    Further explanation:

        after rotating projections 4 times 90 degrees stepwise, if any part of the oval goes outside
        in any 90 degrees rotation, that lost region cannot be recovered anymore, and after 4 times 90 degrees
        rotation, when it get to the initial form, there shouldn't be any difference between the original
        and the final rotated projection.
    """

    torch.manual_seed(42)  # set a random seed for reproducibility

    height, width = 300, 300

    # Create a centered oval shape in the target projection
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    cy, cx = height / 2.0, width / 2.0 # center of the oval ()mouse
    ry, rx = 100.0, 50.0  # vertical radius = 100, horizontal radius = 50 (appoximate mouse body size in pixels)
    border_thickness = 2.0  # periphery band width in normalized ellipse units

    ellipse_dist = torch.sqrt(((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2) # normalized distance from the center of the oval
    inside_mask = ellipse_dist <= 1.0 # mask for the interior of the oval
    periphery_mask = (ellipse_dist > (1.0 - border_thickness / min(ry, rx))) & inside_mask # mask for the periphery of the oval

    oval = torch.zeros((height, width), dtype=torch.float32) # create a noiseless target projection with the oval shape
    oval[inside_mask] = 0.5 # interior value of the oval
    oval[periphery_mask] = 1.0 # periphery value of the oval

    tgt = oval.unsqueeze(0).expand(2, -1, -1)  # noiseless target (2, 300, 300)
    inp = tgt + 0.1 * torch.randn(2, 300, 300)  # noisy input

    number_rotate = 4  # 360/90 = 4 times rotation for a full circle rotation
    inp_original = inp # store the original input projection before rotation
    tgt_original = tgt # store the original target projection before rotation
    for _ in range(number_rotate):
        inp_aug, tgt_aug = rotation_augmentation(inp, tgt, 1)  # rotate 90 degrees each time
        inp = inp_aug
        tgt = tgt_aug

    assert torch.equal(inp, inp_original), "Some part of the mouse body is lost after rotating the projections"
    assert torch.equal(tgt, tgt_original), "Some part of the mouse body is lost after rotating the projections"

# ----------------------------------------------------
# tests for flipping_augmentation function
# ----------------------------------------------------

@pytest.mark.parametrize("flip_type", FLIP_TYPES)
def test_flipping_returns_tensor(flip_type):
    """
    GIVEN: mouse input and target projection
    WHEN: the flipping_augmentation is applied
    THEN: it returns two torch tensors
    """
    inp = torch.full((2, 300, 300), 0.5)
    tgt = torch.full((2, 300, 300), 0.5)

    inp_aug, tgt_aug = flipping_augmentation(inp, tgt, flip_type)

    assert isinstance(inp_aug, torch.Tensor), f"Expected flipping_augmentation returns a tensor, got {type(inp_aug)}"
    assert isinstance(tgt_aug, torch.Tensor), f"Expected flipping_augmentation returns a tensor, got {type(tgt_aug)}"

@pytest.mark.parametrize("flip_type", FLIP_TYPES)
def test_flipping_output_is_float32(flip_type):
    """
    GIVEN: mouse input and target projection, both float32
    WHEN: the flipping_augmentation is applied
    THEN: both outputs are float32 as well
    """
    inp = torch.full((2, 300, 300), 0.5, dtype=torch.float32)
    tgt = torch.full((2, 300, 300), 0.5, dtype=torch.float32)

    inp_aug, tgt_aug = flipping_augmentation(inp, tgt, flip_type)
    assert inp_aug.dtype == torch.float32, f"Expected flipping_augmentation returns a float32, got {inp_aug.dtype}"
    assert tgt_aug.dtype == torch.float32, f"Expected flipping_augmentation returns a float32, got {tgt_aug.dtype}"

@pytest.mark.parametrize("flip_type", FLIP_TYPES)
def test_flipping_output_has_the_shape_of_original_ones(flip_type):
    """
    GIVEN: mouse input and target projection of shape (2, 300, 300)
    WHEN: the flipping_augmentation is applied
    THEN: both outputs keep the shape (2, 300, 300)
    """
    inp = torch.full((2, 300, 300), 0.5)
    tgt = torch.full((2, 300, 300), 0.5)

    inp_aug, tgt_aug = flipping_augmentation(inp, tgt, flip_type)
    assert inp_aug.shape == inp.shape, \
        f"Expected flipping_augmentation returns a shape {tuple(inp.shape)}, got {tuple(inp_aug.shape)}"
    
    assert tgt_aug.shape == tgt.shape, \
        f"Expected flipping_augmentation returns a shape {tuple(tgt.shape)}, got {tuple(tgt_aug.shape)}"

@pytest.mark.parametrize("flip_type", FLIP_TYPES)
def test_flipping_function_keeps_minimum_of_original_ones(flip_type):
    """
    GIVEN: mouse input and target projection
    WHEN: the flipping_augmentation is applied
    THEN: After flipping, minimum of output value are the same as the input ones
          (flipping only moves the pixels)
    """
    torch.manual_seed(42) # set a random seed for reproducibility
    tgt = torch.rand(2, 300, 300) # create a target and a noisy input
    inp = tgt + 0.1 * torch.randn(2, 300, 300) # add Gaussian noise to the target to create an input

    inp_aug, tgt_aug = flipping_augmentation(inp, tgt, flip_type)

    assert inp_aug.min() == inp.min(), \
        f"After flipping input the minimum changed from {inp.min().item()} to {inp_aug.min().item()}"

    assert tgt_aug.min() == tgt.min(), \
        f"After flipping target the minimum changed from {tgt.min().item()} to {tgt_aug.min().item()}"


@pytest.mark.parametrize("flip_type", FLIP_TYPES)
def test_flipping_function_keeps_maximum_of_original_ones(flip_type):
    """
    GIVEN: mouse input and target projection
    WHEN: the flipping_augmentation is applied
    THEN: After flipping, maximum of output value are the same as the input ones
          (flipping only moves the pixels)
    """
    torch.manual_seed(42) # set a random seed for reproducibility
    tgt = torch.rand(2, 300, 300) # create a target and a noisy input
    inp = tgt + 0.1 * torch.randn(2, 300, 300) # add Gaussian noise to the target to create an input

    inp_aug, tgt_aug = flipping_augmentation(inp, tgt, flip_type)

    assert inp_aug.max() == inp.max(), \
        f"After flipping input the maximum changed from {inp.max().item()} to {inp_aug.max().item()}"

    assert tgt_aug.max() == tgt.max(), \
        f"After flipping target the maximum changed from {tgt.max().item()} to {tgt_aug.max().item()}"


@pytest.mark.parametrize("flip_type", FLIP_TYPES)
def test_flipping_function_keeps_mean_intensity_of_original_ones(flip_type):
    """
    GIVEN: mouse input and target projection
    WHEN: the flipping_augmentation is applied
    THEN: After flipping, mean intensity of output values are the same as the input ones
          (flipping only moves the pixels)
    """
    torch.manual_seed(42) # set a random seed for reproducibility
    tgt = torch.rand(2, 300, 300) # create a target and a noisy input
    inp = tgt + 0.1 * torch.randn(2, 300, 300) # add Gaussian noise to the target to create an input

    inp_aug, tgt_aug = flipping_augmentation(inp, tgt, flip_type)

    assert torch.isclose(inp_aug.mean(), inp.mean(), atol=1e-6), \
        f"After flipping the mean intensity of input changed from {inp.mean().item()} to {inp_aug.mean().item()}"

    assert torch.isclose(tgt_aug.mean(), tgt.mean(), atol=1e-6), \
        f"After flipping the mean intensity of target changed from {tgt.mean().item()} to {tgt_aug.mean().item()}"


@pytest.mark.parametrize("flip_type", FLIP_TYPES)
def test_flipping_input_and_target_get_the_same_transformation(flip_type):
    """
    GIVEN: the same projections are used as input and as target
    WHEN: the flipping_augmentation is applied
    THEN: both outputs (input and target) are identical, so a pair are flipped in the same way
    """

    torch.manual_seed(42) # set a random seed for reproducibility
    tgt = torch.rand(2, 300, 300) # create a target and a noisy input
    inp = tgt + 0.1 * torch.randn(2, 300, 300) # add Gaussian noise to the target to create an input

    # the intesity values of inp and tgt are different because inp has noise (test would fail)
    # so we use inp as tgt to just check if the same flip is applied to both
    inp_aug, tgt_aug = flipping_augmentation(inp, inp, flip_type)

    assert torch.equal(inp_aug, tgt_aug), "Input and target were flipped differently"


@pytest.mark.parametrize("flip_type", FLIP_TYPES)
def test_flipping_respects_the_channels_order(flip_type):
    """
    GIVEN: an input and a target whose channels are each filled with a distinct constant value
    WHEN: the flipping_augmentation is applied
    THEN: every channel still holds its own constant value, so the channels order is (LE and HE)
    """

    inp = torch.stack([
        torch.full((300, 300), 1.0),
        torch.full((300, 300), 2.0),
    ])
    tgt = torch.stack([
        torch.full((300, 300), 3.0),
        torch.full((300, 300), 4.0),
    ])

    inp_aug, tgt_aug = flipping_augmentation(inp, tgt, flip_type)

    assert torch.allclose(
        inp_aug,
        torch.stack([
            torch.full((300, 300), 1.0),
            torch.full((300, 300), 2.0),
        ])
    ), "Flipping changes the channels order of input"

    assert torch.allclose(
        tgt_aug,
        torch.stack([
            torch.full((300, 300), 3.0),
            torch.full((300, 300), 4.0),
        ])
    ), "Flipping changes the channels order of target"