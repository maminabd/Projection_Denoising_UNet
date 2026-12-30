
import torch
from projection_denoising_unet.unet import ResBlock, UNet
import torch.nn.functional as F
import math

def test_ResBlock_output_size():
    """
    GIVEN: an input with in_channels = 2 channels
    WHEN: ResBlock forward is called
    THEN: the output of ResBlock has the out_channels = 32 channels with the same batch_size and spatial size i.e. (B, _, H, W)
    """
    torch.manual_seed(42) # for reproduciblity across runs
    block = ResBlock(in_channels=2, out_channels=32) # instantiate the Resblock (building block of the UNet architecture)

    output = block(torch.randn(8, 2, 300, 300)) # forward a random input through the block

    assert output.shape == (8, 32, 300, 300), f"Expected shape (8, 32, 300, 300) in output of ResBlock, got {tuple(output.shape)}"


def test_ResBlock_output_dtype():
    """
    GIVEN: a float32 input tensor
    WHEN: ResBlock forward is called
    THEN: the output tensor of ResBlock is still float32
    """
    torch.manual_seed(42) # for reproduciblity across runs
    block = ResBlock(in_channels=2, out_channels=32) # instantiate the Resblock (building block of the UNet architecture)

    output = block(torch.randn(8, 2, 300, 300, dtype=torch.float32)) # forward a random float32 input through the block

    assert output.dtype == torch.float32, f"Expected float32 in output of ResBlock, got {output.dtype}"


def test_ResBlock_output_is_non_negative():
    """
    GIVEN: an input that contains negative values
    WHEN: ResBlock forward is called
    THEN: every output value of ResBlock is >= 0, since the block ends with a ReLU
    """
    torch.manual_seed(42) # for reproduciblity across runs
    block = ResBlock(in_channels=2, out_channels=32) # instantiate the Resblock (building block of the UNet architecture)

    output = block(torch.randn(8, 2, 300, 300)) # forward a random input through the block

    assert torch.all(output >= 0), "ResBlock output should be non-negative."


def test_unet_output_is_non_negative():
    """
    GIVEN: an input that contains negative values
    WHEN: UNet forward is called
    THEN: every output value is >= 0, as projection intensities cannot be negative.
    """
    torch.manual_seed(42)  # for reproduciblity across runs
    model = UNet(in_channels=2, out_channels=2)  # instantiate the UNet
    model.eval()  # switch to evaluation mode (do inference) and no training mode

    with torch.no_grad():  # here we only do inference, so no gradients needed
        output = model(torch.randn(8, 2, 300, 300))  # forward a random input through the model

    
    assert torch.all(output >= 0), "The UNet output should be non-negative."


def test_unet_keeps_output_shape_divisible_hw():
    """
    GIVEN: an input with shape whose height and width are divisible by 16 e.g. (8, 2, 160, 160)
                 all height and width values during halving with MaxPool2d(2) in the UNet are integers.
    WHEN: UNet forward is called
    THEN: the output of UNet has exactly the same shape as input. 
    """
    
    torch.manual_seed(42)  # for reproducible across runs
    model = UNet(in_channels=2, out_channels=2)  # instantiate the UNet
    model.eval()  # switch to evaluation mode (do inference) and no training mode
    
    # do inference, no gradients needed
    with torch.no_grad():  
        output = model(torch.randn(8, 2, 160, 160))  # forward a random input through the model

    assert output.shape == (8, 2, 160, 160), f"Expected shape (8, 2, 160, 160) in output of UNet, got {tuple(output.shape)}"
    
   
def test_unet_keeps_output_shape_nondivisible_hw():
    """
    GIVEN: an input with shape whose height and width are not divisible by 16 e.g. (8, 2, 301, 301)
                height and width values during halving with MaxPool2d(2) in the UNet become decimal numbers.
    WHEN: UNet forward is called
    THEN: the output of UNet has exactly the same shape as input. 
    """
    
    torch.manual_seed(42)  # for reproducible across runs
    model = UNet(in_channels=2, out_channels=2)  # instantiate the UNet
    model.eval()  # switch to evaluation mode (do inference) and no training mode
    
    # do inference, no gradients needed
    with torch.no_grad():  
        output = model(torch.randn(8, 2, 301, 301))  # forward a random input through the model

    assert output.shape == (8, 2, 301, 301), f"Expected shape (8, 2, 301, 301) in output of UNet, got {tuple(output.shape)}"
  
def test_unet_supports_smaller_out_channels():
    """
    GIVEN: a UNet built with an out_channels value smaller than in_channels
    WHEN: forward is called
    THEN: the output has exactly out_channels channels
    """
    torch.manual_seed(42) # for reproducible across runs
    model = UNet(in_channels=3, out_channels=1) # instantiate the UNet with 2 channels input and 1 channel output
    model.eval() # switch to evaluation mode (do inference) and no training mode

    # do inference, no gradients needed
    with torch.no_grad():
        output = model(torch.randn(4, 3, 300, 300)) # forward a random 4 channels input through the model

    assert output.shape == (4, 1, 300, 300), f"Expected shape (4, 1, 300, 300) in output of UNet, got {tuple(output.shape)}"


def test_unet_supports_larger_out_channels():
    """
    GIVEN: a UNet built with an out_channels value is larger than in_channels
    WHEN: forward is called
    THEN: the output has exactly out_channels channels
    """
    torch.manual_seed(42) # for reproducible across runs
    model = UNet(in_channels=1, out_channels=3) # instantiate the UNet with 1 channel input and 3 channel output
    model.eval() # switch to evaluation mode (do inference) and no training mode

    # do inference, no gradients needed
    with torch.no_grad():
        output = model(torch.randn(4, 1, 300, 300)) # forward a random 1 channel input through the model

    assert output.shape == (4, 3, 300, 300), f"Expected shape (4, 3, 300, 300) in output of UNet, got {tuple(output.shape)}"


def test_unet_supports_non_square_inputs_w_larger():
    """
    GIVEN: a UNet with 1 input and 3 output channels, and inputs of odd and non-square sizes
    WHEN: UNet forward is called
    THEN: the output keeps the height and width and has 3 channels
    """
    torch.manual_seed(42)
    model = UNet(in_channels=2, out_channels=2).eval()

    with torch.no_grad():
            output = model(torch.randn(4, 2, 40, 56))

    assert output.shape == (4, 2, 40, 56), \
        f"Input 40x56: expected shape (4, 2, 40, 56) for output, got {tuple(output.shape)}"
                

def test_unet_supports_non_square_inputs_h_larger():
    """
    GIVEN: a UNet with 1 input and 3 output channels, and inputs of odd and non-square sizes
    WHEN: UNet forward is called
    THEN: the output keeps the height and width and has 3 channels
    """
    torch.manual_seed(42)
    model = UNet(in_channels=2, out_channels=2).eval()

    with torch.no_grad():
            output = model(torch.randn(4, 2, 47, 33))
    
    assert output.shape == (4, 2, 47, 33), \
        f"Input 47x33: expected shape (4, 2, 47, 33) for output, got {tuple(output.shape)}"


def test_unet_supports_batch_size_one():
    """
    GIVEN: a single-sample batch (B=1) (in case of low GPU memory or for inference on a single image)
    WHEN: UNet forward is called in eval mode
    THEN: the forward pass runs without error and returns the expected shape
    """
    torch.manual_seed(42) # for reproducibility across runs
    model = UNet(in_channels=2, out_channels=2) # instantiate the UNet
    model.eval() # switch to evaluation mode (do inference) and no training mode

    with torch.no_grad():
        output = model(torch.randn(1, 2, 300, 300))

    assert output.shape == (1, 2, 300, 300), f"Expected shape (1, 2, 300, 300) in output of UNet, got {tuple(output.shape)}"


def test_unet_trains_every_parameter():
    """
    GIVEN: a UNet in training mode
    WHEN: a loss computed from its output is backpropagated
    THEN: every parameter in every blockreceives a gradient
    """
    torch.manual_seed(42) # for reproducibility across runs
    model = UNet(in_channels=2, out_channels=2) # instantiate the UNet
    model.train() # switch to training mode (for dropout, batchnorm, etc.)

    output = model(torch.rand(2, 2, 31, 31)) # forward a random input through the model
    output.sum().backward() # compute gradients by backpropagating loss (sum of outputs)

    # named_parameters() addresses (name, parameter) for every trainable weight/bias,
    # e.g. ("down1.attn.query.weight", <Parameter [128,128,1,1]>).
    unused = [name for name, parameter in model.named_parameters() if parameter.grad is None]

    # "unused" is the name, parameter of those don't see any gradient in backward().
    assert not unused, f"These parameters never received a gradient: {unused}"


def test_unet_feature_map_shapes_at_every_level():
    """
    GIVEN: an input whose shape (4, 2, 300, 300) B:atch size, C: Channels, H: Height, W: Width
            which is non-divisible by 16,  
    WHEN: UNet forward is called
    THEN: the encoder levels have 32, 64, 128, 256 channels at 300, 150, 75, 37 pixels, 
          the bottleneck has 512 channels at 18 pixels, 
          and the decoder levels reverse to the 32 channels at 300 pixels
    """
    torch.manual_seed(42) # for reproducibility across runs
    model = UNet(in_channels=2, out_channels=2).eval() # switch to evaluation mode (do inference) and no training mode

    shapes = {}

    # recover the encoder and decoder layers of the UNet model by their names
    # and register a hook to capture the spatial size of the output tensor during the forward pass.
    for name in ('enc1', 'enc2', 'enc3', 'enc4', 'bridge', 'dec4', 'dec3', 'dec2', 'dec1'):
        getattr(model, name).register_forward_hook(
            lambda module, inputs, output, name=name: shapes.update({name: tuple(output.shape)}))

    with torch.no_grad(): # disable gradient calculation for inference
        model(torch.randn(4, 2, 300, 300)) # forward a random input through the model

    # Compare the captured shapes with the expected shapes at each level of the UNet architecture.
    expected = {'enc1': (4, 32, 300, 300), 'enc2': (4, 64, 150, 150), 'enc3': (4, 128, 75, 75),
                'enc4': (4, 256, 37, 37), 'bridge': (4, 512, 18, 18),
                'dec4': (4, 256, 37, 37), 'dec3': (4, 128, 75, 75), 'dec2': (4, 64, 150, 150),
                'dec1': (4, 32, 300, 300)}
    
    assert shapes == expected, f"Unexpected feature map shapes: {shapes}"


def test_unet_decoder_realigns_with_the_skip_connections():
    """
    GIVEN: a 300x300 input, whose some of the encoder sizes (300, 150, 75, 37) are not all halvable
    WHEN: UNet forward is called
    THEN: every decoder level ends up with the spatial size of the encoder level it is paired with
    """
    torch.manual_seed(42) # for reproducibility across runs

    # instantiate the UNet and switch to evaluation mode (do inference) and no training mode
    model = UNet(in_channels=2, out_channels=2).eval()

    sizes = {}

    # recover the encoder and decoder layers of the UNet model by their names
    # and register a hook to capture the spatial size of the output tensor during the forward pass.
    for name in ('enc1', 'enc2', 'enc3', 'enc4', 'dec1', 'dec2', 'dec3', 'dec4'):
        getattr(model, name).register_forward_hook(
            lambda module, inputs, output, name=name: sizes.update({name: tuple(output.shape[2:])}))

    # forward pass without computing gradients
    with torch.no_grad(): # disable gradient calculation for inference
        model(torch.randn(4, 2, 300, 300)) # forward a random input through the model

    # Compare the captured sizes of the decoder levels with the corresponding encoder levels to ensure they match.
    for level in (1, 2, 3, 4):
        assert sizes[f'dec{level}'] == sizes[f'enc{level}'], (
            f"Decoder level {level} has size {sizes[f'dec{level}']} but its skip connection "
            f"has size {sizes[f'enc{level}']}"
        )

def test_unet_is_deterministic_in_eval_mode():
    """
    GIVEN: a UNet in eval mode (dropout off) 
    WHEN: the same input goes through it twice
    THEN: the two outputs are identical and there is no randomness in the forward pass
    """
    torch.manual_seed(42) # for reproducibility across runs
    model = UNet().eval() # switch to evaluation mode (do inference) and no training mode, 
    x = torch.rand(4, 2, 300, 300)

    with torch.no_grad(): # disable gradient calculation for inference
        first = model(x) # do the first forward pass
        second = model(x) # do the second forward pass with the same input

    assert torch.equal(first, second), "An eval mode forward pass should be deterministic"

def test_unet_dropout_is_active_in_train_mode():
    """
    GIVEN: a UNet in train mode, which contains dropout layers
    WHEN: the same input goes through it twice
    THEN: the outputs differ, because a different set of channels is dropped out each time
    """
    torch.manual_seed(42) # for reproducibility across runs
    model = UNet().train() # switch to training mode (for dropout, batchnorm, etc.)
    x = torch.rand(4, 2, 300, 300)

    with torch.no_grad():
        first = model(x) # do the first forward pass
        second = model(x) # do the second forward pass with the same input

    assert not torch.allclose(first, second), "Dropout should make changes in train mode passes"


"""
====================================================================================================
Tests for _match_size function of UNet class in the "unet.py" 
====================================================================================================
"""

def test_match_size_returns_sameshape_when_equalsize():
    """
    GIVEN: an upsampled tensor and an encoder tensor with the same spatial size
    WHEN: _match_size is called
    THEN: the shape of returned tensor is unchanged
    """
    ups = torch.randn(8, 32, 150, 150)
    encd = torch.randn(8, 32, 150, 150)

    matched_size = UNet._match_size(ups, encd)

    assert matched_size.shape == ups.shape, (
    f"The shape of output tensor of _match_size should remain unchanged when the ups/encd spatial dimensions already match, " 
    f"Expected shape {tuple(ups.shape)}, got {tuple(matched_size.shape)}"
    )

def test_match_size_returns_samevalues_when_equalsize():
    """
    GIVEN: an upsampled tensor and an encoder tensor with the same spatial size
    WHEN: _match_size is called
    THEN: the returned tensor is unchanged (no interpolation happened)
    """
    
    ups = torch.randn(8, 32, 150, 150)
    encd = torch.randn(8, 32, 150, 150)

    matched_size = UNet._match_size(ups, encd)

    assert torch.equal(matched_size, ups), "The output values of UNet._match_size should be identical to the input values when resizing is not needed."


def test_match_size_ups_smaller():
    """
    GIVEN: an upsampled tensor with smaller spatial dimensions than the encoder tensor
    WHEN: _match_size is called
    THEN: the output with adjusted size has the same height and width as the encoder tensor
                 while batch size and number of channels are not changed.
    """
    
    ups = torch.randn(8, 16, 31, 31)
    encd = torch.randn(8, 16, 32, 32)

    matched_size = UNet._match_size(ups, encd)

    assert matched_size.shape == (8, 16, 32, 32), (
    f"The height and width of output tensor of UNet._match_size should match the encoder tensor's ones, "
    f"Expected shape (8, 16, 32, 32), got {tuple(matched_size.shape)}"
    )
    
def test_match_size_ups_larger():
    """
    GIVEN: an upsampled tensor with larger spatial dimensions than the encoder tensor
    WHEN: _match_size is called
    THEN: the output with matched size has the same height and width as the encoder tensor
               while batch size and number of channels are not changed.
    """
    
    ups = torch.randn(8, 16, 33, 33)
    encd = torch.randn(8, 16, 32, 32)

    matched_size = UNet._match_size(ups, encd)
    
    assert matched_size.shape == (8, 16, 32, 32), (
    f"The height and width of output tensor of UNet._match_size should match the encoder tensor's ones, "
    f"Expected shape (8, 16, 32, 32), got {tuple(matched_size.shape)}"
    )

def test_match_size_with_different_h_w():
    """
    GIVEN: an upsampled tensor whose height and width differ, and differ drastically with encoder ones
    WHEN: _match_size is called
    THEN: Both spatial dimensions are resized to match the encoder tensor
    """
    
    ups = torch.randn(8, 16, 31, 41)
    encd = torch.randn(8, 16, 39, 53)

    matched_size = UNet._match_size(ups, encd)

    assert matched_size.shape == (8, 16, 39, 53), (
    f"The height and width of output tensor of UNet._match_size should match the encoder tensor's ones, "
    f"Expected shape (8, 16, 39, 53), got {tuple(matched_size.shape)}"
    )


def test_match_size_preserves_dtype():
    """
    GIVEN: an upsampled tensor with a specific data type
    WHEN: _match_size is called to resize its spatial dimensions
    THEN: the output after matching size preserves the input tensor's data type
    """
    ups = torch.randn(8, 16, 31, 31, dtype=torch.float32)
    encd = torch.randn(8, 16, 32, 32, dtype=torch.float32)

    matched_size = UNet._match_size(ups, encd)

    assert matched_size.dtype == ups.dtype, (
    f"The output tensor of UNet._match_size should preserve the data type of the input upsampled tensor, "
    f"Expected dtype {ups.dtype}, got {matched_size.dtype}"
    )
    
def test_match_size_preserves_device():
    """
    GIVEN: an upsampled tensor with a specific device
    WHEN: _match_size is called to resize its spatial dimensions
    THEN: the output after matching size preserves the input tensor's device (cpu or cuda or ...)
    """
    ups = torch.randn(8, 16, 31, 31)
    encd = torch.randn(8, 16, 32, 32)

    matched_size = UNet._match_size(ups, encd)

    assert matched_size.device == ups.device, (
    f"The output tensor of UNet._match_size should remain on the same device as the input upsampled tensor, "
    f"Expected device {ups.device}, got {matched_size.device}"
    )
    
    
def test_match_size_nochange_constant_tensor():
    """
    GIVEN: a tensor whose intensity values are constant value of 0.5
    WHEN: _match_size is called to resize its spatial dimensions
    THEN: the output after matching size should be a tensor with the same constant intensity value
    """
    
    ups  = torch.full((8, 16, 33, 33), 0.5)
    encd = torch.randn(8, 16, 32, 32)

    out = UNet._match_size(ups, encd)

    assert torch.allclose(out, torch.full_like(out, 0.5)), (
    f"Expected all output values of UNet._match_size remain constant value of 0.5, "
    f"but got minimum {out.min().item():.4f} and maximum {out.max().item():.4f}"
)


def test_match_size_matches_handy_calculated_bilinear_interpolation():
    """
    GIVEN: a 3x3 tensor upsampled to 4x4 (encoder tensor has the 4x4 spatial size)
    WHEN: _match_size is called
    THEN: the resized values match bilinear interpolation (align_corners=False)
          calculated by hand for each 16 output pixels
          
        How to calculate 4x4 tensor by hand
        -----------------------------------
        With align_corners=False, an output pixel index maps to the input
        coordinate:
    
            src = (output_index + 0.5) * (input_size / output_size) - 0.5
    
        - output_index values are (0, 1, 2, 3),

        - input_size/output_size = 3/4 = 0.75, converts output units to input units

        - that +0.5 moves to the pixel centre, 

        - that -0.5 shifts back to "index 0 = centre of input pixel 0". 
        
        - Bilinear interpolation then uses the two neighbouring input pixels of "src"
          weighted by how close "src" is to each. 
        
        - Coordinates outside the image are clamped to the border.

        - for a 3 -> 4 upsample this always works for the fixed pair
          of row/column weights, independently of height or width.

            output_index =0 : src = -0.125 -> clamped to 0 -> input index 0,         weight 1.0
            output_index =1 : src =  0.625 -> input index 0,1 with weights 0.375, 0.625
            output_index =2 : src =  1.375 -> input index 1,2 with weights 0.625, 0.375
            output_index =3 : src =  2.125 -> clamped to 2 -> input index 2,         weight 1.0
    
        bilinear interpolation is separable, so each output pixel is (row weight) x (column weight) applied to the index of 3x3 input.
        
        some calculation examples:

        (0,0): corner -> row0 w=1.0, col0 w=1.0          -> 1.0
    
        (0,1): row0 w=1.0, col blend 0.375*1 + 0.625*2   -> 1.625
    
        (1,1): 0.375*0.375*1 + 0.375*0.625*2
             + 0.625*0.375*4 + 0.625*0.625*5            -> 3.5
    
        (2,2): 0.625*0.625*5 + 0.625*0.375*6
             + 0.375*0.625*8 + 0.375*0.375*9            -> 6.5
    
        (3,3): corner -> row2 w=1.0, col2 w=1.0          -> 9.0
    """

    # A 2D matrix, reshaped with .view(1, 1, 3, 3) into the expected 4D (batch size=1, channels=1, height=3, width=3).
    ups = torch.tensor([[1., 2., 3.],
                        [4., 5., 6.],
                        [7., 8., 9.]]).view(1, 1, 3, 3)

    # create a tensor for encoder while spatial dimensions (h=4, w=4) matters here, not values.
    encd = torch.randn(1, 1, 4, 4)

    # _match_size should upsample ups from 3x3 to encd with 4x4 using bilinear interpolation with align_corners=False.
    matched_size = UNet._match_size(ups, encd)

    # A 2D matrix, reshaped with .view(1, 1, 4, 4) into the expected 4D (batch size=1, channels=1, height=4, width=4)
    # values are calculated by hand from the row/column weights described in the docstring. 
    handy_calculated = torch.tensor([[1.,     1.625, 2.375, 3.    ],
                                  [2.875,  3.5,   4.25,  4.875 ],
                                  [5.125,  5.75,  6.5,   7.125 ],
                                  [7.,     7.625, 8.375, 9.    ]]).view(1, 1, 4, 4)

    # Compare them with a tolerance for floating-point round-off errors of atol=1e-6.
    assert torch.allclose(matched_size, handy_calculated, atol=1e-6), (
    f"The UNet._match_size output doesn't match the handy-calculated values of the bilinear interpolation, "
    f"expected {handy_calculated}, got {matched_size}"
    )

def test_unet_eval_output_does_not_depend_on_rest_of_batch():
    """
    GIVEN: a UNet in eval mode and a batch of 4 different projections
    WHEN: the first projection is denoised in 2 ways: alone and together with the other 3 projections
    THEN: the results are the same, 
          because eval-mode BatchNorm uses fixed statistics instead of statistics of the batch
    """
    torch.manual_seed(42) # for reproducibility across runs
    model = UNet().eval() # switch to evaluation mode (do inference) and no training mode
    batch = torch.rand(4, 2, 300, 300) # a batch of 4 different projections

    with torch.no_grad(): # here we only do inference, so no gradients needed

        alone = model(batch[:1]) # denoise the first projection alone, 
        # meaning BatchNorm layer uses only the statistics of the first projection
        
        together = model(batch)[:1] # denoise the first projection inside the batch, 
        # meaning the BatchNorm layers uses the statistics of the whole batch instead of the fixed statistics

    assert torch.allclose(alone, together, atol=1e-6), (
        f"The output should not depend on the other samples, "
        f"but the result of single projection is {alone} is different from "
        f"the result of the same projection in a batch {together}"
    )

def test_unet_can_learn():
    """
    GIVEN: a UNet and one noisy/clean pair
    WHEN: a few optimizer steps on the L1 loss are taken
    THEN: the loss goes down, which shows gradients flow through the whole architecture
          and the weights update in a useful direction
    """
    torch.manual_seed(42) # for reproducibility across runs

    clean = torch.rand(2, 2, 32, 32) * 0.5 + 0.5 # create a random clean image with values in [0.5, 1.0]

    # create a noisy version of the clean image by adding Gaussian noise and clamping values to [0, 1]
    noisy = (clean + 0.1 * torch.randn_like(clean)).clamp(0, 1)

    model = UNet().train() # switch to training mode (for dropout, batchnorm, etc.)

    # create an AdamW optimizer for the model's parameters with a constant learning rate of 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    losses = []
    for _ in range(10): # perform 20 optimization steps
        optimizer.zero_grad() # reset gradients to zero before backpropagation

        # compute the L1 loss between the model's output and the clean image
        loss = torch.nn.functional.l1_loss(model(noisy), clean) 

        loss.backward() # compute gradients by backpropagating the loss

        optimizer.step() # update the model's parameters based on the computed gradients

        losses.append(loss.item()) # record the loss value for this step

    # Check that the loss of the last step is decreased by at least 25% compared to the first step,
    # indicating that the model is learning
    assert losses[-1] < losses[0] * 0.75, \
        f"The loss should drop clearly over 10 steps, got {losses[0]} -> {losses[-1]}"                       


def test_unet_state_dict_roundtrip_reproduces_the_output(tmp_path):
    """
    GIVEN: a UNet whose weights were saved
    WHEN: they are loaded into a UNet that is initialized differently
    THEN: both models give the same output in eval mode (this is what happens in predict.py)
    """
    torch.manual_seed(1) # for reproducibility across runs
    model = UNet().eval() # switch to evaluation mode (do inference) and no training mode
    path = tmp_path / "unet.pth" # path to save the model's state_dict
    torch.save(model.state_dict(), path) # save the model's state_dict to the specified path

    torch.manual_seed(2) # change the seed to initialize a different model
    restored = UNet().eval() # switch to evaluation mode (do inference) and no training mode
    restored.load_state_dict(torch.load(path, weights_only=True)) # load the saved state_dict into the new restored model
    x = torch.rand(1, 2, 48, 48) # a random input to test the output of both models

    # Compare the outputs of the original and new restored models to ensure they are identical
    with torch.no_grad(): # disable gradient calculation for inference
        assert torch.equal(model(x), restored(x)), "A restored model should reproduce the saved one"