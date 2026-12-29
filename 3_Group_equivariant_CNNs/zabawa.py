import numpy as np
import torch
import cv2
import os
import torch.nn.functional as F

import matplotlib.pyplot as plt

def translate(x, v):
    return x.roll((v[0],v[1]), dims=(-2, -1))

# A 90-deg rotation operation, where r is the number of rotations applied (i.e., r = 0, 1, 2, 3) indexing the $C_4$ group elements.
def rotate(x, r):
    return x.rot90(r, dims=(-2, -1))

def LoadRekas(file_path):
    image = cv2.imread(os.path.join('./obracanie_rekasa', file_path), cv2.IMREAD_GRAYSCALE)
    if image.dtype == 'uint8': image = image.astype('float32') / 255.  # return to float
    H = image.shape[0]
    W = image.shape[1]
    diff = int((H-W)/2)
    image = image[diff:diff + W, 0:W]
    return image, W

image, S = LoadRekas("rekas1.jfif")

print(image.shape)

# image: numpy.ndarray, np. shape (H, W)
x = torch.from_numpy(image).float()

# Dodaj batch i channel dimensions
x = x.unsqueeze(0).unsqueeze(0)

'''
r = 1
gx = rotate(x, r)

plt.imshow(x[0, 0].numpy())
plt.title('Original Image $x$')
plt.show()

plt.imshow(gx[0, 0].numpy())
plt.title('Rotated Image $g.x$')
plt.show()

filter3x3 = torch.randn(1, 1, 3, 3)

plt.imshow(filter3x3[0, 0].numpy())
plt.title('Filter')
plt.show()

v = (200,300)  # translate by vector v=(2,3) (periodic b.c.)
gx = translate(x, v)

plt.imshow(x[0, 0].numpy())
plt.title('Original Image $x$')
plt.show()

plt.imshow(gx[0, 0].numpy())
plt.title('Translated Image $g.x$')
plt.show()

# ...then test equivariance:
psi_x = torch.conv2d(x, filter3x3, bias=None, padding=1)
#psi_x = torch.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), filter3x3, bias=None, padding=0)
psi_gx = torch.conv2d(gx, filter3x3, bias=None, padding=1)
#psi_gx = torch.conv2d(F.pad(gx, (1, 1, 1, 1), mode="circular"), filter3x3, bias=None, padding=0)

g_psi_x = translate(psi_x, v)

plt.imshow(g_psi_x[0, 0].numpy())
plt.title('$g.\\psi(x)$')
plt.show()

plt.imshow(psi_gx[0, 0].numpy())
plt.title('$\\psi(g.x)$')
plt.show()

plt.imshow((g_psi_x-psi_gx)[0, 0].numpy())
plt.title('$g.\\psi(x)-\\psi(g.x)$')
plt.show()

filter3x3 = torch.randn(1, 1, 3, 3)

plt.imshow(filter3x3[0, 0].numpy())
plt.title('Filter')
plt.show()

r = 1
gx = rotate(x, r)

plt.imshow(x[0, 0].numpy())
plt.title('Original Image $x$')
plt.show()

plt.imshow(gx[0, 0].numpy())
plt.title('Rotated Image $g.x$')
plt.show()

# ...then test equivariance:
psi_x = torch.conv2d(x, filter3x3, bias=None, padding=1)
psi_gx = torch.conv2d(gx, filter3x3, bias=None, padding=1)

g_psi_x = rotate(psi_x, r)

plt.imshow(g_psi_x[0, 0].numpy())
plt.title('$g.\\psi(x)$')
plt.show()

plt.imshow(psi_gx[0, 0].numpy())
plt.title('$\\psi(g.x)$')
plt.show()

plt.imshow((g_psi_x-psi_gx)[0, 0].numpy())
plt.title('$g.\\psi(x)-\\psi(g.x)$')
plt.show()

filter3x3 = torch.empty((1, 1, 3, 3))
# fill the central pixel
filter3x3[0, 0, 1, 1] = np.random.randn()
# fill the ring of radius 1 around it with a unique value
mask = torch.ones(3, 3, dtype=torch.bool)
mask[1, 1] = 0
filter3x3[0, 0, mask] = np.random.randn()

plt.imshow(filter3x3[0, 0].numpy())
plt.title('Filter')
plt.show()


psi_x = torch.conv2d(x, filter3x3, bias=None, padding=1)
psi_gx = torch.conv2d(gx, filter3x3, bias=None, padding=1)

g_psi_x = rotate(psi_x, r)

plt.imshow(g_psi_x[0, 0].numpy())
plt.title('$g.\\psi(x)$')
plt.show()

plt.imshow(psi_gx[0, 0].numpy())
plt.title('$\\psi(g.x)$')
plt.show()

plt.imshow((g_psi_x-psi_gx)[0, 0].numpy(), vmin=-0.1, vmax=0.1)
plt.title('$g.\\psi(x)-\\psi(g.x)$')
plt.show()
'''

class LiftingConv2d(torch.nn.Module):

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int = 0):

        super(LiftingConv2d, self).__init__()

        self.kernel_size = kernel_size
        self.stride = 1
        self.dilation = 1
        self.padding = 2
        self.out_channels = out_channels
        self.in_channels = in_channels

        # let's create a tensor which stores the learnable filters
        # this layer have `out_channels x in_channels` different learnable filters, each of shape `kernel_size x kernel_size`
        edge_kernel = torch.tensor([
            [-1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1],
            [0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1]
        ], dtype=torch.float32)

        randn_t = edge_kernel.unsqueeze(0).unsqueeze(0).repeat(
            self.out_channels, self.in_channels, 1, 1
        )

        #randn_t = torch.randn(self.out_channels, self.in_channels, self.kernel_size, self.kernel_size)
        self.weight = torch.nn.Parameter(randn_t/np.sqrt(self.out_channels * self.in_channels), requires_grad=True)

        # bias is shared over the 4 rotations
        # it has `out_channels` learnable parameters, one for each independent output
        self.bias = torch.nn.Parameter(torch.zeros(self.out_channels), requires_grad=True)

    def build_filter(self):

        # now we build the bigger filter of shape `out_channels x 4 x in_channels x kernel_size x kernel_size` by rotating 4 times
        # it should contain the learnable filter rotated `r` times
        _filter = torch.stack([rotate(self.weight, r) for r in range(4)], dim=1)  # stack concateantes along a new dimension dim

        # now build the `_bias[:, i]` should contain a copy of the learnable bias for each `i=0,1,2,3`
        _bias = torch.stack([self.bias for r in range(4)], dim=1)
        return _filter, _bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        _filter, _bias = self.build_filter()

        assert _bias.shape == (self.out_channels, 4)
        assert _filter.shape == (self.out_channels, 4, self.in_channels, self.kernel_size, self.kernel_size)

        # to be able to use torch.conv2d, we need to reshape the filter and bias to stack together all filters
        _filter = _filter.reshape(self.out_channels * 4, self.in_channels, self.kernel_size, self.kernel_size)
        _bias = _bias.reshape(self.out_channels * 4)

        out = torch.conv2d(x, _filter,
                        stride=self.stride,
                        padding=self.padding,
                        dilation=self.dilation,
                        bias=_bias)
        # `out` has now shape `batch_size x out_channels*4 x W x H`
        # we need to reshape it to `batch_size x out_channels x 4 x W x H` to have the shape we expect
        return out.view(-1, self.out_channels, 4, out.shape[-2], out.shape[-1])

# Let's check if the layer is really equivariant

in_channels = 1
out_channels = 1
kernel_size = 5
batchsize = 1

layer = LiftingConv2d(in_channels=in_channels, out_channels=out_channels, kernel_size = kernel_size, padding=1)
layer.eval()

filters, _ = layer.build_filter()

print(filters.shape)

gx = rotate(x, 1)

plt.imshow(x[0, 0].numpy())
plt.title('Original Image $x$')
plt.show()

plt.imshow(gx[0, 0].numpy())
plt.title('Rotated Image $g.x$')
plt.show()

# compute the output
psi_x = layer(x)
psi_gx = layer(gx)

print(psi_x.shape)

assert psi_x.shape == (batchsize, out_channels, 4, S, S)

fig, axes = plt.subplots(1, 4, sharex=True, sharey=True, squeeze=True, figsize=(16, 4))
for i in range(4):
  axes[i].imshow(filters[0, i, 0].detach().numpy())
fig.suptitle('filters')
plt.show()

fig, axes = plt.subplots(1, 4, sharex=True, sharey=True, squeeze=True, figsize=(16, 4))
for i in range(4):
  axes[i].imshow(rotate(psi_x[0, 0, i], 1).detach().numpy())
plt.suptitle('$g.\\psi(x)$')
plt.show()

fig, axes = plt.subplots(1, 4, sharex=True, sharey=True, squeeze=True, figsize=(16, 4))
for i in range(4):
  axes[i].imshow(psi_gx[0, 0, i].detach().numpy())
fig.suptitle('$\\psi(g.x)$')
plt.show()

# check the model has the right number of parameters
assert layer.weight.numel() == in_channels * out_channels * kernel_size**2
assert layer.bias.numel() == out_channels

class GroupConv2d(torch.nn.Module):

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int = 0):

        super(GroupConv2d, self).__init__()

        self.kernel_size = kernel_size
        self.stride = 1
        self.dilation = 1
        self.padding = padding
        self.out_channels = out_channels
        self.in_channels = in_channels

        filters = torch.tensor([
            # 1. Duża, nieregularna struktura w lewym górnym obszarze
            [
                [2, 2, 1, 0, -1],
                [2, 2, 1, 0, -1],
                [1, 1, 0, -1, -1],
                [0, 0, -1, -1, -2],
                [-1, -1, -1, -2, -2]
            ],

            # 2. Duża struktura przesunięta w prawą stronę
            [
                [-1, -1, 0, 1, 2],
                [-1, 0, 1, 2, 2],
                [0, 1, 2, 2, 2],
                [0, 1, 2, 1, 1],
                [-1, 0, 1, 1, 0]
            ],

            # 3. Asymetryczna struktura centralna
            [
                [-1, 0, 0, -1, -2],
                [0, 1, 2, 1, -1],
                [0, 2, 3, 2, 0],
                [-1, 1, 2, 1, 0],
                [-2, -1, 0, 0, 1]
            ],

            # 4. Duża, wydłużona struktura po przekątnej
            [
                [2, 2, 1, 0, -1],
                [2, 2, 1, 0, -1],
                [1, 1, 1, 0, -1],
                [0, 0, 1, 1, 0],
                [-1, -1, 0, 1, 2]
            ]
        ], dtype=torch.float32)

        randn_t = filters.unsqueeze(0).unsqueeze(0).repeat(
            self.out_channels,
            self.in_channels,
            1, 1, 1
        )

        self.weight = torch.nn.Parameter(
            randn_t / np.sqrt(self.out_channels * self.in_channels),
            requires_grad=True
        )


        # this layer should have `out_channels x in_channels` different learnable filters, each of shape `4 x kernel_size x kernel_size`
        #randn_t = torch.randn(self.out_channels, self.in_channels, 4, self.kernel_size, self.kernel_size)
        #self.weight = torch.nn.Parameter(randn_t/np.sqrt(self.out_channels * self.in_channels), requires_grad=True)

        # bias is shared over the 4 rotations
        # it has `out_channels` learnable parameters, one for each independent output
        self.bias = torch.nn.Parameter(torch.zeros(self.out_channels), requires_grad=True)

    def build_filter(self):

        # now we build the bigger filter of shape `out_channels x 4 x in_channels x 4 x kernel_size x kernel_size` by rotating 4 times
        # it should contain the learnable filter rotated `r` times
        _filter = torch.stack([rotate(self.weight, r).roll(r, dims=-3) for r in range(4)], dim=1)  # stack concateantes along a new dimension dim

        # now build the `_bias[:, i]` should contain a copy of the learnable bias for each `i=0,1,2,3`
        _bias = torch.stack([self.bias for r in range(4)], dim=1)

        return _filter, _bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        _filter, _bias = self.build_filter()

        assert _bias.shape == (self.out_channels, 4)
        assert _filter.shape == (self.out_channels, 4, self.in_channels, 4, self.kernel_size, self.kernel_size)

        # to be able to use torch.conv2d, we need to reshape the filter and bias to stack together all filters
        _filter = _filter.reshape(self.out_channels * 4, self.in_channels * 4, self.kernel_size, self.kernel_size)
        _bias = _bias.reshape(self.out_channels * 4)

        # this time, also the input has shape `batch_size x in_channels x 4 x W x H`
        # so we need to reshape it to `batch_size x in_channels*4 x W x H` to be able to use torch.conv2d
        x = x.view(x.shape[0], self.in_channels*4, x.shape[-2], x.shape[-1])

        out = torch.conv2d(x, _filter,
                        stride=self.stride,
                        padding=self.padding,
                        dilation=self.dilation,
                        bias=_bias)

        # `out` has now shape `batch_size x out_channels*4 x W x H`
        # we need to reshape it to `batch_size x out_channels x 4 x W x H` to have the shape we expect
        return out.view(-1, self.out_channels, 4, out.shape[-2], out.shape[-1])

layer2 = GroupConv2d(in_channels=in_channels, out_channels=out_channels, kernel_size = 5, padding=2)
layer2.eval()

filters2, _ = layer2.build_filter()

print(filters2.shape)

print(filters2[0, 1, 0, 1].shape)

#x = torch.randn(5, 1, 33, 33)
psi_x = layer2(layer(x))
psi_gx = layer2(layer(gx))

print(x.shape)
print(layer(x).shape)
print(psi_x.shape)

fig, axes = plt.subplots(4, 4, sharex=True, sharey=True, squeeze=True, figsize=(4, 4))
for i in range(4):
    for j in range(4):
        axes[i, j].imshow(filters2[0, i, 0, j].detach().numpy())
fig.suptitle('filters')
plt.show()

fig, axes = plt.subplots(1, 4, sharex=True, sharey=True, squeeze=True, figsize=(16, 4))
for i in range(4):
  axes[i].imshow(rotate(psi_x[0, 0, i], 1).detach().numpy())
plt.suptitle('$g.\\psi(x)$')
plt.show()

fig, axes = plt.subplots(1, 4, sharex=True, sharey=True, squeeze=True, figsize=(16, 4))
for i in range(4):
  axes[i].imshow(psi_gx[0, 0, i].detach().numpy())
fig.suptitle('$\\psi(g.x)$')
plt.show()
