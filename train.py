import argparse
import os
import site
import sys
import time

# Force imports to resolve from installed packages, not the repo source tree.
REPO_ROOT = "/home/ubuntu/projects/flash_depthwise_convolutions"
repo_root_abs = os.path.abspath(REPO_ROOT)
cleaned = []
for p in sys.path:
    candidate = os.getcwd() if p == "" else p
    try:
        candidate_abs = os.path.abspath(candidate)
    except Exception:
        candidate_abs = candidate
    if candidate_abs == repo_root_abs:
        continue
    cleaned.append(p)
sys.path = cleaned

# Keep site-packages discoverable near the front after path cleanup.
for p in reversed(site.getsitepackages()):
    if p not in sys.path:
        sys.path.insert(0, p)


import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
from tqdm import tqdm

from flash_depthwise.modules import DepthwiseConv1d

# torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True
torch._dynamo.config.cache_size_limit = 64


def argument_parser():
    parser = argparse.ArgumentParser(description="Train a simple model on CIFAR-10")
    parser.add_argument(
        "--epochs", type=int, default=5, help="Number of epochs to train"
    )
    parser.add_argument(
        "--batch_size", type=int, default=64, help="Batch size for training"
    )
    parser.add_argument(
        "--hidden_size", type=int, default=128, help="Hidden size for the model"
    )
    parser.add_argument(
        "--num_layers", type=int, default=10, help="Number of layers in the model"
    )
    parser.add_argument(
        "--kernel_size", type=int, default=9, help="Kernel size for convolution layers"
    )
    parser.add_argument("--use_fast_layer", action="store_true")
    parser.add_argument("--fused", action="store_true")
    return parser


class NormalLayer(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, kernel_size=3, **kwargs):
        super(NormalLayer, self).__init__()
        # Normalize the block's input so conv1's output (both conv2's input and the
        # residual) stays near unit scale, keeping the large-fan-in dense convs below.
        self.in_norm = nn.BatchNorm2d(input_size)
        self.conv1 = nn.Conv2d(
            input_size, hidden_size, kernel_size=kernel_size, stride=1, padding="same"
        )
        self.act = nn.ReLU()
        # Normalize conv1's output so conv2's input stays bounded too.
        self.norm1 = nn.BatchNorm2d(hidden_size)
        self.conv2 = nn.Conv2d(
            hidden_size, hidden_size, kernel_size=kernel_size, stride=1, padding="same"
        )
        self.output_conv = nn.Conv2d(
            hidden_size, output_size, kernel_size=kernel_size, stride=1, padding="same"
        )
        self.norm2 = nn.BatchNorm2d(hidden_size)

    def forward(self, x):
        out = self.in_norm(x)
        out = self.conv1(out)
        out = self.norm1(out)
        out = self.act(out)
        out = self.conv2(out) + out
        out = self.norm2(out)
        out = self.act(out)
        out = self.output_conv(out)
        return out


class FastLayer(nn.Module):
    def __init__(
        self, input_size, hidden_size, output_size, kernel_size=3, fused=False
    ):
        super(FastLayer, self).__init__()
        # Normalize the block's input so conv1's output (both the fused op's input and
        # the residual) stays near unit scale, keeping the large-fan-in conv1 bounded.
        self.in_norm = nn.BatchNorm2d(input_size)
        self.conv1 = nn.Conv2d(
            input_size, hidden_size, kernel_size=kernel_size, stride=1, padding="same"
        )
        self.act = nn.ReLU()
        # Normalize conv1's output so the fused op's input stays bounded too.
        self.norm1 = nn.BatchNorm2d(hidden_size)
        if fused:
            self.conv2 = DepthwiseConv1d(hidden_size, kernel_size, fused=True)
        else:
            self.conv2 = nn.Sequential(
                DepthwiseConv1d(hidden_size, kernel_size, axis=0),
                DepthwiseConv1d(hidden_size, kernel_size, axis=1),
            )
        # self.output_conv = nn.Conv2d(
        #     hidden_size, output_size, kernel_size=kernel_size, stride=1, padding="same"
        # )
        if fused:
            self.output_conv = DepthwiseConv1d(hidden_size, kernel_size, fused=True)
        else:
            self.output_conv = nn.Sequential(
                DepthwiseConv1d(hidden_size, kernel_size, axis=0),
                DepthwiseConv1d(hidden_size, kernel_size, axis=1),
            )
        self.output_projection = nn.Conv2d(hidden_size, output_size, kernel_size=1)
        self.norm2 = nn.BatchNorm2d(hidden_size)

    def forward(self, x):
        out = self.in_norm(x)
        out = self.conv1(out)
        out = self.norm1(out)
        out = self.act(out)
        # Fused kernel expects NHWC logical dims [N, D, H, C], not NCHW.
        out = out.permute(0, 2, 3, 1).contiguous()
        out = self.conv2(out) + out
        out = out.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        out = self.norm2(out)
        out = self.act(out)
        out = out.permute(0, 2, 3, 1).contiguous()  # free, already contiguous
        out = self.output_conv(out)
        out = out.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )  # free, already contiguous
        out = self.output_projection(out)
        return out


class SimpleModel(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        num_layers,
        kernel_size=3,
        use_fast_layer=False,
        fused=False,
    ):
        super(SimpleModel, self).__init__()
        if use_fast_layer:
            self.layer = FastLayer
        else:
            self.layer = NormalLayer

        self.layers = nn.ModuleList(
            [
                self.layer(
                    input_size if i == 0 else hidden_size,
                    hidden_size,
                    output_size if i == num_layers - 1 else hidden_size,
                    kernel_size=kernel_size,
                    fused=fused,
                )
                for i in range(num_layers)
            ]
        )
        self.out_layer = nn.Linear(output_size, 10)

        self.__init_weights()

    def __init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    m.bias = nn.Parameter(torch.zeros_like(m.bias))

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer(out)
        out = self.out_layer(out.mean(dim=[2, 3]))  # Global average pooling on H,W
        return out


def train_model(model, dataloader, optimizer, criterion, epochs, device, dtype):
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Training model with {params / 1e6:.2f}M parameters on {device} with dtype {dtype}"
    )

    # warmup model
    for i in range(5):
        # zero_grad every iter so None->Tensor grad transition doesn't reshape the captured backward graph
        optimizer.zero_grad()
        tmp = torch.randn(64, 3, 32, 32, device=device, dtype=dtype)
        model(tmp).sum().backward()

    start_time = time.time()
    for epoch in range(epochs):
        epoch_loss = 0.0
        pbar = tqdm(
            enumerate(dataloader),
            total=len(dataloader),
            desc=f"Epoch {epoch + 1}/{epochs}",
            unit="it",
            dynamic_ncols=True,
        )
        for i, (images, labels) in pbar:
            optimizer.zero_grad()
            images = images.to(device=device, dtype=dtype, non_blocking=True)
            images = images.contiguous(memory_format=torch.channels_last)
            labels = labels.to(device=device)
            outputs = model(images)  # shape: [batch_size, 10]
            loss = criterion(outputs.float(), labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{epoch_loss / (i + 1):.4f}")

        epoch_loss /= len(dataloader)
        pbar.set_postfix(loss=f"{epoch_loss:.4f}")
        print(f"Epoch [{epoch + 1}/{epochs}] avg loss: {epoch_loss:.4f}")
        print(10 * "-")
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    input_size = 3
    output_size = 10
    args = argument_parser().parse_args()
    dtype = torch.float16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = CIFAR10(root="./data", train=True, transform=ToTensor())
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=4,
        drop_last=True,
    )

    model = (
        SimpleModel(
            input_size,
            args.hidden_size,
            output_size,
            args.num_layers,
            kernel_size=args.kernel_size,
            use_fast_layer=args.use_fast_layer,
            fused=args.fused,
        )
        .to(device)
        .to(dtype)
        .to(memory_format=torch.channels_last)
    )
    model = torch.compile(model, mode="max-autotune", fullgraph=True)

    optimizer = optim.Adam(
        model.parameters(), lr=0.001, eps=1e-04
    )  # eps should be 1e-08 in float32
    criterion = nn.CrossEntropyLoss()

    print(f"Training {'Normal' if not args.use_fast_layer else 'Fast'} Model")
    train_model(model, dataloader, optimizer, criterion, args.epochs, device, dtype)
