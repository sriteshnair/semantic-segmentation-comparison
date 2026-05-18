# import the necessary packages
from . import config
from torch.nn import ConvTranspose2d
from torch.nn import Conv2d
from torch.nn import MaxPool2d
from torch.nn import Module
from torch.nn import ModuleList
from torch.nn import ReLU
import torch

        
class Block(Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 1. Convolution: Changes channels from 'in' to 'out'. 
        #    padding=1 ensures Width/Height stay the same.
        self.conv1 = Conv2d(in_channels, out_channels, 3, padding=1)
        # 2. Activation: Adds non-linearity (helps learn complex patterns)
        self.relu = ReLU()
        # 3. Convolution: Refines the features, keeping channels constant.
        self.conv2 = Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, x):
        # Input shape:  (Batch_Size, in_channels, Height, Width)
        # Output shape: (Batch_Size, out_channels, Height, Width)
        return self.conv2(self.relu(self.conv1(x)))


class SimpleConv(Module):
    def __init__(self, enc_channels=(3, 16, 32, 64),
                 dec_channels=(64, 32, 16, 1)):
        super().__init__()

        # --- ENCODER SETUP ---
        # enc_channels defines the steps: 3 -> 16 -> 32 -> 64
        # We create 3 Blocks:
        # 1. Block(3, 16)
        # 2. Block(16, 32)
        # 3. Block(32, 64)
        self.enc_blocks = ModuleList([Block(enc_channels[i], enc_channels[i+1])
                                     for i in range(len(enc_channels) - 1)])

        # --- DECODER SETUP ---
        # dec_channels defines the steps: 64 -> 32 -> 16 -> 1
        self.channels = dec_channels
        # We create 3 Blocks:
        # 1. Block(64, 32)
        # 2. Block(32, 16)
        # 3. Block(16, 1)
        self.dec_blocks = ModuleList(
            [Block(dec_channels[i], dec_channels[i + 1])
             for i in range(len(dec_channels) - 1)])
    
    def forward(self, x):
        # ---------------- INPUT ----------------
        # x shape: (N, 3, 128, 128) -> Standard RGB images
        
        # ---------------- ENCODER LOOP ----------------
        # Loop passes:
        # i=0: Input (N, 3, 128, 128)  -> Block(3->16)  -> Output (N, 16, 128, 128)
        # i=1: Input (N, 16, 128, 128) -> Block(16->32) -> Output (N, 32, 128, 128)
        # i=2: Input (N, 32, 128, 128) -> Block(32->64) -> Output (N, 64, 128, 128)
        for block in self.enc_blocks:
            x = block(x) 
            # Note: No pooling here, so H and W stay 128x128.

        # At this point, x shape is (N, 64, 128, 128)
        # This is the "Latent Space" or bottleneck, but it's very large spatially.

        # ---------------- DECODER LOOP ----------------
        # Loop passes:
        # i=0: Input (N, 64, 128, 128) -> Block(64->32) -> Output (N, 32, 128, 128)
        # i=1: Input (N, 32, 128, 128) -> Block(32->16) -> Output (N, 16, 128, 128)
        # i=2: Input (N, 16, 128, 128) -> Block(16->1)  -> Output (N, 1, 128, 128)
        for i in range(len(self.channels) - 1):
            x = self.dec_blocks[i](x)
            
        # ---------------- OUTPUT ----------------
        # Final x shape: (N, 1, 128, 128)
        # This tensor contains raw scores (logits) for every pixel.
        return x

class HourGlass(Module):
    def __init__(self, enc_channels=(3, 16, 32, 64),
                 dec_channels=(64, 32, 16, 8)):
        super().__init__()

        # --- ENCODER INITIALIZATION ---
        # We create a list of blocks that increase channel depth.
        # enc_channels indices: 0->3, 1->16, 2->32, 3->64
        # Created Blocks:
        #   i=0: Block(3, 16)   (The first yellow box in schema)
        #   i=1: Block(16, 32)  (The second yellow box)
        #   i=2: Block(32, 64)  (The third yellow box)
        self.enc_blocks = ModuleList([Block(enc_channels[i], enc_channels[i+1])
                                     for i in range(len(enc_channels) - 1)])

        # Pooling Layer: This reduces image size by half (H/2, W/2)
        # Used after every encoder block.
        self.pool = MaxPool2d(kernel_size=2, stride=2)

        # --- DECODER INITIALIZATION ---
        # We create a list of blocks that decrease channel depth.
        # dec_channels indices: 0->64, 1->32, 2->16, 3->8
        # Created Blocks:
        #   i=0: Block(64, 32) (The fourth yellow box)
        #   i=1: Block(32, 16) (The fifth yellow box)
        #   i=2: Block(16, 8)  (The sixth yellow box)
        self.channels = dec_channels
        self.dec_blocks = ModuleList(
            [Block(dec_channels[i], dec_channels[i + 1])
             for i in range(len(dec_channels) - 1)])

        # Upsampling Layers: This doubles image size (H*2, W*2)
        # We need one upconv before every decoder block.
        #   i=0: ConvTranspose(64 -> 64)
        #   i=1: ConvTranspose(32 -> 32)
        #   i=2: ConvTranspose(16 -> 16)
        self.upconvs = ModuleList([
            ConvTranspose2d(
                dec_channels[i], 
                dec_channels[i], # Keeps channels same, only changes size
                kernel_size=2,
                stride=2
            )
            for i in range(len(dec_channels) - 1)
        ])
        
        # Final Convolution: Reduces 8 channels -> 1 channel (The mask prediction)
        self.final_conv = Conv2d(dec_channels[-1], 1, kernel_size=1)

    def forward(self, x):
        # INPUT: Batch of Images. Shape: (Batch, 3, 128, 128)
        
        # --- ENCODER LOOP ---
        # Goal: Extract features, reduce size (Downsampling)
        
        # Loop 1 (i=0):
        #   Input: (N, 3, 128, 128)
        #   Block: Apply Conv+ReLU. Output: (N, 16, 128, 128)
        #   Pool:  Halve size.      Output: (N, 16, 64, 64)
        
        # Loop 2 (i=1):
        #   Input: (N, 16, 64, 64)
        #   Block: Apply Conv+ReLU. Output: (N, 32, 64, 64)
        #   Pool:  Halve size.      Output: (N, 32, 32, 32)
        
        # Loop 3 (i=2):
        #   Input: (N, 32, 32, 32)
        #   Block: Apply Conv+ReLU. Output: (N, 64, 32, 32)
        #   Pool:  Halve size.      Output: (N, 64, 16, 16)
        
        for block in self.enc_blocks:
            x = block(x)
            x = self.pool(x)

        # CURRENT STATE: "Latent Space" / Bottleneck
        # Shape is (N, 64, 16, 16). 
        # We have very deep features (64 channels) but low resolution (16x16).

        # --- DECODER LOOP ---
        # Goal: Reconstruct the image details, increase size (Upsampling)
        
        for i in range(len(self.channels) - 1):
            # Loop 1 (i=0):
            #   Input: (N, 64, 16, 16)
            #   Upconv: Double size.    Output: (N, 64, 32, 32)
            #   Block:  Reduce chans.   Output: (N, 32, 32, 32)
            
            # Loop 2 (i=1):
            #   Input: (N, 32, 32, 32)
            #   Upconv: Double size.    Output: (N, 32, 64, 64)
            #   Block:  Reduce chans.   Output: (N, 16, 64, 64)
            
            # Loop 3 (i=2):
            #   Input: (N, 16, 64, 64)
            #   Upconv: Double size.    Output: (N, 16, 128, 128)
            #   Block:  Reduce chans.   Output: (N, 8, 128, 128)
            
            x = self.upconvs[i](x)
            x = self.dec_blocks[i](x)
            
        # --- FINAL OUTPUT ---
        # Input: (N, 8, 128, 128)
        # Final Conv: Collapses 8 channels to 1.
        # Output: (N, 1, 128, 128)
        x = self.final_conv(x)
        
        return x

class UNet(Module):
    def __init__(self,
                 enc_channels=(3, 16, 32, 64),
                 dec_channels=(64, 32, 16, 8)):
        super().__init__()

        # ---------------- ENCODER SETUP ----------------
        # We create a list of blocks to downsample the image.
        # enc_channels: (3 -> 16 -> 32 -> 64)
        # 
        # Layer 0: Block(3, 16)   -> Output shape (N, 16, H, W)
        # Layer 1: Block(16, 32)  -> Output shape (N, 32, H/2, W/2)
        # Layer 2: Block(32, 64)  -> Output shape (N, 64, H/4, W/4)
        self.enc_blocks = ModuleList([
            Block(enc_channels[i], enc_channels[i + 1])
            for i in range(len(enc_channels) - 1)
        ])

        # Pooling: Halves the height and width (H -> H/2)
        self.pool = MaxPool2d(kernel_size=2, stride=2)

        # ---------------- DECODER SETUP ----------------
        # The decoder needs to do two things:
        # 1. Upsample (increase size)
        # 2. Concatenate with Skip Connections (combine features)

        # A. Upsampling Layers (Transposed Convolution)
        # These layers double the spatial dimensions (H -> 2H)
        self.upconvs = ModuleList([
            ConvTranspose2d(
                dec_channels[i],    # Input channels (e.g., 64)
                dec_channels[i],    # Output channels (e.g., 64)
                kernel_size=2,
                stride=2            # Stride 2 doubles the size
            )
            for i in range(len(dec_channels) - 1)
        ])
        
        # B. Decoder Blocks (Convolution + ReLU)
        # These blocks process the concatenated input.
        # Important: The input channel size is the sum of:
        #    1. The upsampled features (dec_channels[i])
        #    2. The skip connection features from the encoder (enc_channels[-(i+1)])
        
        # Calculation for Block 0:
        #    Input: 64 (upconv) + 64 (skip from encoder layer 2) = 128 channels
        #    Output: 32 channels
        
        self.dec_blocks = ModuleList([
            Block(
                # in_channels = Decoder Channels + Encoder Channels (Skip)
                dec_channels[i] + enc_channels[-(i+1)], 
                dec_channels[i + 1]
            )
            for i in range(len(dec_channels) - 1)
        ])

        # Final Convolution: Reduces 8 channels -> 1 channel (The Mask)
        self.final_conv = Conv2d(dec_channels[-1], 1, kernel_size=1)

    def forward(self, x):
        # INPUT: Batch of Images. Shape: (Batch_Size, 3, 128, 128)
        
        # List to store features before pooling (for Skip Connections)
        skip_connections = []

        # ---------------- ENCODER PATH ----------------
        for block in self.enc_blocks:
            # 1. Apply Convolution Block
            x = block(x)
            
            # 2. STORE the output for the skip connection later
            #    Shapes stored:
            #    i=0: (N, 16, 128, 128)
            #    i=1: (N, 32, 64, 64)
            #    i=2: (N, 64, 32, 32)
            skip_connections.append(x)
            
            # 3. Apply Pooling (Reduce size by half)
            x = self.pool(x)
        
        # At this point, x is in the bottleneck.
        # Shape: (N, 64, 16, 16)

        # ---------------- REVERSE SKIP LIST ----------------
        # We need the deepest connections first (Layer 2, then 1, then 0)
        # Original: [Layer0_16ch, Layer1_32ch, Layer2_64ch]
        # Reversed: [Layer2_64ch, Layer1_32ch, Layer0_16ch]
        skip_connections = skip_connections[::-1]

        # ---------------- DECODER PATH ----------------
        for i in range(len(self.upconvs)):
            
            # 1. Upsample (Double the size)
            #    i=0: (N, 64, 16, 16) -> (N, 64, 32, 32)
            x = self.upconvs[i](x)

            # 2. Get the matching skip connection
            #    i=0: We grab skip_connections[0], which is Layer 2 (N, 64, 32, 32)
            skip = skip_connections[i]

            # 3. Concatenate (Stack them along channel dimension)
            #    Upconv (64) + Skip (64) = 128 channels
            #    Shape becomes: (N, 128, 32, 32)
            x = torch.cat((skip, x), dim=1)

            # 4. Apply Decoder Block
            #    i=0: Block(128 -> 32)
            #    Output Shape: (N, 32, 32, 32)
            x = self.dec_blocks[i](x)
            
        # ---------------- FINAL OUTPUT ----------------
        # Input to final layer: (N, 8, 128, 128)
        # Apply 1x1 Convolution to get 1 channel
        x = self.final_conv(x)
        
        # Final Output Shape: (N, 1, 128, 128) -> Logits for mask
        return x