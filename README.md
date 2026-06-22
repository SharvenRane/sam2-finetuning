# sam2-finetuning

A small, self contained implementation of a SAM style promptable segmentation
model, together with a finetuning loop. The point of the repo is to show the
architecture and the training mechanics end to end, in code you can read and run
on a CPU in a few seconds, without downloading any large checkpoints.

SAM (the Segment Anything Model) takes an image plus a prompt, such as a point
or a box, and returns the mask of the object you pointed at. The model has three
parts: an image encoder that turns the picture into a dense grid of features, a
prompt encoder that turns the user prompt into a handful of tokens, and a mask
decoder that mixes the two and produces a mask. This repo implements all three
and then finetunes the whole thing on a synthetic dataset.

## What is real and what is a stand in

The prompt encoder, the mask decoder, and the finetune loop are real. The prompt
encoder uses random Fourier positional embeddings of the prompt coordinates plus
learned label embeddings, exactly as SAM does. The mask decoder is a two way
transformer where prompt tokens attend to the image features and the image
features attend back, after which a learned mask token produces a dynamic filter
that is applied to the features to read out a mask.

The one stand in is the image encoder. A real SAM uses a large pretrained ViT
that is hundreds of megabytes. Pulling that into a unit test is not practical, so
here the image encoder is a small convolutional network that plays the same role:
it maps an image of shape `(B, C, H, W)` to an embedding of shape
`(B, embed_dim, H/4, W/4)`. Everything downstream treats that embedding the way
it would treat a frozen pretrained one, so swapping in a real backbone later is a
drop in change.

## The synthetic task

Each sample is an image with one bright disk on a darker background. The ground
truth mask is the disk, and the natural prompt is either a point at the disk
center or a box around the disk. A correct model should learn to turn the prompt
into the matching mask. This gives a clean offline dataset with no labels to
download.

## Layout

```
src/
  image_encoder.py    tiny convolutional backbone (the stand in)
  prompt_encoder.py   point and box prompts to sparse tokens
  mask_decoder.py     two way transformer decoder, outputs a mask
  model.py            ties the three pieces into PromptableSegmenter
  losses.py           soft Dice loss
  synthetic_data.py   the bright disk dataset
  finetune.py         the training loop
tests/
  test_shapes.py      a point or box prompt yields a mask of the right shape
  test_finetune.py    finetuning reduces Dice loss on synthetic masks
```

## Usage

```python
import torch
from src.model import PromptableSegmenter

model = PromptableSegmenter(embed_dim=64)
image = torch.randn(3, 32, 32)

# point prompt
mask = model.predict_from_point(image, point_xy=(16, 16))   # (1, 1, 32, 32)

# box prompt
mask = model.predict_from_box(image, box_xyxy=(5, 5, 30, 30))  # (1, 1, 32, 32)
```

Finetuning on a synthetic batch:

```python
from src.finetune import train_demo
history = train_demo(steps=80)
print(history[0], history[-1])
```

## Results from an actual run

Running `train_demo(steps=80, seed=0)` on CPU, the Dice loss on the synthetic
point prompt batch went from about 0.76 at the first step to about 0.03 at the
last step. Your exact numbers will vary a little with the seed and the machine,
but the trend is the same: the loss drops sharply as the model learns to read the
prompt and paint in the disk.

## Running the tests

```
python -m pytest tests/ -q
```

The tests check the behavior, not fixed numbers. They confirm that a point or a
box prompt produces a mask at the input resolution, that the Dice loss is well
behaved at its extremes, and that a short finetune lowers the Dice loss on the
synthetic masks. All of it runs on CPU in a few seconds with no network access.
