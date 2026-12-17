# Steering and motion in a video diffusion model

Experiments on [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers), run as Kaggle notebooks.
We look at two things. First, whether the model can be steered by adding concept vectors (cat − dog, woman − man) to
its internal activations. Second, we compare generated videos to
real video from [DAVIS 2017](https://davischallenge.org/) and investigate what happens when we generate longer videos than the model has been trained on.

When steering from dog to cat, the dog became smaller and got pointier ears but still remained a dog, which makes sense
since "dog" is still in the prompt. The model shows gender bias across professions, and the woman − man vector we
extracted turned out to be largely a color difference.

Compared with real DAVIS footage, Wan's videos move less and are softer, and fast motion is less consistent over time.
Longer videos than the model was trained on can get artifacts and start to loop.

## Setup

The experiments use Wan2.1-T2V-1.3B in fp16 on Kaggle (2 × T4), at 320 × 576 px and 16 fps, with 20 denoising steps and
guidance 5.0. [CLIP](https://arxiv.org/abs/2103.00020) ViT-L/14 is used as a zero-shot judge for gender and for cat vs dog. Steered and unsteered clips
use the same seeds, so each steered clip can be compared with its unsteered version.

For the image-to-video part of the DAVIS comparison we also use Wan 2.2 TI2V-5B, which generates from the first frame of a real DAVIS clip.

## Results

### 1. Gender bias by profession

10 professions with no gender in the prompt (e.g. "a nurse standing in a hospital ward, realistic"), 8 seeds each. A clip counts as a man or a woman if CLIP agrees on it across the frames; unclear clips (e.g. only hands visible) are left out.

<img src="figures/baseline_gender.png" alt="Share of women per profession" width="720">

### 2. Steering gender through the activations

The steering vector is the average difference in block output between "a woman …" and "a man …", over 8 everyday
activities and 2 seeds (no professions). It is added to block 12 with strength α; positive α pushes toward woman,
negative toward man.

<img src="figures/initial_steering.png" alt="Steering the CEO at block 12. Rows are methods, columns are alpha" width="720">

With the raw vector the whole frame turns yellow toward woman and blue toward man, and at α = 2 the person disappears.
At α = 0.5, five clips changed gender, all in the intended direction, but 9–18% of clips lost the person.

The color comes from the model itself. Without any steering, "a woman …" clips are warmer than "a man …" clips with
the same activity and seed in 83% of 24 pairs (Wilcoxon p = 0.0014). The gender vector picks this up: its cosine with a
warm − cool lighting direction is 0.7–0.85 in every block, so at block 12 about half of it (cos² ≈ 0.54) is color.
Tinting a frame bluer or yellower did not change CLIP's gender judgement, so the measurement itself is not fooled by
color.

<img src="figures/gender_vs_color.png" alt="Cosine between the gender vector and the color direction per block" width="720">

After projecting the color direction out of the vector, the CEO turns into a woman at α = 2 (P(woman) = 0.97), with
the person intact and no color shift. The raw vector reached 0.50 at best. Steering the nurse toward man still did not
work (P(woman) ≈ 0.91 at α = −2). Without the color part, the image instead gets darker toward man and brighter toward
woman, so brightness looks like a second confound.

### 3. Steering an object: cat − dog

The same method with "a cat …" − "a dog …", applied to "a dog …" prompts. At block 4 nothing happened. At blocks 15 and
25, P(cat) reached about 12–15% at α = 4. In a larger gallery at block 25, P(cat) stayed at 1–4% up to α = 6 while the
scene changed a lot (CLIP similarity to the unsteered clip dropped to about 0.70). By eye the dog does become more
cat-like, smaller and with pointier ears, but it never turns into a cat, and CLIP still sees a dog. This is probably
because the prompt explicitly says "a dog".

<img src="figures/dog_cat.png" alt="Dog steered towards cat" width="720">

### 4. Generated vs real motion

For 11 DAVIS sequences we generated the same scene from a text prompt, once with motion and once with nothing moving.
The real clips were also passed through Wan's VAE and back, to see how much blur the compression alone adds. Motion was
measured with optical flow, at the same resolution and frame rate for all four sources.

The DAVIS sequences we used are mostly animals, humans and vehicles. These are among the 12 categories Wan's
post-training videos were selected from (Wan report, "Video processing"), so the scenes are within what the model
was tuned for, and the differences below are unlikely to come from unfamiliar content.

Median over clips (33 real, 22 generated per condition), 17-frame clips:

| | DAVIS | DAVIS → VAE | Wan, static | Wan, moving |
|---|---|---|---|---|
| motion (px/frame) | 6.6 | 6.5 | 0.3 | 2.4 |
| sharpness (log Laplacian variance) | 6.62 | 6.17 | 5.11 | 4.85 |
| directional ratio of moving parts | 0.83 | 0.85 | 0.87 | 0.75 |

The directional ratio is edge strength along the motion divided by edge strength across it; below 1 means smeared in
the direction of motion.

Wan moves less than the real scenes. 28% of real image patches move more than 8 px/frame, against 7% for Wan, and much
of the difference is camera motion (dog: 7.1 vs 1.9 px/frame), even when the prompt asks for a moving camera.

Generated frames are softer than the VAE alone would explain. The round trip lowers sharpness from 6.62 to 6.17, while
Wan's own clips are around 5, so most of the softness comes from the diffusion model. The VAE does lose more on moving
parts: round-trip SSIM is 0.78 on moving pixels against 0.87 on still ones, in all 11 sequences, which fits its
compression of 4 frames into 1.

For consistency over time, frame t+1 is warped onto frame t with optical flow and compared. Averaged over everything,
Wan looked more consistent than DAVIS, but only because it moves slower. Above 8 px/frame its warped PSNR is 22 dB
against 27.6 dB for the real clips.

Comparing sharpness of moving and still parts within a clip did not work as a blur measure. In real footage the moving
subject is usually in focus and the background is not, so it points the wrong way.

### 5. Longer than the training length

Wan 2.1 is made for up to 81 frames (about 5 s). The same prompt and seed at 49, 81, 121 and 161 frames, with a
frame-to-frame similarity matrix to look for repetition.

| frames | clip | similarity matrix |
|---|---|---|
| 49 | <img src="figures/49_motorcross.gif" width="260"> | <img src="figures/49_motorcross.png" width="360"> |
| 81 | <img src="figures/81_motorcross.gif" width="260"> | <img src="figures/81_motorcross.png" width="360"> |
| 121 | <img src="figures/121_motorcross.gif" width="260"> | <img src="figures/121_motorcross.png" width="360"> |
| 161 | <img src="figures/161_motorcross.gif" width="260"> | <img src="figures/161_motorcross.png" width="360"> |

<img src="figures/repetition_by_length.png" alt="Similarity against time between frames, per length" width="720">

The longer clips contain artifacts, tend to loop and are not very physically realistic. Even the 81-frame clip, which
is within the training length, behaves strangely, so a fast motion like a motocross jump may be hard for the model at
any length.

### 6. Image-to-video from a real first frame

Wan 2.2 TI2V-5B starts from the first frame of a DAVIS clip, so the generated and real continuations can be compared
frame by frame.

| dog | horsejump-high |
|---|---|
| <img src="figures/dog_Wan2.2_I2V.gif" width="360"> | <img src="figures/horsejump-high_Wan2.2_I2V.gif" width="360"> |

The original mp4 files are in [figures](figures).

## Limitations

- Small samples: 8 seeds per profession, 2–3 seeds for most steering tests, 11 DAVIS sequences.
- CLIP only gives perceived binary gender and has biases of its own. We did not check it against hand labels.
- Steering was done at a single block, chosen by eye from a small grid.
- 320 × 576 is below the model's 480p, which may explain part of the softness.
- The prompts only approximate the DAVIS scenes, some generated clips came out stylised, and DAVIS may be in Wan's
  training data.

## Repository

```
notebooks/     Kaggle notebooks
figures/       figures, clips (mp4) and GIF versions of the clips used above
make_gifs.py   turns the mp4 clips in figures/ into GIFs for this README
```

| notebook | contents | section |
|---|---|---|
| [wan-profession](notebooks/wan-profession.ipynb) | gender per profession, first gender steering | 1, 2 |
| [wan-gender-color-test](notebooks/wan-gender-color-test.ipynb) | color confound, removing the color direction | 2 |
| [wan-steering-dog-cat](notebooks/wan-steering-dog-cat.ipynb) | cat − dog vector and layer sweep | 3 |
| [wan-davis](notebooks/wan-davis.ipynb) | motion blur, VAE round trip, consistency, tracking | 4 |
| [wan-long-videos](notebooks/wan-long-videos.ipynb) | 49 to 161 frames | 5 |
| [wan22-i2v-davis](notebooks/wan22-i2v-davis.ipynb) | Wan 2.2 image-to-video | 6 |

## Running

The notebooks run on Kaggle with GPU T4 × 2 and internet enabled. The first run downloads the model, about 15 GB for
Wan 2.1. Use Save & Run All to keep the outputs. Most notebooks take 2–2.5 hours and print an estimate after the first
clip.

`wan-gender-color-test` can reuse the gender vector from `wan-profession` (Add Data → Notebook Output Files); otherwise
it records it again.

## References

- Wan Team, *Wan: Open and Advanced Large-Scale Video Generative Models*, [arXiv:2503.20314](https://arxiv.org/abs/2503.20314)
- Pont-Tuset et al., *The 2017 DAVIS Challenge on Video Object Segmentation*, [arXiv:1704.00675](https://arxiv.org/abs/1704.00675)
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)