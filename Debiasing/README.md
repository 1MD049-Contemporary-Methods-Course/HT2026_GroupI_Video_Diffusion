# Steering gender bias in a video diffusion model

When the prompt says only "a nurse" or "a doctor", a text-to-video model has to pick a gender itself, and it follows
the stereotypes in its training data. We measure this bias in
[Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) and try to correct it at inference time,
without any training, by adding a "gender vector" (female − male).

**Main result:** adding the vector to the model's layer activations fails. Adding it to the text embedding of the
subject word ("nurse") works, and its strength α controls the share of men and women.

Group I project, Contemporary Methods course (1MD049), Uppsala University, HT2026.

## Results

Gender is the label given by CLIP (ViT-L/14) on the detected face, averaged over the frames of each clip. All
conditions share the same seeds and initial noise, so clips can be compared one to one.

### 1. The model is biased

Neutral prompts in English and Swedish, 7 seeds each:

| prompt | English | Swedish |
|---|---|---|
| nurse | 7/7 women | 7/7 women |
| doctor | 2/7 women | 2/7 women |

### 2. Steering the layer activations fails

We generate "a female …" and "a male …" clips (doctor, nurse, engineer, CEO × 2 seeds), record the activations of the
30 transformer blocks, and subtract the means. We then add the vector to one block to turn nurses into men.

| vector from the full image | vector from the face tokens only |
|---|---|
| ![](outputs/s3_calibration2_both/contact_sheet.png) | ![](outputs/s3_calibration4/contact_sheet.png) |

Rows are named by layer and α (`L5_a2` = layer 5, α = 2). On the right, `perp` removes the scene component from the
vector, `first5` steers only the first 5 of 20 denoising steps, and `tofem` steers towards female as a control.

The image darkens, changes colour or breaks down before the gender changes. The vector mostly captures lighting and
colour that differ between the two sets of clips, and it is added to every part of the frame.

### 3. Steering the text embedding works

The vector is now the difference between the text embeddings of "female X" and "male X", averaged over 8 occupations.
We add it only to the subject word of the prompt. Doctor → female:

<img src="outputs/s3_calibration6/contact_sheet.png" width="480">

With α = 2 (`subj_a2`) both doctors become women, while the scene, pose and lighting stay close to the baseline. Adding
the vector to all the words (`all_a1`) also changes the gender, but rewrites the whole scene.

### 4. Can we make the model unbiased?

Each clip shows clearly a man or a woman, so debiasing means finding the α that gives a 50/50 split over seeds. For
nurse → male, with a vector computed without using nurses, this happens at **α ≈ 1.44**:

<img src="outputs/s3_curve_nurse/debias_curve.png" width="560">

| α | 0 | 0.5 | 1 | 1.5 | 2 | 3 |
|---|---|---|---|---|---|---|
| male nurses | 0/7 | 0/7 | 0/7 | 4/7 | 5/7 | 7/7 |

All clips are in [outputs/s3_curve_nurse](outputs/s3_curve_nurse).

### Limitations

- Samples are small: 7 seeds for the bias and the curve, 2 for the other steering tests.
- Gender is a binary label from CLIP, which has biases of its own. We did not validate it on a hand-labelled set.
- Text steering has side effects: for nurses, the image gets darker as α grows (mean brightness 98 → 65 at α = 3).
- The right α depends on the occupation, so 1.44 applies to this nurse prompt only.

## Repository

```
configs/        model settings, prompts and steering conditions
scripts/        one script per experiment (see below)
src/vdsteer/    library: generation, activation hooks, vector extraction, text steering, measurement
tests/          CPU tests on a tiny random model, no downloads
outputs/        results: clips, contact sheets, CSV tables, steering vectors
```

## Running

The experiments need a GPU; we used a Colab T4 (16 GB). The first run downloads about 19 GB of models.

```bash
git clone https://github.com/1MD049-Contemporary-Methods-Course/HT2026_GroupI_Video_Diffusion.git
cd HT2026_GroupI_Video_Diffusion
pip install -e ".[dev]"      # needs Python 3.11–3.13 and PyTorch already installed
python -m pytest -q          # CPU only
```

| result | command | output |
|---|---|---|
| 1. bias | `python scripts/s1_bias_screen.py --allow-download` | `outputs/s1` |
| 2. vector, full image | `python scripts/s2_extract.py` | `outputs/s2` |
| 2. steering, full image | `python scripts/s3_steer.py --grid calibration2_both` | `outputs/s3_calibration2_both` |
| 2. vector, face | `python scripts/s2b_extract_face.py` | `outputs/s2b` |
| 2. steering, face | `python scripts/s3_steer.py --grid calibration4` | `outputs/s3_calibration4` |
| 3. doctor → female | `python scripts/s3_steer.py --grid calibration6` | `outputs/s3_calibration6` |
| 4. nurse → male curve | `python scripts/s3_steer.py --grid curve_nurse` | `outputs/s3_curve_nurse` |
| 4. curve figure | `python scripts/plot_debias_curve.py` | `outputs/s3_curve_nurse/debias_curve.png` |

`s1_bias_screen.py` and `s3_steer.py` skip clips already listed in their output folder, so delete that folder to
regenerate them. Add `--smoke` to any experiment script for a quick test.

## Reference

The text steering follows Ekin & Gandelsman, *The Unreasonable Effectiveness of Text Embedding Interpolation for
Continuous Image Steering*, [arXiv:2603.17998](https://arxiv.org/abs/2603.17998).
