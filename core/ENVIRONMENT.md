# Recorded computational environment

Both environments used CPython 3.12.16 on Windows x64. The primary reanalysis fixes OpenBLAS, MKL and OpenMP thread counts at one. The runner captures its commands' standard output and error in the output folder.

## Numerical summaries

- NumPy 1.26.4
- pandas 2.2.3
- SciPy 1.17.1

These three packages suffice for the numerical analysis and independent aggregate checks. Use requirements-numeric.txt in a Python 3.12 environment. No GPU is required for these stages.

## Graphics

- NumPy 2.3.5
- pandas 3.0.1
- ReportLab 4.4.10
- Pillow 13.0.0

Use requirements-plot.txt in a separate Python 3.12 environment to reproduce the recorded graphics. For convenience one environment with ReportLab, NumPy, pandas and SciPy can run the default checks and plotting. The recorded file hashes refer to the two original environments.

The plotter selects Arial regular and bold on Windows or macOS, then Liberation Sans on Linux. Set PLOT_FONT_REGULAR and PLOT_FONT_BOLD to the paths of two licensed TrueType font files to override these choices. The drawing program embeds fonts in PDF and keeps labels editable in SVG. It supplies no font files.

Recorded TrueType hashes (SHA-256)

    Arial regular  74d696e666f696e93db685a85c94bfbfcc0796dfcf8a2e2e2e2c908a54e82949
    Arial bold     9e77165c7bfb4a5436f1ab683f1592bb2a9826e15aecad8dc9ed278ce03e8882

## Optional preprocessing and motion estimation

- OpenCV 4.11.0, Windows package build 4.11.0.86. DIS uses grayscale frames and the medium preset.
- External detector streams use MediaPipe 0.10.21, video mode, complexity 1, detection and tracking confidence 0.5, and at most two hands for the Hands model.
- PyYAML 6.0.5 for metadata.
- PyTorch 2.5.1+cu121 and the offline CoTracker3 predictor. The recorded run used an NVIDIA GeForce RTX 4050 Laptop GPU. The predictor is from the CoTracker project, version 3.0.0, with an internal 384 by 512 image grid and nominal window 60. The model is evaluated, never trained here.
- The offline checkpoint is scaled_offline.pth. Its SHA-256 digest is 2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834.
- FFmpeg decodes the continuous IPN videos at 30 Hz. Decoding and GPU results can depend on the platform and software build. The numerical test starts after decoding and inference.

## Sampling

The base seed is 20261225. Matched subset controls also use 20261226. Paired resampling draws 5,000 samples at the reported unit, with both methods and image arms sharing indices. The circular translation of flow uses 20 draws and the partial coordinate interventions use 20 permutations. A repeated target is never a new independent participant.
