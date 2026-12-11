# Stage 2 — Classical Curved Lane Detection (Sliding Window & Polynomial Fit)

This stage groups three progressive classical computer vision implementations that overcome the straight-line limitation of Stage 1 using **camera distortion calibration**, **Bird's-Eye View (BEV) perspective transforms**, **multi-channel color/gradient thresholding**, and **2nd-degree polynomial curve fitting** ($x = Ay^2 + By + C$).

| Variant Directory | Color & Gradient Pipeline | Tracking & Smoothing Strategy | Visual Preview |
| :--- | :--- | :--- | :--- |
| [`hls-sobel-interactive/`](hls-sobel-interactive/) | HLS + Sobel X/Magnitude + Interactive Jupyter tuning widgets | Full 9-window sliding histogram search with curvature radius & center offset | ![Sliding Window Preview](hls-sobel-interactive/output_images/output_sample.gif) |
| [`history-search/`](history-search/) | Sobel X + Grayscale white mask + HLS S/H channels | Previous-frame polynomial margin search (faster than full-frame rescanning) | ![History Search Preview](history-search/output_images/advanced_lane_finding.gif) |
| [`ycrcb-queue-smoothed/`](ycrcb-queue-smoothed/) | YCrCb (Y, Cr) + HLS (L, S) shadow-resilient channels | Temporal queue-based moving average smoothing to dampen frame jitter | ![YCrCb Lane Preview](ycrcb-queue-smoothed/output_images/lane.png) |

## Key Engineering Takeaways
- **Strengths**: Explainable geometry, real-world curvature radius & vehicle offset in meters, zero GPU or training data required.
- **Limitations**: Fragile under heavy tree shadows, faded markings, wet asphalt, and unmarked urban roads — motivating the transition to Deep Learning in [Stage 3 (`03-unet-road-segmentation`)](../03-unet-road-segmentation/).
