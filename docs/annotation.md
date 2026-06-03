# Quick annotation guide

If you don't have pixel-wise masks yet, annotate a small subset (50–200 images) for a demo.

1. Tools
   - Use Labelme (graphical) or CVAT (web-based) for polygon/mask annotation.
   - Export masks as binary PNG (0 for background, 255 for foreground).

2. Naming convention
   - Save images in `Train/images/` and corresponding masks in `Train/masks/` with the same basename: `0001.jpg` and `0001.png`.

3. Tips
   - Start with a small, balanced set that covers common lighting and poses.
   - Keep mask boundaries tight around the object of interest.

4. Quick synthetic mask for demo (not a replacement for real labels)
   - If you need demo assets immediately, create simplistic masks by thresholding in an image editor for high-contrast photos. This is only for visualization and will not produce production-quality models.

5. After annotation
   - Run `python train_segmentation.py --data_dir Train --quick` to validate the pipeline and create sample predicted overlays.
