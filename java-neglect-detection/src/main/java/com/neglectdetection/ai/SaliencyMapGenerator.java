package com.neglectdetection.ai;

import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;

import java.awt.Rectangle;

/**
 * SaliencyMapGenerator - Java translation of explainable_ai/saliency.py
 *
 * Generates visual-attention / saliency overlays for Explainable AI (XAI).
 *
 * Methods available:
 *  - gradient  : Sobel edge-magnitude (approximates gradient saliency)
 *  - attention  : Gaussian-weighted centre-bias (simulates soft attention)
 *  - heatmap    : Colour-mapped overlay fused onto the original frame
 *
 * Uses only OpenCV — no deep learning framework required for XAI.
 */
public class SaliencyMapGenerator {

    public enum Method { GRADIENT, ATTENTION, SIMPLE }

    /**
     * Generate a saliency heatmap overlay for a given bounding box ROI.
     *
     * @param frame Full BGR frame (OpenCV Mat)
     * @param bbox  Detection bounding box (pixels)
     * @param method Saliency method
     * @return Full-frame Mat with heatmap blended into the ROI region
     */
    public Mat generateSaliencyOverlay(Mat frame, Rectangle bbox, Method method) {
        Mat result = frame.clone();

        // Clamp bbox to frame bounds
        int x1 = Math.max(0, bbox.x);
        int y1 = Math.max(0, bbox.y);
        int x2 = Math.min(frame.cols(), bbox.x + bbox.width);
        int y2 = Math.min(frame.rows(), bbox.y + bbox.height);
        if (x2 <= x1 || y2 <= y1) return result;

        Rect roiRect = new Rect(x1, y1, x2 - x1, y2 - y1);
        Mat roi = new Mat(frame, roiRect);

        Mat saliency = switch (method) {
            case GRADIENT  -> gradientSaliency(roi);
            case ATTENTION -> attentionSaliency(roi);
            default        -> simpleSaliency(roi);
        };

        // Apply jet colourmap
        Mat coloured = new Mat();
        Core.normalize(saliency, saliency, 0, 255, Core.NORM_MINMAX);
        saliency.convertTo(saliency, CvType.CV_8U);
        Imgproc.applyColorMap(saliency, coloured, Imgproc.COLORMAP_JET);

        // Blend with original ROI (alpha = 0.4)
        Mat roiDst = new Mat(result, roiRect);
        Core.addWeighted(coloured, 0.4, roi, 0.6, 0, roiDst);

        return result;
    }

    // -----------------------------------------------------------------------
    // Gradient saliency — Sobel magnitude (mirrors _gradient_saliency)
    // -----------------------------------------------------------------------
    private Mat gradientSaliency(Mat roi) {
        Mat gray = new Mat();
        Imgproc.cvtColor(roi, gray, Imgproc.COLOR_BGR2GRAY);

        Mat gx = new Mat(), gy = new Mat();
        Imgproc.Sobel(gray, gx, CvType.CV_64F, 1, 0, 3);
        Imgproc.Sobel(gray, gy, CvType.CV_64F, 0, 1, 3);

        Mat magnitude = new Mat();
        Core.magnitude(gx, gy, magnitude);
        Imgproc.GaussianBlur(magnitude, magnitude, new Size(5, 5), 0);
        return magnitude;
    }

    // -----------------------------------------------------------------------
    // Attention saliency — Gaussian centre-bias (mirrors _attention_saliency)
    // -----------------------------------------------------------------------
    private Mat attentionSaliency(Mat roi) {
        int h = roi.rows(), w = roi.cols();
        Mat gray = new Mat();
        Imgproc.cvtColor(roi, gray, Imgproc.COLOR_BGR2GRAY);
        gray.convertTo(gray, CvType.CV_64F);

        // Build Gaussian weight mask centred on ROI
        Mat mask = buildGaussianMask(h, w);

        Mat result = new Mat();
        Core.multiply(gray, mask, result);
        Imgproc.GaussianBlur(result, result, new Size(5, 5), 0);
        return result;
    }

    // -----------------------------------------------------------------------
    // Simple saliency — normalised grayscale (mirrors _simple_saliency)
    // -----------------------------------------------------------------------
    private Mat simpleSaliency(Mat roi) {
        Mat gray = new Mat();
        Imgproc.cvtColor(roi, gray, Imgproc.COLOR_BGR2GRAY);
        gray.convertTo(gray, CvType.CV_64F);
        Imgproc.GaussianBlur(gray, gray, new Size(11, 11), 0);
        return gray;
    }

    private Mat buildGaussianMask(int h, int w) {
        Mat mask = new Mat(h, w, CvType.CV_64F);
        double cx = w / 2.0, cy = h / 2.0;
        double sx = w / 3.0, sy = h / 3.0;
        for (int r = 0; r < h; r++) {
            for (int c = 0; c < w; c++) {
                double val = Math.exp(-0.5 * (Math.pow((c - cx) / sx, 2)
                                            + Math.pow((r - cy) / sy, 2)));
                mask.put(r, c, val);
            }
        }
        return mask;
    }

    /**
     * Draw distance timeline annotation directly on frame.
     * (Mirrors the distance timeline visualisation in saliency.py)
     */
    public void drawDistanceAnnotation(Mat frame, int bagId,
                                       double distPx, double threshPx,
                                       double neglectSec, int x, int y) {
        String label = String.format("Bag#%d | dist:%.0fpx | %.1fs", bagId, distPx, neglectSec);
        Scalar colour = neglectSec > 0 ? new Scalar(0, 0, 255) : new Scalar(0, 255, 0);
        Imgproc.putText(frame, label, new Point(x, y),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1);
        // Threshold bar
        int barLen = 100;
        double ratio = Math.min(distPx / threshPx, 1.0);
        Imgproc.rectangle(frame, new Point(x, y + 5), new Point(x + barLen, y + 12),
                new Scalar(80, 80, 80), -1);
        Imgproc.rectangle(frame, new Point(x, y + 5),
                new Point(x + (int)(barLen * ratio), y + 12), colour, -1);
    }
}
