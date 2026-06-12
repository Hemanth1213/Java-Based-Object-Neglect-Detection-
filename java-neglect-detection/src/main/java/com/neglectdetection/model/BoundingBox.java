package com.neglectdetection.model;

/**
 * Represents a detected object bounding box in image coordinates.
 * Maps to (x1, y1, x2, y2) format from Python code.
 */
public class BoundingBox {

    public final int x1, y1, x2, y2;
    public final String className;
    public final float confidence;
    public final int trackId;

    public BoundingBox(int x1, int y1, int x2, int y2,
                       String className, float confidence, int trackId) {
        this.x1 = x1;
        this.y1 = y1;
        this.x2 = x2;
        this.y2 = y2;
        this.className = className;
        this.confidence = confidence;
        this.trackId = trackId;
    }

    /** Width of box in pixels */
    public int width()  { return x2 - x1; }

    /** Height of box in pixels */
    public int height() { return y2 - y1; }

    /** Center X coordinate */
    public int centerX() { return (x1 + x2) / 2; }

    /** Center Y coordinate */
    public int centerY() { return (y1 + y2) / 2; }

    /** Area in pixels^2 */
    public int area() { return width() * height(); }

    /**
     * Euclidean distance between the center of this box and another box.
     * Used in neglect_logic.py: _distance() + _center()
     */
    public double distanceTo(BoundingBox other) {
        int dx = this.centerX() - other.centerX();
        int dy = this.centerY() - other.centerY();
        return Math.sqrt(dx * dx + dy * dy);
    }

    /**
     * IoU (Intersection over Union) – used in Hungarian matching for tracking.
     */
    public double iou(BoundingBox other) {
        int interX1 = Math.max(x1, other.x1);
        int interY1 = Math.max(y1, other.y1);
        int interX2 = Math.min(x2, other.x2);
        int interY2 = Math.min(y2, other.y2);

        int interW = Math.max(0, interX2 - interX1);
        int interH = Math.max(0, interY2 - interY1);
        double interArea = interW * interH;

        double unionArea = area() + other.area() - interArea;
        return unionArea == 0 ? 0 : interArea / unionArea;
    }

    public boolean isValid() {
        return x2 > x1 && y2 > y1 && width() > 0 && height() > 0;
    }

    @Override
    public String toString() {
        return String.format("BBox[id=%d cls=%s conf=%.2f (%d,%d,%d,%d)]",
                trackId, className, confidence, x1, y1, x2, y2);
    }
}
