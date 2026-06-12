package com.neglectdetection.model;

import java.awt.Rectangle;

/**
 * Represents a single detected object in a video frame.
 * Maps to YOLO detection output converted from Python dict format.
 */
public class DetectedObject {

    public enum ObjectClass {
        PERSON, BACKPACK, HANDBAG, SUITCASE, BAG, UNKNOWN;

        public static ObjectClass fromLabel(String label) {
            if (label == null) return UNKNOWN;
            switch (label.toLowerCase()) {
                case "person":   return PERSON;
                case "backpack": return BACKPACK;
                case "handbag":  return HANDBAG;
                case "suitcase": return SUITCASE;
                case "bag":      return BAG;
                default:         return UNKNOWN;
            }
        }

        public boolean isBag() {
            return this == BACKPACK || this == HANDBAG || this == SUITCASE || this == BAG;
        }
    }

    private final int trackId;
    private final Rectangle bbox;     // x, y, width, height in pixels
    private final ObjectClass cls;
    private final float confidence;
    private final long frameTimestamp; // System.currentTimeMillis()

    public DetectedObject(int trackId, Rectangle bbox, ObjectClass cls,
                          float confidence, long frameTimestamp) {
        this.trackId       = trackId;
        this.bbox          = bbox;
        this.cls           = cls;
        this.confidence    = confidence;
        this.frameTimestamp = frameTimestamp;
    }

    /** Centre point of the bounding box (pixels). */
    public int[] center() {
        return new int[] {
            bbox.x + bbox.width  / 2,
            bbox.y + bbox.height / 2
        };
    }

    public int getTrackId()        { return trackId; }
    public Rectangle getBbox()     { return bbox; }
    public ObjectClass getCls()    { return cls; }
    public float getConfidence()   { return confidence; }
    public long getFrameTimestamp(){ return frameTimestamp; }

    @Override
    public String toString() {
        return String.format("DetectedObject[id=%d, cls=%s, conf=%.2f, bbox=%s]",
                trackId, cls, confidence, bbox);
    }
}
