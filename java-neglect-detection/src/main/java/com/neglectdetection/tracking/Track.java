package com.neglectdetection.tracking;

import com.neglectdetection.model.BoundingBox;

/**
 * Track — Java port of deep_sort/track.py
 *
 * Represents a single multi-object track. Manages:
 *  - Kalman filter state (predict/update)
 *  - Track lifecycle: Tentative → Confirmed → Deleted
 *  - Feature (appearance embedding) history
 *  - Detection class label
 */
public class Track {

    public enum State { TENTATIVE, CONFIRMED, DELETED }

    // Track configuration (match Python defaults)
    private static final int MAX_AGE = 30;   // frames before deletion
    private static final int N_INIT  = 3;    // frames before confirmation

    // ── Identity ──────────────────────────────────────────────────────────
    public final int trackId;
    private String detectionClass;
    private float  confidence;

    // ── Kalman filter ─────────────────────────────────────────────────────
    private final KalmanFilter kf;

    // ── Track lifecycle ───────────────────────────────────────────────────
    private State  state;
    private int    hits;          // consecutive detection updates
    private int    timeSinceUpdate; // frames since last detection

    // ── Appearance embedding history ──────────────────────────────────────
    private float[] lastEmbedding;

    // ── Constructor ───────────────────────────────────────────────────────

    public Track(int trackId, double x1, double y1, double x2, double y2,
                 String detectionClass, float confidence, float[] embedding) {
        this.trackId        = trackId;
        this.detectionClass = detectionClass;
        this.confidence     = confidence;
        this.lastEmbedding  = embedding;
        this.state          = State.TENTATIVE;
        this.hits           = 1;
        this.timeSinceUpdate = 0;

        this.kf = new KalmanFilter();
        double[] meas = KalmanFilter.ltrbToMeasurement(x1, y1, x2, y2);
        kf.initiate(meas);
    }

    // ── Kalman lifecycle ──────────────────────────────────────────────────

    /** Advance track prediction by one frame (called every frame). */
    public void predict() {
        kf.predict();
        timeSinceUpdate++;

        if (timeSinceUpdate > MAX_AGE) {
            state = State.DELETED;
        }
    }

    /** Update track with a new matched detection. */
    public void update(double x1, double y1, double x2, double y2,
                       String cls, float conf, float[] embedding) {
        double[] meas = KalmanFilter.ltrbToMeasurement(x1, y1, x2, y2);
        kf.update(meas);

        this.detectionClass  = cls;
        this.confidence      = conf;
        this.lastEmbedding   = embedding;
        this.hits++;
        this.timeSinceUpdate = 0;

        if (state == State.TENTATIVE && hits >= N_INIT) {
            state = State.CONFIRMED;
        }
    }

    /** Mark track as missed this frame (no matched detection). */
    public void markMissed() {
        if (state == State.TENTATIVE) {
            state = State.DELETED;
        }
    }

    // ── State helpers ─────────────────────────────────────────────────────

    public boolean isConfirmed()  { return state == State.CONFIRMED;  }
    public boolean isTentative()  { return state == State.TENTATIVE;  }
    public boolean isDeleted()    { return state == State.DELETED;    }

    // ── BoundingBox extraction ────────────────────────────────────────────

    /**
     * Get current predicted bounding box as [x1, y1, x2, y2].
     * Maps to track.to_ltrb() in Python.
     */
    public double[] toLTRB() {
        return kf.getStateLTRB();
    }

    /**
     * Get current bounding box as a BoundingBox model object.
     */
    public BoundingBox toBoundingBox() {
        double[] ltrb = toLTRB();
        return new BoundingBox(
            (int) ltrb[0], (int) ltrb[1],
            (int) ltrb[2], (int) ltrb[3],
            detectionClass, confidence, trackId
        );
    }

    // ── Accessors ─────────────────────────────────────────────────────────

    public String getDetectionClass()   { return detectionClass;    }
    public float  getConfidence()       { return confidence;        }
    public float[] getLastEmbedding()  { return lastEmbedding;     }
    public int    getTimeSinceUpdate() { return timeSinceUpdate;   }
    public int    getHits()            { return hits;              }
    public State  getState()           { return state;             }

    // ── Cosine distance for appearance matching ───────────────────────────

    /**
     * Compute cosine distance between this track's embedding and a detection embedding.
     * Used in nn_matching to decide if a detection belongs to this track.
     * distance = 1 - cosine_similarity
     */
    public double cosineDistance(float[] detectionEmbedding) {
        if (lastEmbedding == null || detectionEmbedding == null) return 1.0;
        double dot = 0, normA = 0, normB = 0;
        for (int i = 0; i < lastEmbedding.length; i++) {
            dot  += lastEmbedding[i] * detectionEmbedding[i];
            normA += lastEmbedding[i] * lastEmbedding[i];
            normB += detectionEmbedding[i] * detectionEmbedding[i];
        }
        if (normA == 0 || normB == 0) return 1.0;
        double cosSim = dot / (Math.sqrt(normA) * Math.sqrt(normB));
        return 1.0 - cosSim; // cosine distance
    }

    @Override
    public String toString() {
        double[] ltrb = toLTRB();
        return String.format("Track[id=%d cls=%s state=%s hits=%d age=%d bbox=(%.0f,%.0f,%.0f,%.0f)]",
                trackId, detectionClass, state, hits, timeSinceUpdate,
                ltrb[0], ltrb[1], ltrb[2], ltrb[3]);
    }
}
