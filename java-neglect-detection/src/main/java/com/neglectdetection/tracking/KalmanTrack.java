package com.neglectdetection.tracking;

import java.awt.Rectangle;

/**
 * Kalman-filter-based single-object track.
 * Mirrors the logic in deep_sort_realtime/deep_sort/kalman_filter.py and track.py.
 *
 * State vector: [cx, cy, w, h, vcx, vcy, vw, vh]  (centre x/y, size w/h, velocities)
 * Measurement:  [cx, cy, w, h]
 */
public class KalmanTrack {

    public enum State { TENTATIVE, CONFIRMED, DELETED }

    private static int nextId = 1;

    private final int id;
    private State state;
    private int hitStreak;   // consecutive detection hits
    private int missStreak;  // consecutive missed frames

    // Simple constant-velocity Kalman state (8-dim)
    private double[] x;  // state [cx, cy, w, h, vcx, vcy, vw, vh]
    private double[] P;  // diagonal variance (simplified)

    // Config
    private final int maxAge;
    private final int nInit;

    // Re-ID appearance feature (256-dim embedding placeholder)
    private float[] appearanceFeature;

    public KalmanTrack(Rectangle bbox, int maxAge, int nInit) {
        this.id         = nextId++;
        this.state      = State.TENTATIVE;
        this.hitStreak  = 1;
        this.missStreak = 0;
        this.maxAge     = maxAge;
        this.nInit      = nInit;

        // Initialise state from first detection
        x = new double[8];
        x[0] = bbox.x + bbox.width  / 2.0;  // cx
        x[1] = bbox.y + bbox.height / 2.0;  // cy
        x[2] = bbox.width;
        x[3] = bbox.height;
        // velocities initialised to 0

        P = new double[]{10, 10, 10, 10, 1e4, 1e4, 1e4, 1e4};
    }

    /** Predict next state (constant-velocity model). */
    public void predict() {
        x[0] += x[4];  // cx += vcx
        x[1] += x[5];  // cy += vcy
        x[2] += x[6];  // w  += vw
        x[3] += x[7];  // h  += vh
        missStreak++;
        if (state == State.CONFIRMED && missStreak > maxAge) state = State.DELETED;
    }

    /** Update with matched detection measurement. */
    public void update(Rectangle bbox) {
        double newCx = bbox.x + bbox.width  / 2.0;
        double newCy = bbox.y + bbox.height / 2.0;
        // Simple Kalman gain = P / (P + R) where R≈1
        double[] z = {newCx, newCy, bbox.width, bbox.height};
        for (int i = 0; i < 4; i++) {
            double gain = P[i] / (P[i] + 1.0);
            x[i] = x[i] + gain * (z[i] - x[i]);
            P[i] = (1 - gain) * P[i];
        }
        hitStreak++;
        missStreak = 0;
        if (state == State.TENTATIVE && hitStreak >= nInit) state = State.CONFIRMED;
    }

    /** Current estimated bounding box. */
    public Rectangle getBbox() {
        int w  = Math.max(1, (int) x[2]);
        int h  = Math.max(1, (int) x[3]);
        int px = (int)(x[0] - w / 2.0);
        int py = (int)(x[1] - h / 2.0);
        return new Rectangle(px, py, w, h);
    }

    public int getId()               { return id; }
    public State getState()          { return state; }
    public int getMissStreak()       { return missStreak; }
    public float[] getFeature()      { return appearanceFeature; }
    public void setFeature(float[] f){ this.appearanceFeature = f; }

    public static void resetIdCounter() { nextId = 1; }
}
