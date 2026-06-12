package com.neglectdetection.model;

import java.time.LocalDateTime;

/**
 * Represents a neglect alert event: a bag has been separated from its owner
 * for longer than the configured time threshold.
 */
public class NeglectAlert {

    private final int bagTrackId;
    private final Integer ownerTrackId;
    private final double distancePixels;
    private final double neglectDurationSeconds;
    private final LocalDateTime alertTime;
    private final String frameSnapshotPath;

    public NeglectAlert(int bagTrackId, Integer ownerTrackId,
                        double distancePixels, double neglectDurationSeconds,
                        LocalDateTime alertTime, String frameSnapshotPath) {
        this.bagTrackId            = bagTrackId;
        this.ownerTrackId          = ownerTrackId;
        this.distancePixels        = distancePixels;
        this.neglectDurationSeconds = neglectDurationSeconds;
        this.alertTime             = alertTime;
        this.frameSnapshotPath     = frameSnapshotPath;
    }

    public int getBagTrackId()               { return bagTrackId; }
    public Integer getOwnerTrackId()         { return ownerTrackId; }
    public double getDistancePixels()        { return distancePixels; }
    public double getNeglectDurationSeconds(){ return neglectDurationSeconds; }
    public LocalDateTime getAlertTime()      { return alertTime; }
    public String getFrameSnapshotPath()     { return frameSnapshotPath; }

    @Override
    public String toString() {
        return String.format("[ALERT] Bag #%d neglected %.1fs (dist=%.0fpx) at %s",
                bagTrackId, neglectDurationSeconds, distancePixels, alertTime);
    }
}
