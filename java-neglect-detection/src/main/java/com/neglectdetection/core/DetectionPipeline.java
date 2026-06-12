package com.neglectdetection.core;

import com.neglectdetection.ai.SaliencyMapGenerator;
import com.neglectdetection.ai.YoloDetector;
import com.neglectdetection.model.BoundingBox;
import com.neglectdetection.model.NeglectAlert;
import com.neglectdetection.tracking.DeepSortTracker;
import org.opencv.core.Mat;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.*;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.Consumer;
import java.util.stream.Collectors;

/**
 * DetectionPipeline — orchestrates the full per-frame processing.
 *
 * Maps to the main processing loop in app.py:
 *   1. YOLO detect
 *   2. DeepSORT track
 *   3. NeglectDetector assign + check
 *   4. SaliencyMapGenerator overlay
 *   5. Fire alerts to listeners
 *
 * Thread-safe: processFrame() is called from the video capture thread.
 */
public class DetectionPipeline {

    private static final Logger log = LoggerFactory.getLogger(DetectionPipeline.class);

    // ── Pipeline components ───────────────────────────────────────────────
    private final YoloDetector      yolo;
    private final DeepSortTracker   tracker;
    private final NeglectDetector   neglectDetector;
    private final SaliencyMapGenerator saliencyGen;

    // ── Configuration ─────────────────────────────────────────────────────
    private final boolean enableSaliency;

    // ── State ─────────────────────────────────────────────────────────────
    private long frameCount = 0;
    private final List<NeglectAlert> alertHistory = new CopyOnWriteArrayList<>();

    // ── Alert listeners ───────────────────────────────────────────────────
    private final List<Consumer<NeglectAlert>> alertListeners = new ArrayList<>();

    // ── Frame result ──────────────────────────────────────────────────────
    public record FrameResult(
        Mat annotatedFrame,
        Map<Integer, BoundingBox> persons,
        Map<Integer, BoundingBox> objects,
        List<NeglectAlert> activeAlerts,
        long frameNumber,
        double fpsEstimate
    ) {}

    // ──────────────────────────────────────────────────────────────────────

    public DetectionPipeline(YoloDetector yolo,
                             double distThresholdPx,
                             double timeThresholdSec,
                             boolean enableSaliency) {
        this.yolo            = yolo;
        this.tracker         = new DeepSortTracker();
        this.neglectDetector = new NeglectDetector(distThresholdPx, timeThresholdSec);
        this.saliencyGen     = new SaliencyMapGenerator();
        this.enableSaliency  = enableSaliency;
    }

    // ── Main processing method ────────────────────────────────────────────

    /**
     * Process one video frame end-to-end.
     *
     * @param frame  Raw OpenCV BGR Mat from camera / video file
     * @return FrameResult containing annotated frame and detection data
     */
    public FrameResult processFrame(Mat frame) throws Exception {
        long t0 = System.currentTimeMillis();
        frameCount++;

        // ── Step 1: YOLO detection ────────────────────────────────────────
        List<DeepSortTracker.Detection> rawDetections = yolo.detect(frame);

        // ── Step 2: DeepSORT tracking ─────────────────────────────────────
        List<BoundingBox> trackedBoxes = tracker.update(rawDetections);

        // ── Step 3: Split into persons and objects ─────────────────────────
        Map<Integer, BoundingBox> persons = new HashMap<>();
        Map<Integer, BoundingBox> objects = new HashMap<>();
        Set<String> objectClasses = Set.of("backpack", "handbag", "suitcase");

        for (BoundingBox box : trackedBoxes) {
            if ("person".equals(box.className))         persons.put(box.trackId, box);
            else if (objectClasses.contains(box.className)) objects.put(box.trackId, box);
        }

        // ── Step 4: Neglect detection ──────────────────────────────────────
        neglectDetector.removeStaleTracks(objects.keySet());
        neglectDetector.assignOwners(objects, persons);
        List<NeglectAlert> activeAlerts = neglectDetector.checkNeglect(objects, persons);

        // Fire new alerts to listeners
        for (NeglectAlert alert : activeAlerts) {
            alertHistory.add(alert);
            alertListeners.forEach(l -> l.accept(alert));
            log.warn(alert.toString());
        }

        // ── Step 5: Annotate frame ────────────────────────────────────────
        Map<Integer, Integer> ownerMap = new HashMap<>();
        for (Integer objId : objects.keySet()) {
            Integer ownerId = neglectDetector.getOwner(objId);
            if (ownerId != null) ownerMap.put(objId, ownerId);
        }

        Mat annotated = saliencyGen.drawBoundingBoxes(frame, persons, objects, activeAlerts, ownerMap);

        // Apply saliency overlay for neglected objects (XAI)
        if (enableSaliency) {
            for (NeglectAlert alert : activeAlerts) {
                BoundingBox objBox   = objects.get(alert.objectId);
                BoundingBox ownerBox = persons.get(alert.ownerId);
                if (objBox != null) {
                    annotated = saliencyGen.createExplanationImage(annotated, objBox, ownerBox, alert);
                }
            }
        }

        // ── FPS overlay ───────────────────────────────────────────────────
        long elapsed = System.currentTimeMillis() - t0;
        double fps   = elapsed > 0 ? 1000.0 / elapsed : 0;
        addHUDOverlay(annotated, fps, persons.size(), objects.size(), activeAlerts.size());

        return new FrameResult(annotated, persons, objects, activeAlerts, frameCount, fps);
    }

    /** Add heads-up display text to the frame (FPS, counts, status). */
    private void addHUDOverlay(Mat frame, double fps, int personCount,
                                int objectCount, int alertCount) {
        org.opencv.imgproc.Imgproc.putText(frame,
                String.format("FPS: %.1f | Persons: %d | Objects: %d | Alerts: %d",
                              fps, personCount, objectCount, alertCount),
                new org.opencv.core.Point(10, 30),
                org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                0.7, new org.opencv.core.Scalar(255, 255, 255), 2);

        if (alertCount > 0) {
            org.opencv.imgproc.Imgproc.putText(frame,
                    "⚠ NEGLECT DETECTED",
                    new org.opencv.core.Point(10, 60),
                    org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.8, new org.opencv.core.Scalar(0, 0, 255), 2);
        }
    }

    // ── Listener registration ─────────────────────────────────────────────

    public void addAlertListener(Consumer<NeglectAlert> listener) {
        alertListeners.add(listener);
    }

    // ── State accessors ───────────────────────────────────────────────────

    public List<NeglectAlert> getAlertHistory() {
        return Collections.unmodifiableList(alertHistory);
    }

    public long getFrameCount() { return frameCount; }

    public void reset() {
        tracker.reset();
        neglectDetector.reset();
        alertHistory.clear();
        frameCount = 0;
        log.info("DetectionPipeline reset.");
    }
}
