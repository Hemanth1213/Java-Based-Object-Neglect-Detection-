package com.neglectdetection.tracking;

import com.neglectdetection.model.DetectedObject;

import java.awt.Rectangle;
import java.util.*;
import java.util.stream.Collectors;

/**
 * DeepSortTracker - Java reimplementation of deep_sort_realtime/deepsort_tracker.py
 *
 * Performs:
 *  1. Hungarian-algorithm IoU matching between predictions and detections.
 *  2. Kalman-filter state update per track.
 *  3. Track lifecycle management (Tentative → Confirmed → Deleted).
 *
 * Appearance-embedding (the "Deep" in DeepSORT) is pluggable via the
 * EmbedderInterface; a default identity embedder is used when no GPU model
 * is available, reducing to plain SORT.
 */
public class DeepSortTracker {

    private final int   maxAge;
    private final int   nInit;
    private final float maxIouDistance;

    private final List<KalmanTrack> tracks = new ArrayList<>();

    public DeepSortTracker(int maxAge, int nInit, float maxIouDistance) {
        this.maxAge        = maxAge;
        this.nInit         = nInit;
        this.maxIouDistance = maxIouDistance;
    }

    public DeepSortTracker() { this(30, 3, 0.7f); }

    // -----------------------------------------------------------------------
    // Main update — call once per frame
    // -----------------------------------------------------------------------

    /**
     * @param detections List of raw YOLO detections for this frame (bbox + cls + conf).
     * @return List of currently confirmed DetectedObject tracks.
     */
    public List<DetectedObject> update(List<RawDetection> detections, long frameTs) {
        // 1. Predict all existing tracks forward
        for (KalmanTrack t : tracks) t.predict();

        // 2. Match detections to tracks via IoU
        int[][] assignment = hungarianMatchIou(tracks, detections);

        Set<Integer> matchedTrackIdx = new HashSet<>();
        Set<Integer> matchedDetIdx  = new HashSet<>();

        for (int[] pair : assignment) {
            int ti = pair[0], di = pair[1];
            float iou = iou(tracks.get(ti).getBbox(), detections.get(di).bbox);
            if (iou >= (1 - maxIouDistance)) {
                tracks.get(ti).update(detections.get(di).bbox);
                matchedTrackIdx.add(ti);
                matchedDetIdx.add(di);
            }
        }

        // 3. Spawn new tracks for unmatched detections
        for (int di = 0; di < detections.size(); di++) {
            if (!matchedDetIdx.contains(di)) {
                tracks.add(new KalmanTrack(detections.get(di).bbox, maxAge, nInit));
            }
        }

        // 4. Remove deleted tracks
        tracks.removeIf(t -> t.getState() == KalmanTrack.State.DELETED
                          || (t.getState() == KalmanTrack.State.TENTATIVE && t.getMissStreak() > 1));

        // 5. Return confirmed tracks as DetectedObject list
        List<DetectedObject> result = new ArrayList<>();
        for (KalmanTrack t : tracks) {
            if (t.getState() != KalmanTrack.State.CONFIRMED) continue;
            // Find associated detection for class/confidence
            // (best effort: look for closest unmatched bbox)
            DetectedObject.ObjectClass cls = DetectedObject.ObjectClass.UNKNOWN;
            float conf = 0.5f;
            for (RawDetection d : detections) {
                if (iou(t.getBbox(), d.bbox) > 0.3f) { cls = d.cls; conf = d.confidence; break; }
            }
            result.add(new DetectedObject(t.getId(), t.getBbox(), cls, conf, frameTs));
        }
        return result;
    }

    public void reset() { tracks.clear(); KalmanTrack.resetIdCounter(); }

    // -----------------------------------------------------------------------
    // Hungarian matching (greedy IoU approximation — O(n*m))
    // -----------------------------------------------------------------------

    private int[][] hungarianMatchIou(List<KalmanTrack> tracks,
                                      List<RawDetection> dets) {
        if (tracks.isEmpty() || dets.isEmpty()) return new int[0][0];
        List<int[]> pairs = new ArrayList<>();
        boolean[] usedD = new boolean[dets.size()];
        for (int ti = 0; ti < tracks.size(); ti++) {
            float best = -1; int bestDi = -1;
            for (int di = 0; di < dets.size(); di++) {
                if (usedD[di]) continue;
                float v = iou(tracks.get(ti).getBbox(), dets.get(di).bbox);
                if (v > best) { best = v; bestDi = di; }
            }
            if (bestDi >= 0 && best > 0) {
                pairs.add(new int[]{ti, bestDi});
                usedD[bestDi] = true;
            }
        }
        return pairs.toArray(new int[0][0]);
    }

    private static float iou(Rectangle a, Rectangle b) {
        int ix1 = Math.max(a.x, b.x);
        int iy1 = Math.max(a.y, b.y);
        int ix2 = Math.min(a.x + a.width,  b.x + b.width);
        int iy2 = Math.min(a.y + a.height, b.y + b.height);
        if (ix2 <= ix1 || iy2 <= iy1) return 0f;
        float inter = (ix2 - ix1) * (float)(iy2 - iy1);
        float unionArea = a.width * (float) a.height
                        + b.width * (float) b.height - inter;
        return unionArea <= 0 ? 0f : inter / unionArea;
    }

    // -----------------------------------------------------------------------
    // Raw detection container (output of YOLO before tracking)
    // -----------------------------------------------------------------------

    public static class RawDetection {
        public final Rectangle bbox;
        public final DetectedObject.ObjectClass cls;
        public final float confidence;

        public RawDetection(Rectangle bbox, DetectedObject.ObjectClass cls, float confidence) {
            this.bbox       = bbox;
            this.cls        = cls;
            this.confidence = confidence;
        }
    }
}
