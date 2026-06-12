package com.neglectdetection.core;

import com.neglectdetection.model.DetectedObject;
import com.neglectdetection.model.NeglectAlert;

import java.time.LocalDateTime;
import java.util.*;

/**
 * NeglectDetector - Java translation of core/neglect_logic.py
 *
 * Algorithm:
 *  1. For each tracked bag, find the nearest tracked person (owner assignment).
 *  2. If no person is within distThresholdPx, start a neglect timer.
 *  3. If the bag remains unattended for > timeThresholdSec, raise a NeglectAlert.
 */
public class NeglectDetector {

    private final double distThresholdPx;
    private final double timeThresholdSec;

    private final Map<Integer, Integer>       ownerMap;
    private final Map<Integer, Long>          lastSeenMs;
    private final Map<Integer, Boolean>       neglectStatus;
    private final Map<Integer, Long>          neglectStartMs;
    private final Map<Integer, List<double[]>> distHistory;
    private final List<NeglectAlert>          alertHistory = new ArrayList<>();

    public NeglectDetector(double distThresholdPx, double timeThresholdSec) {
        this.distThresholdPx  = distThresholdPx;
        this.timeThresholdSec = timeThresholdSec;
        this.ownerMap         = new HashMap<>();
        this.lastSeenMs       = new HashMap<>();
        this.neglectStatus    = new HashMap<>();
        this.neglectStartMs   = new HashMap<>();
        this.distHistory      = new HashMap<>();
    }

    public NeglectDetector() { this(120.0, 5.0); }

    public List<NeglectAlert> update(List<DetectedObject> bags,
                                     List<DetectedObject> persons) {
        assignOwners(bags, persons);
        return checkNeglect(bags, persons);
    }

    public List<NeglectAlert> getAlertHistory() { return Collections.unmodifiableList(alertHistory); }
    public boolean isNeglected(int bagId)       { return neglectStatus.getOrDefault(bagId, false); }

    public double neglectDuration(int bagId) {
        if (!neglectStatus.getOrDefault(bagId, false)) return 0.0;
        Long start = neglectStartMs.get(bagId);
        return start == null ? 0.0 : (System.currentTimeMillis() - start) / 1000.0;
    }

    public void reset() {
        ownerMap.clear(); lastSeenMs.clear(); neglectStatus.clear();
        neglectStartMs.clear(); distHistory.clear(); alertHistory.clear();
    }

    private void assignOwners(List<DetectedObject> bags, List<DetectedObject> persons) {
        long now = System.currentTimeMillis();
        for (DetectedObject bag : bags) {
            int bagId = bag.getTrackId();
            int[] bagCenter = bag.center();
            double minDist = Double.MAX_VALUE;
            Integer ownerId = null;
            for (DetectedObject person : persons) {
                double d = euclidean(bagCenter, person.center());
                if (d < minDist) { minDist = d; ownerId = person.getTrackId(); }
            }
            distHistory.computeIfAbsent(bagId, k -> new ArrayList<>())
                       .add(new double[]{now, minDist == Double.MAX_VALUE ? -1 : minDist});
            if (ownerId != null && minDist <= distThresholdPx) {
                ownerMap.put(bagId, ownerId);
                lastSeenMs.put(bagId, now);
            } else {
                ownerMap.putIfAbsent(bagId, ownerId);
            }
        }
    }

    private List<NeglectAlert> checkNeglect(List<DetectedObject> bags,
                                            List<DetectedObject> persons) {
        long now = System.currentTimeMillis();
        List<NeglectAlert> newAlerts = new ArrayList<>();
        Map<Integer, int[]> personCenters = new HashMap<>();
        for (DetectedObject p : persons) personCenters.put(p.getTrackId(), p.center());

        for (DetectedObject bag : bags) {
            int bagId = bag.getTrackId();
            double ownerDist = computeOwnerDistance(bagId, bag.center(), personCenters);
            boolean ownerNearby = ownerDist <= distThresholdPx;

            if (ownerNearby) {
                neglectStatus.put(bagId, false);
                neglectStartMs.remove(bagId);
                lastSeenMs.put(bagId, now);
            } else {
                long lastSeen = lastSeenMs.getOrDefault(bagId, now);
                double gapSec = (now - lastSeen) / 1000.0;
                if (gapSec >= timeThresholdSec) {
                    if (!neglectStatus.getOrDefault(bagId, false)) {
                        neglectStatus.put(bagId, true);
                        neglectStartMs.put(bagId, lastSeen);
                    }
                    double neglectSec = (now - neglectStartMs.getOrDefault(bagId, now)) / 1000.0;
                    NeglectAlert alert = new NeglectAlert(bagId, ownerMap.get(bagId),
                            ownerDist, neglectSec, LocalDateTime.now(), null);
                    newAlerts.add(alert);
                    alertHistory.add(alert);
                }
            }
        }
        Set<Integer> active = new HashSet<>();
        for (DetectedObject b : bags) active.add(b.getTrackId());
        ownerMap.keySet().retainAll(active);
        lastSeenMs.keySet().retainAll(active);
        neglectStatus.keySet().retainAll(active);
        neglectStartMs.keySet().retainAll(active);
        return newAlerts;
    }

    private double computeOwnerDistance(int bagId, int[] bagCenter,
                                        Map<Integer, int[]> personCenters) {
        Integer ownerId = ownerMap.get(bagId);
        if (ownerId != null && personCenters.containsKey(ownerId))
            return euclidean(bagCenter, personCenters.get(ownerId));
        double min = Double.MAX_VALUE;
        for (int[] pc : personCenters.values()) {
            double d = euclidean(bagCenter, pc);
            if (d < min) min = d;
        }
        return min;
    }

    private static double euclidean(int[] a, int[] b) {
        double dx = a[0] - b[0], dy = a[1] - b[1];
        return Math.sqrt(dx * dx + dy * dy);
    }
}
