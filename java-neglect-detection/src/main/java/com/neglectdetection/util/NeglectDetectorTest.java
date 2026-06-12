package com.neglectdetection.util;

import com.neglectdetection.core.NeglectDetector;
import com.neglectdetection.model.DetectedObject;
import com.neglectdetection.model.DetectedObject.ObjectClass;
import com.neglectdetection.model.NeglectAlert;

import java.awt.Rectangle;
import java.util.List;

/**
 * Smoke test for NeglectDetector logic — no framework required.
 * Tests the owner-assignment and neglect-timing logic from neglect_logic.py.
 */
public class NeglectDetectorTest {

    public static void main(String[] args) throws InterruptedException {
        System.out.println("=== NeglectDetector Smoke Test ===\n");
        NeglectDetector detector = new NeglectDetector(120.0, 2.0); // 2s threshold for fast test

        long ts = System.currentTimeMillis();
        // Owner close → no alert
        List<DetectedObject> p1 = List.of(new DetectedObject(1,
                new Rectangle(100, 100, 60, 150), ObjectClass.PERSON, 0.9f, ts));
        List<DetectedObject> b1 = List.of(new DetectedObject(2,
                new Rectangle(110, 200, 50, 40), ObjectClass.BACKPACK, 0.85f, ts));
        List<NeglectAlert> alerts = detector.update(b1, p1);
        System.out.println("Frame 1 (owner nearby): alerts=" + alerts.size()
                + (alerts.isEmpty() ? "  [PASS]" : "  [FAIL]"));

        Thread.sleep(3000); // simulate time passing
        ts = System.currentTimeMillis();

        // Owner walks far away
        List<DetectedObject> p2 = List.of(new DetectedObject(1,
                new Rectangle(600, 100, 60, 150), ObjectClass.PERSON, 0.9f, ts));
        List<DetectedObject> b2 = List.of(new DetectedObject(2,
                new Rectangle(110, 200, 50, 40), ObjectClass.BACKPACK, 0.85f, ts));
        alerts = detector.update(b2, p2);
        System.out.println("Frame 2 (owner far, 3s later): alerts=" + alerts.size()
                + (alerts.size() >= 1 ? "  [PASS]" : "  [FAIL — expected ≥1]"));
        for (NeglectAlert a : alerts) System.out.println("  " + a);
        System.out.println("\n=== Done ===");
    }
}
