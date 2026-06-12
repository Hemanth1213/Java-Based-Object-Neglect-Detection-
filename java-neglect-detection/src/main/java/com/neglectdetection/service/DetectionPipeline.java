package com.neglectdetection.service;

import com.neglectdetection.ai.SaliencyMapGenerator;
import com.neglectdetection.core.NeglectDetector;
import com.neglectdetection.model.DetectedObject;
import com.neglectdetection.model.NeglectAlert;
import com.neglectdetection.tracking.DeepSortTracker;
import com.neglectdetection.tracking.DeepSortTracker.RawDetection;

import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;
import org.opencv.videoio.VideoCapture;

import java.awt.Rectangle;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;

/**
 * DetectionPipeline — Orchestrates the full real-time pipeline.
 *
 * Replaces the per-frame logic in app.py (live_detection_page / analyze_video_page).
 *
 * Pipeline per frame:
 *   VideoCapture → YOLO Inference → DeepSORT Tracking
 *   → NeglectDetector → SaliencyMap → Annotated Frame
 */
public class DetectionPipeline {

    private final YoloInferenceEngine   yolo;
    private final DeepSortTracker       tracker;
    private final NeglectDetector       neglectDetector;
    private final SaliencyMapGenerator  saliency;

    private final AtomicBoolean running = new AtomicBoolean(false);
    private VideoCapture cap;

    private Consumer<Mat>          onFrame;
    private Consumer<NeglectAlert> onAlert;
    private boolean showSaliency = true;

    public DetectionPipeline(YoloInferenceEngine yolo) {
        this.yolo            = yolo;
        this.tracker         = new DeepSortTracker(30, 3, 0.7f);
        this.neglectDetector = new NeglectDetector(120.0, 5.0);
        this.saliency        = new SaliencyMapGenerator();
    }

    public void setOnFrame(Consumer<Mat> cb)         { this.onFrame = cb; }
    public void setOnAlert(Consumer<NeglectAlert> cb){ this.onAlert  = cb; }
    public void setShowSaliency(boolean v)           { this.showSaliency = v; }

    public boolean openCamera(int index) {
        cap = new VideoCapture(index);
        return cap.isOpened();
    }

    public boolean openVideo(String path) {
        cap = new VideoCapture(path);
        return cap.isOpened();
    }

    public void closeSource() {
        if (cap != null && cap.isOpened()) cap.release();
    }

    public void start() {
        if (cap == null || !cap.isOpened()) throw new IllegalStateException("No video source open");
        running.set(true);
        tracker.reset();
        neglectDetector.reset();
        Mat frame = new Mat();
        while (running.get() && cap.read(frame)) {
            processFrame(frame);
        }
        running.set(false);
    }

    public void stop() { running.set(false); }

    public Mat processFrame(Mat frame) {
        long ts = System.currentTimeMillis();
        List<RawDetection> rawDets = yolo.detect(frame);
        List<DetectedObject> tracked = tracker.update(rawDets, ts);

        List<DetectedObject> persons = new ArrayList<>();
        List<DetectedObject> bags    = new ArrayList<>();
        for (DetectedObject obj : tracked) {
            if (obj.getCls() == DetectedObject.ObjectClass.PERSON) persons.add(obj);
            else if (obj.getCls().isBag())                          bags.add(obj);
        }

        List<NeglectAlert> alerts = neglectDetector.update(bags, persons);
        for (NeglectAlert a : alerts) if (onAlert != null) onAlert.accept(a);

        Mat annotated = annotate(frame, persons, bags);
        if (onFrame != null) onFrame.accept(annotated);
        return annotated;
    }

    private Mat annotate(Mat frame, List<DetectedObject> persons,
                          List<DetectedObject> bags) {
        Mat out = frame.clone();
        for (DetectedObject p : persons) {
            Rectangle b = p.getBbox();
            Imgproc.rectangle(out, new Point(b.x, b.y),
                    new Point(b.x + b.width, b.y + b.height), new Scalar(255, 100, 0), 2);
            Imgproc.putText(out, "Person#" + p.getTrackId(),
                    new Point(b.x, b.y - 5), Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.5, new Scalar(255, 100, 0), 1);
        }
        for (DetectedObject bag : bags) {
            boolean neglected = neglectDetector.isNeglected(bag.getTrackId());
            double  duration  = neglectDetector.neglectDuration(bag.getTrackId());
            Rectangle b = bag.getBbox();
            Scalar colour = neglected ? new Scalar(0, 0, 255) : new Scalar(0, 200, 0);
            Imgproc.rectangle(out, new Point(b.x, b.y),
                    new Point(b.x + b.width, b.y + b.height), colour, 2);
            String lbl = String.format("%s#%d%s", bag.getCls().name(), bag.getTrackId(),
                    neglected ? String.format(" NEGLECTED %.0fs", duration) : "");
            Imgproc.putText(out, lbl, new Point(b.x, b.y - 5),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1);
            if (showSaliency && neglected) {
                out = saliency.generateSaliencyOverlay(out, b,
                        SaliencyMapGenerator.Method.ATTENTION);
                saliency.drawDistanceAnnotation(out, bag.getTrackId(),
                        999, 120, duration, b.x, b.y + b.height + 15);
            }
        }
        String ts = new java.text.SimpleDateFormat("HH:mm:ss").format(new java.util.Date());
        Imgproc.putText(out, ts, new Point(10, 20),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.6, new Scalar(255, 255, 255), 1);
        return out;
    }

    public NeglectDetector getNeglectDetector() { return neglectDetector; }

    public interface YoloInferenceEngine {
        List<RawDetection> detect(Mat frame);
    }

    public static class StubYoloEngine implements YoloInferenceEngine {
        @Override
        public List<RawDetection> detect(Mat frame) {
            List<RawDetection> list = new ArrayList<>();
            list.add(new RawDetection(new Rectangle(50, 50, 80, 180),
                    DetectedObject.ObjectClass.PERSON, 0.91f));
            list.add(new RawDetection(new Rectangle(200, 150, 60, 50),
                    DetectedObject.ObjectClass.BACKPACK, 0.82f));
            return list;
        }
    }
}
