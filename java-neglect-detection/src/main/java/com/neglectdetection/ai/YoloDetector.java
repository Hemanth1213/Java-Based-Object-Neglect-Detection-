package com.neglectdetection.ai;

import ai.djl.Application;
import ai.djl.ModelException;
import ai.djl.inference.Predictor;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.modality.cv.output.DetectedObjects;
import ai.djl.modality.cv.output.Rectangle;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.training.util.ProgressBar;
import com.neglectdetection.tracking.DeepSortTracker.Detection;
import org.opencv.core.Mat;
import org.opencv.core.MatOfByte;
import org.opencv.imgcodecs.Imgcodecs;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/**
 * YoloDetector — wraps DJL + ONNX Runtime to run YOLOv8 inference.
 *
 * This is the Java equivalent of:
 *   from ultralytics import YOLO
 *   model = YOLO("yolov8n.pt")
 *   results = model(frame)
 *
 * Loading strategy:
 *   - DJL can load a YOLOv8 model exported as ONNX: `yolo export model=yolov8n.pt format=onnx`
 *   - The model file path is configured in application.properties
 *
 * Confidence thresholds mirror tracker_utils.py:
 *   person  = 0.30
 *   objects = 0.25
 *   min     = 0.30
 */
public class YoloDetector implements AutoCloseable {

    private static final Logger log = LoggerFactory.getLogger(YoloDetector.class);

    // ── COCO class names relevant to neglect detection ────────────────────
    private static final Set<String> PERSON_CLASSES = Set.of("person");
    private static final Set<String> OBJECT_CLASSES = Set.of("backpack", "handbag", "suitcase");

    // Confidence thresholds (match Python tracker_utils.py)
    private static final float PERSON_CONF  = 0.30f;
    private static final float OBJECT_CONF  = 0.25f;
    private static final float MIN_BOX_SIZE = 8;

    // ── DJL model handle ──────────────────────────────────────────────────
    private ZooModel<Image, DetectedObjects> model;
    private Predictor<Image, DetectedObjects> predictor;

    private final AppearanceEmbedder embedder;

    // ──────────────────────────────────────────────────────────────────────

    public YoloDetector(String onnxModelPath) throws ModelException, IOException {
        log.info("Loading YOLOv8 ONNX model from: {}", onnxModelPath);

        Criteria<Image, DetectedObjects> criteria = Criteria.builder()
            .optApplication(Application.CV.OBJECT_DETECTION)
            .setTypes(Image.class, DetectedObjects.class)
            .optModelPath(Paths.get(onnxModelPath))
            .optEngine("OnnxRuntime")                 // use ONNX Runtime backend
            .optTranslatorFactory(new ai.djl.modality.cv.translator.YoloV8TranslatorFactory())
            .optProgress(new ProgressBar())
            .build();

        model     = criteria.loadModel();
        predictor = model.newPredictor();
        embedder  = new AppearanceEmbedder();          // MobileNetV2 embedder

        log.info("YOLOv8 model loaded successfully.");
    }

    /**
     * Run detection on an OpenCV Mat frame.
     * Returns a list of Detection objects ready for DeepSORT.
     *
     * Equivalent to convert_yolo_to_deepsort() in tracker_utils.py.
     */
    public List<Detection> detect(Mat frame) throws Exception {
        // Convert OpenCV Mat → DJL Image via byte encoding
        MatOfByte buf = new MatOfByte();
        Imgcodecs.imencode(".jpg", frame, buf);
        Image djlImage = ImageFactory.getInstance()
                                     .fromInputStream(new java.io.ByteArrayInputStream(buf.toArray()));

        DetectedObjects result = predictor.predict(djlImage);
        List<Detection> detections = new ArrayList<>();

        int frameH = frame.rows(), frameW = frame.cols();

        for (DetectedObjects.DetectedObject obj : result.items()) {
            String cls  = obj.getClassName().toLowerCase();
            float  conf = (float) obj.getProbability();

            // Filter by class
            boolean isPerson = PERSON_CLASSES.contains(cls);
            boolean isObject = OBJECT_CLASSES.contains(cls);
            if (!isPerson && !isObject) continue;

            // Filter by confidence threshold (separate thresholds like Python)
            float confThresh = isPerson ? PERSON_CONF : OBJECT_CONF;
            if (conf < confThresh) continue;

            // Convert DJL Rectangle (normalised [0,1]) → pixel coordinates
            Rectangle r = obj.getBoundingBox().getBounds();
            double x1 = r.getX()      * frameW;
            double y1 = r.getY()      * frameH;
            double x2 = (r.getX() + r.getWidth())  * frameW;
            double y2 = (r.getY() + r.getHeight()) * frameH;

            // Minimum size filter
            if (x2 - x1 < MIN_BOX_SIZE || y2 - y1 < MIN_BOX_SIZE) continue;

            // Extract appearance embedding for DeepSORT re-id
            float[] embedding = embedder.extract(frame, (int)x1,(int)y1,(int)x2,(int)y2);

            detections.add(new Detection(x1, y1, x2, y2, conf, cls, embedding));
        }

        log.debug("Frame: {} raw detections (persons+objects)", detections.size());
        return detections;
    }

    @Override
    public void close() {
        if (predictor != null) predictor.close();
        if (model     != null) model.close();
    }
}
