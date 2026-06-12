package com.neglectdetection.ai;

import ai.djl.Application;
import ai.djl.ModelException;
import ai.djl.inference.Predictor;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.modality.cv.output.DetectedObjects;
import ai.djl.modality.cv.output.DetectedObjects.DetectedObject;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.translate.TranslateException;

import com.neglectdetection.model.DetectedObject.ObjectClass;
import com.neglectdetection.service.DetectionPipeline.YoloInferenceEngine;
import com.neglectdetection.tracking.DeepSortTracker.RawDetection;

import org.opencv.core.Mat;
import org.opencv.core.MatOfByte;
import org.opencv.imgcodecs.Imgcodecs;

import java.awt.Rectangle;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

/**
 * DjlYoloEngine — Wires DJL (Deep Java Library) to run a YOLOv8 ONNX model.
 *
 * Usage:
 *   1. Export your YOLOv8 model:  yolo export model=yolov8n.pt format=onnx
 *   2. Place the .onnx file at:   models/yolov8n.onnx
 *   3. Instantiate:               new DjlYoloEngine("models/yolov8n.onnx")
 *
 * This replaces the Python line:  model = YOLO("yolov8n.pt")
 *
 * DJL handles preprocessing (resize, normalize) and postprocessing (NMS) via
 * its built-in YOLOv8 translator when model type is Application.CV.OBJECT_DETECTION.
 */
public class DjlYoloEngine implements YoloInferenceEngine, AutoCloseable {

    private static final float PERSON_CONF  = 0.30f;
    private static final float OBJECT_CONF  = 0.25f;

    private final ZooModel<Image, DetectedObjects> model;
    private final Predictor<Image, DetectedObjects> predictor;
    private final int frameWidth;
    private final int frameHeight;

    /**
     * @param modelPath Path to the exported YOLOv8 ONNX file.
     * @param frameWidth  Expected input width (e.g. 640)
     * @param frameHeight Expected input height (e.g. 640)
     */
    public DjlYoloEngine(String modelPath, int frameWidth, int frameHeight)
            throws ModelException, IOException {
        this.frameWidth  = frameWidth;
        this.frameHeight = frameHeight;

        Criteria<Image, DetectedObjects> criteria = Criteria.builder()
                .optApplication(Application.CV.OBJECT_DETECTION)
                .setTypes(Image.class, DetectedObjects.class)
                .optModelPath(Paths.get(modelPath))
                .optEngine("OnnxRuntime")   // use ONNX Runtime; swap for "PyTorch" if .pt
                .optArgument("width",  frameWidth)
                .optArgument("height", frameHeight)
                .optArgument("threshold", OBJECT_CONF)
                .build();

        this.model     = criteria.loadModel();
        this.predictor = model.newPredictor();
    }

    @Override
    public List<RawDetection> detect(Mat frame) {
        List<RawDetection> results = new ArrayList<>();
        try {
            // Convert OpenCV Mat → JPEG bytes → DJL Image
            MatOfByte buf = new MatOfByte();
            Imgcodecs.imencode(".jpg", frame, buf);
            Image djlImage = ImageFactory.getInstance()
                    .fromInputStream(new ByteArrayInputStream(buf.toArray()));

            DetectedObjects detections = predictor.predict(djlImage);

            int imgW = frame.cols(), imgH = frame.rows();
            for (int i = 0; i < detections.getNumberOfObjects(); i++) {
                DetectedObject obj = (DetectedObject) detections.item(i);
                String label  = obj.getClassName().toLowerCase();
                float  conf   = (float) obj.getProbability();
                ObjectClass cls = ObjectClass.fromLabel(label);

                // Filter: only persons and bags
                if (cls == ObjectClass.UNKNOWN) continue;
                float threshold = cls == ObjectClass.PERSON ? PERSON_CONF : OBJECT_CONF;
                if (conf < threshold) continue;

                // DJL returns normalised [0..1] coordinates
                ai.djl.modality.cv.output.BoundingBox bb = obj.getBoundingBox();
                ai.djl.modality.cv.output.Rectangle rect =
                        bb.getBounds();
                int x = (int)(rect.getX()      * imgW);
                int y = (int)(rect.getY()      * imgH);
                int w = (int)(rect.getWidth()  * imgW);
                int h = (int)(rect.getHeight() * imgH);

                results.add(new RawDetection(new Rectangle(x, y, w, h), cls, conf));
            }
        } catch (TranslateException e) {
            System.err.println("[DjlYoloEngine] Inference error: " + e.getMessage());
        } catch (IOException e) {
            System.err.println("[DjlYoloEngine] Image conversion error: " + e.getMessage());
        }
        return results;
    }

    @Override
    public void close() {
        predictor.close();
        model.close();
    }
}
