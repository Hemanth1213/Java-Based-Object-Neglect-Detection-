package com.neglectdetection.ui;

import com.neglectdetection.ai.YoloDetector;
import com.neglectdetection.core.DetectionPipeline;
import com.neglectdetection.model.NeglectAlert;
import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.opencv.videoio.VideoCapture;
import org.opencv.videoio.Videoio;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import javax.imageio.ImageIO;
import javax.swing.*;
import javax.swing.border.TitledBorder;
import javax.swing.table.DefaultTableModel;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.awt.image.DataBufferByte;
import java.io.File;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * MainApplication — Java Swing UI that mirrors the Streamlit app (app.py).
 *
 * UI panels:
 *   - LEFT   : Live video feed with bounding boxes + saliency overlays
 *   - CENTER : Alert log table (objectId, class, elapsed, severity)
 *   - RIGHT  : Controls: source selector, thresholds, start/stop, stats
 *
 * OpenCV webcam loop runs on a background thread.
 * Swing updates are posted via SwingUtilities.invokeLater().
 */
public class MainApplication extends JFrame {

    private static final Logger log = LoggerFactory.getLogger(MainApplication.class);

    // ── UI dimensions ─────────────────────────────────────────────────────
    private static final int FRAME_W = 1280;
    private static final int FRAME_H = 768;
    private static final int VIDEO_W = 640;
    private static final int VIDEO_H = 480;

    // ── UI components ─────────────────────────────────────────────────────
    private JLabel        videoLabel;
    private JLabel        statusLabel;
    private DefaultTableModel alertTableModel;
    private JTextArea     logArea;
    private JSpinner      distSpinner;
    private JSpinner      timeSpinner;
    private JButton       startButton;
    private JButton       stopButton;
    private JLabel        fpsLabel;
    private JLabel        alertCountLabel;
    private JCheckBox     saliencyCheck;

    // ── Detection state ───────────────────────────────────────────────────
    private DetectionPipeline pipeline;
    private YoloDetector      yolo;
    private VideoCapture      capture;
    private Thread            captureThread;
    private final AtomicBoolean running = new AtomicBoolean(false);

    private int totalAlerts = 0;
    private long frameCount = 0;

    // ──────────────────────────────────────────────────────────────────────

    public MainApplication() {
        super("🔴 Object Neglect Detection System — BTech Final Year Project");
        nu.pattern.OpenCV.loadLocally();  // loads OpenCV native library
        buildUI();
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setSize(FRAME_W, FRAME_H);
        setLocationRelativeTo(null);
        setVisible(true);
    }

    // ── UI construction ───────────────────────────────────────────────────

    private void buildUI() {
        setLayout(new BorderLayout(5, 5));
        getContentPane().setBackground(new Color(14, 17, 23)); // dark theme

        add(buildVideoPanel(),    BorderLayout.CENTER);
        add(buildControlPanel(),  BorderLayout.EAST);
        add(buildStatusBar(),     BorderLayout.SOUTH);
        add(buildAlertPanel(),    BorderLayout.WEST);
    }

    /** Left: live video feed */
    private JPanel buildVideoPanel() {
        JPanel p = new JPanel(new BorderLayout());
        p.setBackground(Color.BLACK);
        p.setBorder(BorderFactory.createTitledBorder(
            BorderFactory.createLineBorder(new Color(31, 119, 180)),
            "Live Detection Feed",
            TitledBorder.CENTER, TitledBorder.TOP,
            new Font("Arial", Font.BOLD, 13), Color.CYAN));

        videoLabel = new JLabel("Press START to begin detection", SwingConstants.CENTER);
        videoLabel.setPreferredSize(new Dimension(VIDEO_W, VIDEO_H));
        videoLabel.setBackground(Color.BLACK);
        videoLabel.setForeground(Color.GRAY);
        videoLabel.setOpaque(true);
        p.add(videoLabel, BorderLayout.CENTER);

        return p;
    }

    /** Right: controls panel */
    private JPanel buildControlPanel() {
        JPanel p = new JPanel();
        p.setLayout(new BoxLayout(p, BoxLayout.Y_AXIS));
        p.setBackground(new Color(20, 25, 35));
        p.setPreferredSize(new Dimension(260, FRAME_H));
        p.setBorder(BorderFactory.createEmptyBorder(10, 10, 10, 10));

        // ── Source selection ──────────────────────────────────────────────
        JPanel srcPanel = darkPanel("Video Source");
        String[] sources = { "Webcam (0)", "Webcam (1)", "Video File…", "RTSP Stream…" };
        JComboBox<String> srcCombo = new JComboBox<>(sources);
        srcCombo.setBackground(new Color(40, 50, 65));
        srcCombo.setForeground(Color.WHITE);
        srcPanel.add(srcCombo);

        JTextField rtspField = new JTextField("rtsp://...");
        rtspField.setBackground(new Color(40, 50, 65));
        rtspField.setForeground(Color.LIGHT_GRAY);
        srcPanel.add(rtspField);
        p.add(srcPanel);
        p.add(Box.createVerticalStrut(8));

        // ── Model path ────────────────────────────────────────────────────
        JPanel modelPanel = darkPanel("YOLOv8 Model (.onnx)");
        JTextField modelField = new JTextField("yolov8n.onnx");
        modelField.setBackground(new Color(40, 50, 65));
        modelField.setForeground(Color.WHITE);
        JButton browseBtn = new JButton("Browse");
        browseBtn.addActionListener(e -> {
            JFileChooser fc = new JFileChooser();
            if (fc.showOpenDialog(this) == JFileChooser.APPROVE_OPTION)
                modelField.setText(fc.getSelectedFile().getAbsolutePath());
        });
        modelPanel.add(modelField);
        modelPanel.add(browseBtn);
        p.add(modelPanel);
        p.add(Box.createVerticalStrut(8));

        // ── Thresholds ────────────────────────────────────────────────────
        JPanel threshPanel = darkPanel("Detection Thresholds");
        threshPanel.add(label("Distance threshold (px):"));
        distSpinner = new JSpinner(new SpinnerNumberModel(120, 20, 500, 10));
        threshPanel.add(distSpinner);
        threshPanel.add(label("Time threshold (sec):"));
        timeSpinner = new JSpinner(new SpinnerNumberModel(5.0, 0.5, 60.0, 0.5));
        threshPanel.add(timeSpinner);

        saliencyCheck = new JCheckBox("Show Saliency Maps (XAI)", true);
        saliencyCheck.setBackground(new Color(20, 25, 35));
        saliencyCheck.setForeground(Color.WHITE);
        threshPanel.add(saliencyCheck);
        p.add(threshPanel);
        p.add(Box.createVerticalStrut(12));

        // ── Start / Stop ──────────────────────────────────────────────────
        startButton = new JButton("▶  START");
        startButton.setBackground(new Color(0, 160, 0));
        startButton.setForeground(Color.WHITE);
        startButton.setFont(new Font("Arial", Font.BOLD, 14));
        startButton.setMaximumSize(new Dimension(Integer.MAX_VALUE, 40));
        startButton.addActionListener(e -> startDetection(
            srcCombo.getSelectedIndex(), modelField.getText(),
            (int) distSpinner.getValue(), (double) timeSpinner.getValue()));
        p.add(startButton);
        p.add(Box.createVerticalStrut(5));

        stopButton = new JButton("⏹  STOP");
        stopButton.setBackground(new Color(180, 0, 0));
        stopButton.setForeground(Color.WHITE);
        stopButton.setFont(new Font("Arial", Font.BOLD, 14));
        stopButton.setMaximumSize(new Dimension(Integer.MAX_VALUE, 40));
        stopButton.setEnabled(false);
        stopButton.addActionListener(e -> stopDetection());
        p.add(stopButton);
        p.add(Box.createVerticalStrut(12));

        // ── Stats ─────────────────────────────────────────────────────────
        JPanel statsPanel = darkPanel("Live Stats");
        fpsLabel        = label("FPS: --");
        alertCountLabel = label("Total Alerts: 0");
        statsPanel.add(fpsLabel);
        statsPanel.add(alertCountLabel);
        p.add(statsPanel);

        return p;
    }

    /** Far-left: alert history table */
    private JPanel buildAlertPanel() {
        JPanel p = new JPanel(new BorderLayout());
        p.setBackground(new Color(20, 25, 35));
        p.setPreferredSize(new Dimension(310, FRAME_H));
        p.setBorder(BorderFactory.createTitledBorder(
            BorderFactory.createLineBorder(new Color(220, 50, 50)),
            "⚠ Alert History",
            TitledBorder.CENTER, TitledBorder.TOP,
            new Font("Arial", Font.BOLD, 12), Color.RED));

        String[] cols = { "Time", "Object", "Class", "Owner", "Dist(px)", "Sev" };
        alertTableModel = new DefaultTableModel(cols, 0) {
            @Override public boolean isCellEditable(int r, int c) { return false; }
        };
        JTable table = new JTable(alertTableModel);
        table.setBackground(new Color(25, 30, 45));
        table.setForeground(Color.WHITE);
        table.setGridColor(new Color(50, 60, 80));
        table.setFont(new Font("Monospaced", Font.PLAIN, 11));
        table.getTableHeader().setBackground(new Color(30, 40, 60));
        table.getTableHeader().setForeground(Color.CYAN);

        p.add(new JScrollPane(table), BorderLayout.CENTER);

        logArea = new JTextArea(5, 25);
        logArea.setBackground(new Color(10, 14, 20));
        logArea.setForeground(new Color(100, 255, 100));
        logArea.setFont(new Font("Monospaced", Font.PLAIN, 10));
        logArea.setEditable(false);
        p.add(new JScrollPane(logArea), BorderLayout.SOUTH);

        return p;
    }

    /** Bottom status bar */
    private JPanel buildStatusBar() {
        JPanel p = new JPanel(new FlowLayout(FlowLayout.LEFT));
        p.setBackground(new Color(10, 14, 20));
        statusLabel = new JLabel("Ready. Configure source and click START.");
        statusLabel.setForeground(Color.LIGHT_GRAY);
        p.add(statusLabel);
        return p;
    }

    // ── Detection control ─────────────────────────────────────────────────

    private void startDetection(int srcIndex, String modelPath,
                                int distPx, double timeSec) {
        try {
            setStatus("Loading YOLOv8 model...");
            yolo     = new YoloDetector(modelPath);
            pipeline = new DetectionPipeline(yolo, distPx, timeSec, saliencyCheck.isSelected());

            // Register alert listener → UI
            pipeline.addAlertListener(this::onNewAlert);

            // Open video source
            capture = new VideoCapture();
            if (srcIndex <= 1) capture.open(srcIndex);             // webcam
            else               capture.open(modelPath);            // video file / RTSP

            if (!capture.isOpened()) {
                setStatus("ERROR: Could not open video source.");
                return;
            }

            running.set(true);
            startButton.setEnabled(false);
            stopButton.setEnabled(true);
            setStatus("Detection running...");

            captureThread = new Thread(this::captureLoop, "CaptureThread");
            captureThread.setDaemon(true);
            captureThread.start();

        } catch (Exception ex) {
            log.error("Failed to start detection", ex);
            setStatus("ERROR: " + ex.getMessage());
        }
    }

    /** Main video capture loop — runs on background thread. */
    private void captureLoop() {
        Mat frame = new Mat();
        while (running.get() && capture.read(frame)) {
            try {
                DetectionPipeline.FrameResult result = pipeline.processFrame(frame);
                frameCount++;

                // Update UI on EDT
                BufferedImage img = matToBufferedImage(result.annotatedFrame());
                SwingUtilities.invokeLater(() -> {
                    videoLabel.setIcon(new ImageIcon(img));
                    fpsLabel.setText(String.format("FPS: %.1f", result.fpsEstimate()));
                    alertCountLabel.setText("Total Alerts: " + totalAlerts);
                });

            } catch (Exception e) {
                log.error("Frame processing error", e);
            }
        }
        stopDetection();
    }

    private void stopDetection() {
        running.set(false);
        if (capture != null) capture.release();
        SwingUtilities.invokeLater(() -> {
            startButton.setEnabled(true);
            stopButton.setEnabled(false);
            setStatus("Detection stopped. " + totalAlerts + " alerts recorded.");
        });
        log.info("Detection stopped.");
    }

    /** Called on EDT via SwingUtilities when a new alert fires. */
    private void onNewAlert(NeglectAlert alert) {
        SwingUtilities.invokeLater(() -> {
            totalAlerts++;
            alertTableModel.insertRow(0, new Object[]{
                java.time.LocalTime.now().toString().substring(0, 8),
                "#" + alert.objectId,
                alert.objectClass,
                "#" + alert.ownerId,
                String.format("%.0f", alert.distancePixels),
                alert.getSeverity()
            });
            logArea.append(alert + "\n");
            // Keep table to 200 rows
            if (alertTableModel.getRowCount() > 200)
                alertTableModel.removeRow(alertTableModel.getRowCount() - 1);
        });
    }

    // ── Utilities ─────────────────────────────────────────────────────────

    private void setStatus(String msg) {
        SwingUtilities.invokeLater(() -> statusLabel.setText(msg));
    }

    private JLabel label(String text) {
        JLabel l = new JLabel(text);
        l.setForeground(Color.LIGHT_GRAY);
        return l;
    }

    private JPanel darkPanel(String title) {
        JPanel p = new JPanel();
        p.setLayout(new BoxLayout(p, BoxLayout.Y_AXIS));
        p.setBackground(new Color(25, 32, 45));
        p.setBorder(BorderFactory.createTitledBorder(
            BorderFactory.createLineBorder(new Color(50, 80, 120)),
            title, TitledBorder.LEFT, TitledBorder.TOP,
            new Font("Arial", Font.PLAIN, 11), Color.CYAN));
        p.setMaximumSize(new Dimension(Integer.MAX_VALUE, 200));
        return p;
    }

    /**
     * Convert an OpenCV Mat to a Java BufferedImage for Swing display.
     * Handles BGR (3-channel) and grayscale (1-channel).
     */
    private static BufferedImage matToBufferedImage(Mat mat) {
        int type = mat.channels() == 3 ? BufferedImage.TYPE_3BYTE_BGR
                                       : BufferedImage.TYPE_BYTE_GRAY;
        BufferedImage img = new BufferedImage(mat.cols(), mat.rows(), type);
        mat.get(0, 0, ((DataBufferByte) img.getRaster().getDataBuffer()).getData());
        return img;
    }

    // ── Entry point ───────────────────────────────────────────────────────

    public static void main(String[] args) {
        // Load OpenCV native library
        nu.pattern.OpenCV.loadLocally();

        // Set system look-and-feel / dark Nimbus
        try {
            for (UIManager.LookAndFeelInfo info : UIManager.getInstalledLookAndFeels()) {
                if ("Nimbus".equals(info.getName())) {
                    UIManager.setLookAndFeel(info.getClassName());
                    break;
                }
            }
        } catch (Exception ignored) {}

        SwingUtilities.invokeLater(MainApplication::new);
    }
}
