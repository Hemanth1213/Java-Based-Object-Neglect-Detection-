package com.neglectdetection.ui;

import com.neglectdetection.model.NeglectAlert;
import com.neglectdetection.service.DetectionPipeline;
import com.neglectdetection.service.DetectionPipeline.StubYoloEngine;

import javafx.application.Platform;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Scene;
import javafx.scene.control.*;
import javafx.scene.image.*;
import javafx.scene.layout.*;
import javafx.scene.paint.Color;
import javafx.scene.text.*;
import javafx.stage.FileChooser;
import javafx.stage.Stage;

import org.opencv.core.Mat;
import org.opencv.core.MatOfByte;
import org.opencv.imgcodecs.Imgcodecs;

import java.io.ByteArrayInputStream;
import java.io.File;
import java.time.format.DateTimeFormatter;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * MainWindow — JavaFX UI replacing the Streamlit app.py.
 *
 * Panels:
 *  - Live Detection  (camera feed)
 *  - Upload & Analyse (video file)
 *  - Alert History   (log of neglect events)
 *  - Settings        (distance/time thresholds, saliency toggle)
 */
public class MainWindow {

    private final Stage stage;
    private final DetectionPipeline pipeline;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();

    // UI nodes
    private ImageView videoView;
    private TextArea  alertLog;
    private Label     statusLabel;
    private Button    startBtn, stopBtn, openFileBtn;
    private CheckBox  saliencyCheck;
    private Spinner<Integer> camIndexSpinner;

    public MainWindow(Stage stage) {
        this.stage    = stage;
        this.pipeline = new DetectionPipeline(new StubYoloEngine());
        pipeline.setOnFrame(this::displayFrame);
        pipeline.setOnAlert(this::handleAlert);
    }

    public void show() {
        stage.setTitle("Object Neglect Detection System  [Java + OpenCV]");
        stage.setScene(buildScene());
        stage.setWidth(1100);
        stage.setHeight(700);
        stage.show();
    }

    // -----------------------------------------------------------------------
    // Scene construction
    // -----------------------------------------------------------------------

    private Scene buildScene() {
        BorderPane root = new BorderPane();
        root.setStyle("-fx-background-color: #0d1117;");

        root.setTop(buildHeader());
        root.setCenter(buildCenterPane());
        root.setRight(buildSidePanel());
        root.setBottom(buildStatusBar());

        return new Scene(root);
    }

    private HBox buildHeader() {
        HBox header = new HBox();
        header.setStyle("-fx-background-color: #161b22; -fx-border-color: #30363d; -fx-border-width: 0 0 1 0;");
        header.setPadding(new Insets(12, 20, 12, 20));
        header.setAlignment(Pos.CENTER_LEFT);
        header.setSpacing(10);

        Label icon  = new Label("🔴");
        icon.setFont(Font.font(22));
        Label title = new Label("Object Neglect Detection System");
        title.setFont(Font.font("Segoe UI", FontWeight.BOLD, 18));
        title.setTextFill(Color.WHITE);

        Label badge = new Label("BTech Final Year Project");
        badge.setStyle("-fx-background-color: #1f6feb; -fx-background-radius: 12; "
                + "-fx-padding: 3 10; -fx-font-size: 11;");
        badge.setTextFill(Color.WHITE);

        header.getChildren().addAll(icon, title, badge);
        return header;
    }

    private SplitPane buildCenterPane() {
        SplitPane split = new SplitPane();
        split.setStyle("-fx-background-color: #0d1117;");

        // Left — video feed
        StackPane videoPane = new StackPane();
        videoPane.setStyle("-fx-background-color: #161b22; -fx-border-color: #30363d; -fx-border-radius: 6;");
        videoPane.setMinWidth(640);

        videoView = new ImageView();
        videoView.setPreserveRatio(true);
        videoView.fitWidthProperty().bind(videoPane.widthProperty().subtract(4));

        Label placeholder = new Label("📷  Camera / Video feed will appear here");
        placeholder.setTextFill(Color.web("#8b949e"));
        placeholder.setFont(Font.font(14));

        videoPane.getChildren().addAll(placeholder, videoView);

        // Right — alert log
        VBox logPane = new VBox(8);
        logPane.setPadding(new Insets(12));
        logPane.setStyle("-fx-background-color: #161b22;");

        Label logTitle = new Label("⚠  Alert Log");
        logTitle.setTextFill(Color.web("#f0883e"));
        logTitle.setFont(Font.font("Segoe UI", FontWeight.BOLD, 14));

        alertLog = new TextArea();
        alertLog.setEditable(false);
        alertLog.setStyle("-fx-control-inner-background: #0d1117; -fx-text-fill: #e6edf3; "
                + "-fx-font-family: 'Consolas'; -fx-font-size: 11;");
        VBox.setVgrow(alertLog, Priority.ALWAYS);

        Button clearBtn = new Button("Clear Log");
        clearBtn.setOnAction(e -> alertLog.clear());
        styleButton(clearBtn, "#21262d", "#8b949e");

        logPane.getChildren().addAll(logTitle, alertLog, clearBtn);

        split.getItems().addAll(videoPane, logPane);
        split.setDividerPositions(0.65);
        return split;
    }

    private VBox buildSidePanel() {
        VBox panel = new VBox(14);
        panel.setPadding(new Insets(16));
        panel.setStyle("-fx-background-color: #161b22; -fx-border-color: #30363d; "
                + "-fx-border-width: 0 0 0 1;");
        panel.setPrefWidth(230);

        // --- Source section ---
        Label srcLabel = new Label("VIDEO SOURCE");
        srcLabel.setTextFill(Color.web("#8b949e"));
        srcLabel.setFont(Font.font("Segoe UI", FontWeight.BOLD, 11));

        Label camLbl = new Label("Camera index:");
        camLbl.setTextFill(Color.web("#c9d1d9"));
        camIndexSpinner = new Spinner<>(0, 10, 0);
        camIndexSpinner.setMaxWidth(Double.MAX_VALUE);
        camIndexSpinner.setStyle("-fx-background-color: #21262d; -fx-text-fill: white;");

        startBtn = new Button("▶  Start Camera");
        startBtn.setMaxWidth(Double.MAX_VALUE);
        styleButton(startBtn, "#238636", "white");
        startBtn.setOnAction(e -> startCamera());

        stopBtn = new Button("⏹  Stop");
        stopBtn.setMaxWidth(Double.MAX_VALUE);
        stopBtn.setDisable(true);
        styleButton(stopBtn, "#da3633", "white");
        stopBtn.setOnAction(e -> stopPipeline());

        openFileBtn = new Button("📂  Open Video File");
        openFileBtn.setMaxWidth(Double.MAX_VALUE);
        styleButton(openFileBtn, "#1f6feb", "white");
        openFileBtn.setOnAction(e -> openVideoFile());

        Separator sep1 = new Separator();
        sep1.setStyle("-fx-background-color: #30363d;");

        // --- Options ---
        Label optLabel = new Label("OPTIONS");
        optLabel.setTextFill(Color.web("#8b949e"));
        optLabel.setFont(Font.font("Segoe UI", FontWeight.BOLD, 11));

        saliencyCheck = new CheckBox("Show Saliency Overlay");
        saliencyCheck.setSelected(true);
        saliencyCheck.setTextFill(Color.web("#c9d1d9"));
        saliencyCheck.setOnAction(e -> pipeline.setShowSaliency(saliencyCheck.isSelected()));

        Separator sep2 = new Separator();
        sep2.setStyle("-fx-background-color: #30363d;");

        // --- Info ---
        Label infoLabel = new Label("HOW IT WORKS");
        infoLabel.setTextFill(Color.web("#8b949e"));
        infoLabel.setFont(Font.font("Segoe UI", FontWeight.BOLD, 11));

        String infoText = "1. YOLOv8 detects persons & bags\n"
                + "2. DeepSORT assigns track IDs\n"
                + "3. Owner-Object distance monitored\n"
                + "4. Alert if bag unattended > 5s\n"
                + "5. Saliency map highlights risk";
        Label info = new Label(infoText);
        info.setTextFill(Color.web("#8b949e"));
        info.setFont(Font.font("Segoe UI", 11));
        info.setWrapText(true);

        panel.getChildren().addAll(
                srcLabel, camLbl, camIndexSpinner, startBtn, stopBtn, openFileBtn,
                sep1, optLabel, saliencyCheck,
                sep2, infoLabel, info);
        return panel;
    }

    private HBox buildStatusBar() {
        HBox bar = new HBox();
        bar.setPadding(new Insets(6, 16, 6, 16));
        bar.setStyle("-fx-background-color: #161b22; -fx-border-color: #30363d; "
                + "-fx-border-width: 1 0 0 0;");
        statusLabel = new Label("Ready");
        statusLabel.setTextFill(Color.web("#8b949e"));
        statusLabel.setFont(Font.font("Segoe UI", 11));
        bar.getChildren().add(statusLabel);
        return bar;
    }

    // -----------------------------------------------------------------------
    // Actions
    // -----------------------------------------------------------------------

    private void startCamera() {
        int idx = camIndexSpinner.getValue();
        setStatus("Opening camera " + idx + "...");
        executor.submit(() -> {
            boolean ok = pipeline.openCamera(idx);
            Platform.runLater(() -> {
                if (ok) {
                    startBtn.setDisable(true);
                    stopBtn.setDisable(false);
                    setStatus("Live camera #" + idx + " running");
                } else {
                    showError("Could not open camera " + idx);
                }
            });
            if (ok) pipeline.start();
        });
    }

    private void openVideoFile() {
        FileChooser fc = new FileChooser();
        fc.setTitle("Select Video File");
        fc.getExtensionFilters().add(
                new FileChooser.ExtensionFilter("Video files", "*.mp4", "*.avi", "*.mkv", "*.mov"));
        File f = fc.showOpenDialog(stage);
        if (f == null) return;
        setStatus("Opening " + f.getName() + "...");
        executor.submit(() -> {
            boolean ok = pipeline.openVideo(f.getAbsolutePath());
            Platform.runLater(() -> {
                if (ok) {
                    startBtn.setDisable(true);
                    stopBtn.setDisable(false);
                    setStatus("Analysing: " + f.getName());
                } else {
                    showError("Could not open video: " + f.getName());
                }
            });
            if (ok) pipeline.start();
        });
    }

    private void stopPipeline() {
        pipeline.stop();
        pipeline.closeSource();
        startBtn.setDisable(false);
        stopBtn.setDisable(true);
        setStatus("Stopped");
    }

    // -----------------------------------------------------------------------
    // Callbacks
    // -----------------------------------------------------------------------

    private void displayFrame(Mat mat) {
        try {
            MatOfByte buf = new MatOfByte();
            Imgcodecs.imencode(".jpg", mat, buf);
            byte[] bytes = buf.toArray();
            Platform.runLater(() ->
                    videoView.setImage(new Image(new ByteArrayInputStream(bytes))));
        } catch (Exception ignored) {}
    }

    private void handleAlert(NeglectAlert alert) {
        String msg = String.format("[%s] ⚠ %s\n",
                alert.getAlertTime().format(DateTimeFormatter.ofPattern("HH:mm:ss")),
                alert);
        Platform.runLater(() -> alertLog.appendText(msg));
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    private void setStatus(String msg) {
        Platform.runLater(() -> statusLabel.setText(msg));
    }

    private void showError(String msg) {
        Platform.runLater(() -> {
            Alert a = new Alert(Alert.AlertType.ERROR, msg, ButtonType.OK);
            a.showAndWait();
        });
    }

    private void styleButton(Button btn, String bg, String fg) {
        btn.setStyle(String.format(
                "-fx-background-color: %s; -fx-text-fill: %s; "
                + "-fx-background-radius: 6; -fx-padding: 6 12; -fx-font-size: 12;", bg, fg));
    }
}
