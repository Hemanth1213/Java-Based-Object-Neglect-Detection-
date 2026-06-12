package com.neglectdetection;

import com.neglectdetection.ui.MainWindow;
import javafx.application.Application;
import javafx.stage.Stage;

/**
 * Main entry point for the Real-Time Object Neglect Detection System.
 *
 * Architecture:
 *  - JavaFX UI (replaces Streamlit)
 *  - OpenCV for video capture and image processing
 *  - DJL (Deep Java Library) for YOLO inference (replaces ultralytics Python)
 *  - Custom DeepSORT-style tracker implemented in Java
 *  - Visual Attention / Saliency maps via OpenCV gradient methods
 */
public class MainApp extends Application {

    @Override
    public void start(Stage primaryStage) throws Exception {
        MainWindow mainWindow = new MainWindow(primaryStage);
        mainWindow.show();
    }

    public static void main(String[] args) {
        launch(args);
    }
}
