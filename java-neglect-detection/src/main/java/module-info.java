module com.neglectdetection {
    requires javafx.controls;
    requires javafx.fxml;
    requires org.opencv;
    requires ai.djl.api;
    requires ai.djl.pytorch_engine;
    requires ai.djl.onnxruntime_engine;
    requires com.google.gson;
    requires org.slf4j;

    opens com.neglectdetection to javafx.graphics;
    opens com.neglectdetection.ui to javafx.fxml;
    exports com.neglectdetection;
}
