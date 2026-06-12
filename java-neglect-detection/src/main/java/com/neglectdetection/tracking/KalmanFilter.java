package com.neglectdetection.tracking;

/**
 * KalmanFilter — Java port of deep_sort/kalman_filter.py
 *
 * State vector: [cx, cy, aspect_ratio, height, vx, vy, va, vh]
 *   cx, cy     = bounding box center
 *   a          = aspect ratio (w/h)
 *   h          = height
 *   vx, vy, va, vh = velocities
 *
 * This is the standard constant-velocity linear Kalman filter used in
 * the original DeepSORT paper. The implementation matches the Python
 * version's predict() and update() contract.
 */
public class KalmanFilter {

    private static final int STATE_DIM = 8;   // [cx,cy,a,h, vx,vy,va,vh]
    private static final int MEAS_DIM  = 4;   // [cx,cy,a,h]

    // State transition matrix F (8x8)
    private final double[][] F;

    // Observation matrix H (4x8): H * x = measurement
    private final double[][] H;

    // Process noise covariance Q (8x8)
    private final double[][] Q;

    // Measurement noise covariance R (4x4)
    private final double[][] R;

    // Current state mean (8x1) and covariance (8x8)
    private double[] mean;
    private double[][] covariance;

    public KalmanFilter() {
        F = buildF();
        H = buildH();
        Q = eye(STATE_DIM, 1e-2);
        R = eye(MEAS_DIM, 1e-1);
    }

    // ── Initialise from first detection ──────────────────────────────────

    /**
     * Initialise state from a measurement [cx, cy, a, h].
     * Velocities initialised to 0. Covariance initialised large.
     */
    public void initiate(double[] measurement) {
        mean = new double[STATE_DIM];
        System.arraycopy(measurement, 0, mean, 0, MEAS_DIM);
        // velocities = 0 (already 0 from new array)

        covariance = eye(STATE_DIM, 1.0);
        // Large initial uncertainty for position
        for (int i = 0; i < MEAS_DIM; i++) covariance[i][i] = 10.0;
        // Very large uncertainty for velocity
        for (int i = MEAS_DIM; i < STATE_DIM; i++) covariance[i][i] = 100.0;
    }

    // ── Predict step ──────────────────────────────────────────────────────

    /** Advance state by one time step: mean = F * mean, P = F P F^T + Q */
    public void predict() {
        mean = matVecMul(F, mean);
        double[][] FP  = matMul(F, covariance);
        double[][] Ft  = transpose(F);
        covariance = matAdd(matMul(FP, Ft), Q);
    }

    // ── Update step ───────────────────────────────────────────────────────

    /**
     * Kalman update with new measurement [cx, cy, a, h].
     * Implements the standard:
     *   S = H P H^T + R
     *   K = P H^T S^{-1}
     *   mean = mean + K (z - H mean)
     *   P = (I - K H) P
     */
    public void update(double[] measurement) {
        double[] innov = vecSub(measurement, matVecMul(H, mean)); // z - H*x

        double[][] PHt = matMul(covariance, transpose(H));
        double[][] S   = matAdd(matMul(H, PHt), R);               // H P H^T + R
        double[][] K   = matMul(PHt, inverse4x4(S));               // Kalman gain

        mean = vecAdd(mean, matVecMul(K, innov));

        double[][] KH  = matMul(K, H);
        double[][] IKH = matSub(eye(STATE_DIM, 1.0), KH);
        covariance = matMul(IKH, covariance);
    }

    // ── State extraction ──────────────────────────────────────────────────

    /**
     * Returns current state as BBox in [x1, y1, x2, y2] format.
     * Converts from [cx, cy, a, h] internal representation.
     */
    public double[] getStateLTRB() {
        double cx = mean[0], cy = mean[1], a = mean[2], h = mean[3];
        double w = a * h;
        return new double[]{ cx - w/2, cy - h/2, cx + w/2, cy + h/2 };
    }

    /** Returns raw state mean vector */
    public double[] getMean() { return mean.clone(); }

    // ── Convert measurement formats ───────────────────────────────────────

    /** Convert [x1, y1, x2, y2] → [cx, cy, a, h] (DeepSORT measurement format) */
    public static double[] ltrbToMeasurement(double x1, double y1, double x2, double y2) {
        double cx = (x1 + x2) / 2.0;
        double cy = (y1 + y2) / 2.0;
        double w  = x2 - x1;
        double h  = y2 - y1;
        return new double[]{ cx, cy, w / h, h };
    }

    // ── Matrix utilities ──────────────────────────────────────────────────

    private static double[][] buildF() {
        double[][] f = eye(STATE_DIM, 1.0);
        // Add velocity coupling: position[i] += velocity[i+4]
        for (int i = 0; i < MEAS_DIM; i++) f[i][i + MEAS_DIM] = 1.0;
        return f;
    }

    private static double[][] buildH() {
        double[][] h = new double[MEAS_DIM][STATE_DIM];
        for (int i = 0; i < MEAS_DIM; i++) h[i][i] = 1.0;
        return h;
    }

    private static double[][] eye(int n, double scale) {
        double[][] m = new double[n][n];
        for (int i = 0; i < n; i++) m[i][i] = scale;
        return m;
    }

    private static double[] matVecMul(double[][] A, double[] x) {
        int rows = A.length, cols = x.length;
        double[] result = new double[rows];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result[i] += A[i][j] * x[j];
        return result;
    }

    private static double[][] matMul(double[][] A, double[][] B) {
        int m = A.length, n = B[0].length, k = B.length;
        double[][] C = new double[m][n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                for (int p = 0; p < k; p++)
                    C[i][j] += A[i][p] * B[p][j];
        return C;
    }

    private static double[][] matAdd(double[][] A, double[][] B) {
        double[][] C = new double[A.length][A[0].length];
        for (int i = 0; i < A.length; i++)
            for (int j = 0; j < A[0].length; j++)
                C[i][j] = A[i][j] + B[i][j];
        return C;
    }

    private static double[][] matSub(double[][] A, double[][] B) {
        double[][] C = new double[A.length][A[0].length];
        for (int i = 0; i < A.length; i++)
            for (int j = 0; j < A[0].length; j++)
                C[i][j] = A[i][j] - B[i][j];
        return C;
    }

    private static double[][] transpose(double[][] A) {
        double[][] T = new double[A[0].length][A.length];
        for (int i = 0; i < A.length; i++)
            for (int j = 0; j < A[0].length; j++)
                T[j][i] = A[i][j];
        return T;
    }

    private static double[] vecAdd(double[] a, double[] b) {
        double[] c = new double[a.length];
        for (int i = 0; i < a.length; i++) c[i] = a[i] + b[i];
        return c;
    }

    private static double[] vecSub(double[] a, double[] b) {
        double[] c = new double[a.length];
        for (int i = 0; i < a.length; i++) c[i] = a[i] - b[i];
        return c;
    }

    /**
     * 4×4 matrix inverse using Gaussian elimination.
     * Used for the innovation covariance S = H P H^T + R.
     */
    static double[][] inverse4x4(double[][] A) {
        int n = A.length;
        double[][] aug = new double[n][2 * n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(A[i], 0, aug[i], 0, n);
            aug[i][n + i] = 1.0;
        }
        for (int col = 0; col < n; col++) {
            // Pivot
            int pivot = col;
            for (int row = col + 1; row < n; row++)
                if (Math.abs(aug[row][col]) > Math.abs(aug[pivot][col])) pivot = row;
            double[] tmp = aug[col]; aug[col] = aug[pivot]; aug[pivot] = tmp;

            double d = aug[col][col];
            if (Math.abs(d) < 1e-12) continue; // singular
            for (int j = 0; j < 2 * n; j++) aug[col][j] /= d;

            for (int row = 0; row < n; row++) {
                if (row == col) continue;
                double f = aug[row][col];
                for (int j = 0; j < 2 * n; j++) aug[row][j] -= f * aug[col][j];
            }
        }
        double[][] inv = new double[n][n];
        for (int i = 0; i < n; i++)
            System.arraycopy(aug[i], n, inv[i], 0, n);
        return inv;
    }
}
