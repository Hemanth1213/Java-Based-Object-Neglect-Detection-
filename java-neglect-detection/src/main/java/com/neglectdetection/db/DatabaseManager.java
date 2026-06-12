package com.neglectdetection.db;

import com.neglectdetection.model.NeglectAlert;
import com.zaxxer.hikari.HikariConfig;
import com.zaxxer.hikari.HikariDataSource;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.sql.*;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;

/**
 * DatabaseManager — Java port of backend/db_connection.py
 *
 * Handles:
 *  - HikariCP connection pool (replaces pymysql)
 *  - Schema initialization (mirrors database/schema.sql)
 *  - Alert persistence (INSERT + SELECT for alert history)
 *  - Session tracking
 *
 * Configure via application.properties:
 *   db.url=jdbc:mysql://localhost:3306/neglect_detection
 *   db.username=root
 *   db.password=yourpassword
 */
public class DatabaseManager implements AutoCloseable {

    private static final Logger log = LoggerFactory.getLogger(DatabaseManager.class);

    private final HikariDataSource dataSource;

    // ── Constructor ───────────────────────────────────────────────────────

    public DatabaseManager(String jdbcUrl, String username, String password) {
        HikariConfig config = new HikariConfig();
        config.setJdbcUrl(jdbcUrl);
        config.setUsername(username);
        config.setPassword(password);
        config.setMaximumPoolSize(10);
        config.setMinimumIdle(2);
        config.setConnectionTimeout(30_000);
        config.setIdleTimeout(600_000);
        config.setMaxLifetime(1_800_000);
        config.addDataSourceProperty("cachePrepStmts", "true");
        config.addDataSourceProperty("prepStmtCacheSize", "250");

        dataSource = new HikariDataSource(config);
        log.info("Database connection pool initialized: {}", jdbcUrl);
    }

    // ── Schema initialisation ─────────────────────────────────────────────

    /**
     * Create tables if they don't exist.
     * Mirrors database/schema.sql.
     */
    public void initSchema() throws SQLException {
        try (Connection conn = dataSource.getConnection();
             Statement stmt = conn.createStatement()) {

            // Users table
            stmt.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id          INT AUTO_INCREMENT PRIMARY KEY,
                    email       VARCHAR(255) UNIQUE NOT NULL,
                    password    VARCHAR(255) NOT NULL,
                    role        VARCHAR(50) DEFAULT 'user',
                    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """);

            // Detection sessions
            stmt.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id          INT AUTO_INCREMENT PRIMARY KEY,
                    user_id     INT,
                    source_type VARCHAR(50),  -- 'webcam', 'video', 'rtsp'
                    source_path VARCHAR(500),
                    started_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    ended_at    TIMESTAMP NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
            """);

            // Neglect alerts
            stmt.execute("""
                CREATE TABLE IF NOT EXISTS neglect_alerts (
                    id              INT AUTO_INCREMENT PRIMARY KEY,
                    session_id      INT,
                    object_id       INT,
                    object_class    VARCHAR(50),
                    owner_person_id INT,
                    distance_px     DOUBLE,
                    elapsed_sec     DOUBLE,
                    severity        VARCHAR(20),
                    frame_number    BIGINT,
                    alerted_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                )
            """);

            // Default admin user (mirrors backend/auth.py)
            stmt.execute("""
                INSERT IGNORE INTO users (email, password, role)
                VALUES ('admin@neglectsystem.com',
                        '$2a$10$placeholder_bcrypt_hash',
                        'admin')
            """);

            log.info("Database schema initialized.");
        }
    }

    // ── Session management ────────────────────────────────────────────────

    public int createSession(int userId, String sourceType, String sourcePath)
            throws SQLException {
        String sql = "INSERT INTO sessions (user_id, source_type, source_path) VALUES (?,?,?)";
        try (Connection c = dataSource.getConnection();
             PreparedStatement ps = c.prepareStatement(sql, Statement.RETURN_GENERATED_KEYS)) {
            ps.setInt(1, userId);
            ps.setString(2, sourceType);
            ps.setString(3, sourcePath);
            ps.executeUpdate();
            try (ResultSet rs = ps.getGeneratedKeys()) {
                return rs.next() ? rs.getInt(1) : -1;
            }
        }
    }

    public void endSession(int sessionId) throws SQLException {
        String sql = "UPDATE sessions SET ended_at = NOW() WHERE id = ?";
        try (Connection c = dataSource.getConnection();
             PreparedStatement ps = c.prepareStatement(sql)) {
            ps.setInt(1, sessionId);
            ps.executeUpdate();
        }
    }

    // ── Alert persistence ─────────────────────────────────────────────────

    /**
     * Persist a NeglectAlert to database.
     * Called from DetectionPipeline alert listener.
     */
    public void saveAlert(NeglectAlert alert, int sessionId, long frameNumber)
            throws SQLException {
        String sql = """
            INSERT INTO neglect_alerts
                (session_id, object_id, object_class, owner_person_id,
                 distance_px, elapsed_sec, severity, frame_number)
            VALUES (?,?,?,?,?,?,?,?)
        """;
        try (Connection c = dataSource.getConnection();
             PreparedStatement ps = c.prepareStatement(sql)) {
            ps.setInt   (1, sessionId);
            ps.setInt   (2, alert.objectId);
            ps.setString(3, alert.objectClass);
            ps.setInt   (4, alert.ownerId);
            ps.setDouble(5, alert.distancePixels);
            ps.setDouble(6, alert.elapsedSeconds);
            ps.setString(7, alert.getSeverity());
            ps.setLong  (8, frameNumber);
            ps.executeUpdate();
            log.debug("Alert saved to DB: object={} session={}", alert.objectId, sessionId);
        }
    }

    /** Retrieve all alerts for a session (for the history dashboard). */
    public List<NeglectAlert> getSessionAlerts(int sessionId) throws SQLException {
        String sql = """
            SELECT object_id, owner_person_id, elapsed_sec, distance_px, object_class
            FROM neglect_alerts
            WHERE session_id = ?
            ORDER BY alerted_at DESC
        """;
        List<NeglectAlert> alerts = new ArrayList<>();
        try (Connection c = dataSource.getConnection();
             PreparedStatement ps = c.prepareStatement(sql)) {
            ps.setInt(1, sessionId);
            try (ResultSet rs = ps.executeQuery()) {
                while (rs.next()) {
                    alerts.add(new NeglectAlert(
                        rs.getInt("object_id"),
                        rs.getInt("owner_person_id"),
                        rs.getDouble("elapsed_sec"),
                        rs.getDouble("distance_px"),
                        rs.getString("object_class")
                    ));
                }
            }
        }
        return alerts;
    }

    // ── Authentication ────────────────────────────────────────────────────

    /**
     * Look up user by email and return their hashed password for BCrypt check.
     * Mirrors backend/auth.py authenticate().
     */
    public String getPasswordHash(String email) throws SQLException {
        String sql = "SELECT password FROM users WHERE email = ?";
        try (Connection c = dataSource.getConnection();
             PreparedStatement ps = c.prepareStatement(sql)) {
            ps.setString(1, email);
            try (ResultSet rs = ps.executeQuery()) {
                return rs.next() ? rs.getString("password") : null;
            }
        }
    }

    // ── Cleanup ───────────────────────────────────────────────────────────

    @Override
    public void close() {
        if (dataSource != null && !dataSource.isClosed()) {
            dataSource.close();
            log.info("Database connection pool closed.");
        }
    }
}
