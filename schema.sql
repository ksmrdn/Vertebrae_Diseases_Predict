-- History table for app_ortho.py (optional), PostgreSQL. Create once:
--   createdb history_vertebrae
--   psql -d history_vertebrae -f schema.sql
CREATE TABLE IF NOT EXISTS record (
    id                        BIGSERIAL PRIMARY KEY,
    created_at                TIMESTAMPTZ NOT NULL DEFAULT now(),
    name                      VARCHAR(100),
    gender                    VARCHAR(10),
    age                       REAL,
    height                    REAL,
    weight                    REAL,
    job                       VARCHAR(100),
    pelvic_incidence          DOUBLE PRECISION NOT NULL,
    pelvic_tilt               DOUBLE PRECISION NOT NULL,
    lumbar_lordosis           DOUBLE PRECISION NOT NULL,
    sacral_slope              DOUBLE PRECISION NOT NULL,
    pelvic_radius             DOUBLE PRECISION NOT NULL,
    degree_spondylolisthesis  DOUBLE PRECISION NOT NULL,
    predicted_class           VARCHAR(20) NOT NULL,      -- the app's answer (after the safety rule)
    p_hernia                  REAL NOT NULL,
    p_normal                  REAL NOT NULL,
    p_spondylolisthesis       REAL NOT NULL
);
