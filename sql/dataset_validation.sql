
-- ============================================================
-- SEPSISGUARD: TEMPORAL DATASET VALIDATION
-- MIMIC-IV v3.1
-- Read-only validation of generated dataset
-- ============================================================

WITH window_summary AS (
    SELECT
        window_id,
        subject_id,
        dataset_split,
        label,
        COUNT(*) AS hourly_rows,
        COUNT(DISTINCT hour_index) AS distinct_hours,
        MIN(hour_index) AS minimum_hour,
        MAX(hour_index) AS maximum_hour
    FROM final_dataset
    GROUP BY window_id, subject_id, dataset_split, label
)

SELECT
    COUNT(*) AS total_windows,
    SUM(hourly_rows) AS total_hourly_rows,

    COUNTIF(
        hourly_rows = 6
        AND distinct_hours = 6
        AND minimum_hour = 0
        AND maximum_hour = 5
    ) AS valid_six_hour_windows,

    COUNTIF(
        hourly_rows != 6
        OR distinct_hours != 6
        OR minimum_hour != 0
        OR maximum_hour != 5
    ) AS invalid_windows,

    COUNTIF(label = 1) AS positive_windows,
    COUNTIF(label = 0) AS negative_windows,

    COUNTIF(dataset_split = 'train') AS train_windows,
    COUNTIF(dataset_split = 'validation') AS validation_windows,
    COUNTIF(dataset_split = 'test') AS test_windows

FROM window_summary;
