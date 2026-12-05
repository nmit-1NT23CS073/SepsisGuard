-- ============================================================
-- SEPSISGUARD: FINAL TEMPORAL MODEL DATASET
-- MIMIC-IV v3.1
--
-- Observation: 6 hours
-- Prediction horizon: next 6 hours
-- Temporal resolution: hourly (6 rows per window)
-- Patient-level train / validation / test split
--
-- Output: one row per prediction-window hour
-- Label: 1 = sepsis in next 6 hours; 0 = no sepsis
--
-- READ ONLY: no source data is modified.
-- ============================================================

WITH

-- ------------------------------------------------------------
-- 1. Adult ICU stays with at least 12 hours of observation
-- ------------------------------------------------------------

adult_icu AS (
    SELECT
        i.subject_id,
        i.hadm_id,
        i.stay_id,
        i.intime,
        i.outtime,
        DATETIME_DIFF(i.outtime, i.intime, MINUTE) AS stay_minutes
    FROM `physionet-data.mimiciv_3_1_icu.icustays` i
    INNER JOIN `physionet-data.mimiciv_3_1_hosp.patients` p
        ON i.subject_id = p.subject_id
    WHERE p.anchor_age >= 18
      AND i.intime IS NOT NULL
      AND i.outtime IS NOT NULL
      AND DATETIME_DIFF(i.outtime, i.intime, MINUTE) >= 720
),

-- ------------------------------------------------------------
-- 2. Identify suspected infection + SOFA >= 2 events
-- ------------------------------------------------------------

ranked_events AS (
    SELECT
        soi.subject_id,
        soi.hadm_id,
        soi.stay_id,
        s.endtime AS event_time,
        soi.suspected_infection,
        soi.suspected_infection_time,
        soi.antibiotic_time,
        soi.culture_time,

        ROW_NUMBER() OVER (
            PARTITION BY soi.stay_id
            ORDER BY
                soi.suspected_infection_time,
                soi.antibiotic_time,
                soi.culture_time,
                s.endtime
        ) AS event_rank

    FROM `physionet-data.mimiciv_3_1_derived.suspicion_of_infection` soi
    INNER JOIN `physionet-data.mimiciv_3_1_derived.sofa` s
        ON soi.stay_id = s.stay_id
    WHERE soi.suspected_infection_time IS NOT NULL
      AND s.sofa_24hours >= 2
      AND s.endtime BETWEEN
          DATETIME_SUB(
              soi.suspected_infection_time,
              INTERVAL 48 HOUR
          )
          AND DATETIME_ADD(
              soi.suspected_infection_time,
              INTERVAL 24 HOUR
          )
),

selected_events AS (
    SELECT
        subject_id,
        hadm_id,
        stay_id,
        event_time
    FROM ranked_events
    WHERE event_rank = 1
      AND suspected_infection = 1
),

-- ------------------------------------------------------------
-- 3. Positive prediction windows
-- ------------------------------------------------------------

positive_windows AS (
    SELECT
        i.subject_id,
