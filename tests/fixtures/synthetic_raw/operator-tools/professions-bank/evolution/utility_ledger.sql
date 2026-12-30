CREATE TABLE feedback_events (
    id INTEGER PRIMARY KEY,
    utc TEXT,
    run_tag TEXT,
    card_id TEXT,
    verdict TEXT,
    confidence REAL,
    minority_rescued INTEGER,
    propensity REAL
);
INSERT INTO feedback_events VALUES (1, '2026-12-13T10:00:00Z', 'synth_run_01', 'ARCH_AUDITOR::DOM_SYNTH_NET', 'FINDING', 0.88, 1, 0.5);
INSERT INTO feedback_events VALUES (2, '2026-12-14T10:00:00Z', 'synth_run_02', 'ARCH_EXECUTOR::DOM_SYNTH_OPS', 'NOT_MY_LAYER', 0.91, 0, 0.4);
