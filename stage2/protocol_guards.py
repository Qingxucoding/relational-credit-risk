"""Protocol boundary checks. These are not an OS-level label sandbox."""
import re
from pathlib import Path
import numpy as np


class ProtocolViolation(ValueError):
    pass


PLANNED_COLUMNS = {
    "bureau.DAYS_CREDIT_ENDDATE",
    "previous_application.DAYS_FIRST_DUE",
    "previous_application.DAYS_LAST_DUE_1ST_VERSION",
    "previous_application.DAYS_LAST_DUE",
    "previous_application.DAYS_TERMINATION",
    "installments_payments.DAYS_INSTALMENT",
}
ALLOWED_PREFIXES = ("app__", "bureau__", "bb__", "prev__", "pos__", "cc__", "inst__")


def check_training_scope(requested_indices, allowed_training_indices):
    r = np.asarray(requested_indices, dtype=np.int64)
    a = np.asarray(allowed_training_indices, dtype=np.int64)
    if len(np.unique(r)) != len(r) or not np.isin(r, a).all():
        raise ProtocolViolation("Fit rows must be unique and confined to the active training set.")


def check_predictor_schema(names, source_files=(), source_columns=()):
    for path in source_files:
        if Path(path).name in {"evaluation_coverage.csv", "fold_assignments.csv"}:
            raise ProtocolViolation("Evaluation coverage/fold assignments cannot be predictor sources.")
    for name in list(names) + list(source_columns):
        lower = str(name).lower()
        last = re.split(r"[./]", lower)[-1]
        if ("target" in lower or "isfraud" in lower or last in {"y", "y_train", "y_valid", "label", "labels"}
                or "coverage" in lower or "cohort" in lower or "domain" in lower
                or "breadth" in lower or "row_index" in lower or "outer_fold" in lower
                or "inner_fold" in lower or "_validation_fold" in lower
                or "late_update" in lower or "update_after_t0" in lower
                or "sk_id_" in lower or lower.startswith("eval_")):
            raise ProtocolViolation(f"Forbidden predictor or source column: {name}")
    for name in names:
        if not str(name).startswith(ALLOWED_PREFIXES):
            raise ProtocolViolation(f"Predictor must have an approved source namespace: {name}")


def check_feature_fit(rows, training_rows, names, source_files=(), source_columns=(), y=None):
    if y is not None:
        raise ProtocolViolation("Feature generation, encoding and screening accept X only; no y argument.")
    check_training_scope(rows, training_rows)
    check_predictor_schema(names, source_files, source_columns)


def check_ablation_dependencies(prediction_dependencies, active_sources, join_only_dependencies=()):
    # join_only_dependencies are provenance only. Predictor IDs are still schema-forbidden.
    if not set(prediction_dependencies).issubset(active_sources):
        raise ProtocolViolation("A derived predictor still depends on an ablated source.")


def time_masks(table, values):
    v = np.asarray(values, dtype=float)
    finite = np.isfinite(v)
    if table == "bureau":
        # Missing update dates are quarantined; none were observed in this release.
        return {"predictive_record": finite & (v <= 0)}
    if table in {"bureau_balance", "POS_CASH_balance", "credit_card_balance"}:
        return {"value_record": finite & (v < 0), "marker_only_record": finite & (v == 0)}
    if table == "actual_event":
        return {"observed_event": finite & (v <= 0) & (v != 365243)}
    raise ProtocolViolation(f"Unknown mask table: {table}")


def check_date_role(qualified_column, role):
    if qualified_column in PLANNED_COLUMNS and role != "planned":
        raise ProtocolViolation("A contractual schedule date cannot become an observed-event feature.")


def authorize_labels(requested_rows, purpose, train_rows, inner_validation_rows=(), outer_validation_rows=(), feature_state_frozen=False):
    r = np.asarray(requested_rows, dtype=np.int64)
    if purpose == "estimator_fit":
        check_training_scope(r, train_rows)
    elif purpose in {"early_stopping", "predeclared_candidate_selection"}:
        if len(r) == 0 or not np.isin(r, np.asarray(inner_validation_rows)).all():
            raise ProtocolViolation("Early stopping/selection may read only the active inner-validation labels.")
    elif purpose == "outer_scoring":
        if not feature_state_frozen or len(r) == 0 or not np.isin(r, np.asarray(outer_validation_rows)).all():
            raise ProtocolViolation("Outer labels are released only to scoring after the candidate is frozen.")
    else:
        raise ProtocolViolation("Label use is not authorized for feature generation/encoding/screening.")


def authorize_training(protocol):
    if protocol.get("stage") != 3 or not protocol.get("training_authorized", False):
        raise ProtocolViolation("Stage 2 does not authorize model training.")
