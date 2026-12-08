from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator


def calibrate_model(model, X_calibration, y_calibration):
    """Fit Platt calibration to an already-trained classifier.

    The original model remains fitted on training data only.
    """
    calibrated = CalibratedClassifierCV(
        estimator=FrozenEstimator(model),
        method="sigmoid",
    )

    calibrated.fit(X_calibration, y_calibration)

    return calibrated
