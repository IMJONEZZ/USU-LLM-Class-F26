import numpy as np

from src.calibration import auc, calibration_fit, log_loss


def test_auc_matches_hand_count():
    # Yes scores 0.35 and 0.8, No scores 0.1 and 0.4: 3 of the 4 Yes/No pairs rank right
    assert auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75


def test_auc_ties_count_half():
    assert auc([0, 1], [1.0, 1.0]) == 0.5


def test_log_loss_of_a_coin_flip():
    assert np.isclose(log_loss([1, 0], np.array([0.5, 0.5])), np.log(2))


def test_slope_is_one_when_scores_are_calibrated():
    # at z=+1 the Yes share is sigmoid(1)=0.73 and at z=-1 it is 0.27
    z = np.array([1.0] * 100 + [-1.0] * 100)
    y = np.array([1] * 73 + [0] * 27 + [1] * 27 + [0] * 73)
    intercept, slope = calibration_fit(y, z)
    assert abs(slope - 1) < 0.1 and abs(intercept) < 0.1


def test_slope_is_below_one_when_scores_are_overconfident():
    # scores say +-3 but the Yes shares are still 0.73 and 0.27
    z = np.array([3.0] * 100 + [-3.0] * 100)
    y = np.array([1] * 73 + [0] * 27 + [1] * 27 + [0] * 73)
    assert calibration_fit(y, z)[1] < 0.5
