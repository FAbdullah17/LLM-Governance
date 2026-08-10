"""Tests for SDI-Router signals, calibration, and routing."""

import pytest


class TestActionEntropy:
    def test_unanimous(self):
        pass

    def test_maximum_entropy(self):
        pass

    def test_partial_agreement(self):
        pass


class TestSeverityWeighting:
    def test_no_disagreement(self):
        pass

    def test_allow_block_worst(self):
        """ALLOW↔BLOCK should score higher than WARN↔ESCALATE."""
        pass

    def test_adjacent_lower(self):
        pass


class TestCalibration:
    def test_no_valid_threshold(self):
        pass

    def test_perfect_clusters(self):
        pass

    def test_monotonicity(self):
        pass


class TestTieHandling:
    def test_clear_majority(self):
        pass

    def test_tie_escalates(self):
        pass
