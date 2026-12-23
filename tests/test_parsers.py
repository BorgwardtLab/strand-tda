"""Tests for input format parsers."""

import numpy as np
import pytest

from strand._parsers import parse_diagram, _detect_format


class TestDetectFormat:
    """Tests for format auto-detection."""
    
    def test_detect_gudhi(self, sample_gudhi_diagram):
        assert _detect_format(sample_gudhi_diagram) == "gudhi"
    
    def test_detect_ripser(self, sample_ripser_diagram):
        assert _detect_format(sample_ripser_diagram) == "ripser"
    
    def test_detect_giotto(self, sample_giotto_diagram):
        assert _detect_format(sample_giotto_diagram) == "giotto"
    
    def test_detect_unknown_raises(self):
        with pytest.raises(ValueError, match="Could not detect format"):
            _detect_format("invalid")


class TestParseDiagram:
    """Tests for diagram parsing."""
    
    def test_parse_gudhi(self, sample_gudhi_diagram):
        parsed = parse_diagram(sample_gudhi_diagram, format="gudhi")
        
        assert 0 in parsed
        assert 1 in parsed
        assert parsed[0].shape == (3, 2)
        assert parsed[1].shape == (3, 2)
        
        # Check values
        assert parsed[0][0, 0] == 0.0  # birth
        assert parsed[0][0, 1] == 0.5  # death
    
    def test_parse_ripser(self, sample_ripser_diagram):
        parsed = parse_diagram(sample_ripser_diagram, format="ripser")
        
        assert 0 in parsed
        assert 1 in parsed
        assert parsed[0].shape == (3, 2)
        assert parsed[1].shape == (3, 2)
    
    def test_parse_giotto(self, sample_giotto_diagram):
        parsed = parse_diagram(sample_giotto_diagram, format="giotto")
        
        assert 0 in parsed
        assert 1 in parsed
        assert parsed[0].shape == (3, 2)
        assert parsed[1].shape == (3, 2)
    
    def test_parse_auto(self, sample_gudhi_diagram, sample_ripser_diagram):
        # Should auto-detect and parse correctly
        parsed_gudhi = parse_diagram(sample_gudhi_diagram, format="auto")
        parsed_ripser = parse_diagram(sample_ripser_diagram, format="auto")
        
        assert 0 in parsed_gudhi
        assert 0 in parsed_ripser
    
    def test_all_formats_equivalent(
        self, sample_gudhi_diagram, sample_ripser_diagram, sample_giotto_diagram
    ):
        """All formats should produce equivalent parsed output."""
        parsed_gudhi = parse_diagram(sample_gudhi_diagram)
        parsed_ripser = parse_diagram(sample_ripser_diagram)
        parsed_giotto = parse_diagram(sample_giotto_diagram)
        
        # H0 should have same finite values
        h0_gudhi = parsed_gudhi[0][np.isfinite(parsed_gudhi[0][:, 1])]
        h0_ripser = parsed_ripser[0][np.isfinite(parsed_ripser[0][:, 1])]
        h0_giotto = parsed_giotto[0][np.isfinite(parsed_giotto[0][:, 1])]
        
        np.testing.assert_array_almost_equal(h0_gudhi, h0_ripser)
        np.testing.assert_array_almost_equal(h0_gudhi, h0_giotto)
        
        # H1 should be identical
        np.testing.assert_array_almost_equal(parsed_gudhi[1], parsed_ripser[1])
        np.testing.assert_array_almost_equal(parsed_gudhi[1], parsed_giotto[1])
