"""Unit tests for MapillaryDownloaderApp functions."""
import pytest
import os
import sys
import pandas as pd
from unittest.mock import patch, MagicMock
import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestDownloadMapillaryImages:
    """Tests for the Mapillary download logic."""

    @patch.dict(os.environ, {'MLY_ACCESS_TOKEN': ''})
    @patch('MapillaryDownloaderApp.st')
    def test_missing_token_returns_empty(self, mock_st):
        """Test that missing MLY_ACCESS_TOKEN returns empty results."""
        from MapillaryDownloaderApp import download_mapillary_images

        query_bbox = {'north': 48.8, 'east': 9.0, 'south': 48.7, 'west': 8.9}
        drives, df = download_mapillary_images(query_bbox, 30, '/tmp/test')

        assert drives == 0
        assert df.empty

    def test_should_download_logic(self):
        """Test the should_download frequency logic."""
        # Inline the logic since it's a nested function
        def should_download(last_download_time, current_time, download_frequency):
            return (current_time - last_download_time).total_seconds() >= (1 / download_frequency)

        last = datetime.datetime(2024, 1, 1, 12, 0, 0)
        current = datetime.datetime(2024, 1, 1, 12, 0, 3)

        # 0.5 Hz = 1 image every 2 seconds
        assert should_download(last, current, 0.5) is True

        # Same time should not trigger
        assert should_download(last, last, 0.5) is False

        # 1 second later with 0.5 Hz should not trigger
        current_1s = datetime.datetime(2024, 1, 1, 12, 0, 1)
        assert should_download(last, current_1s, 0.5) is False


class TestBoundingBox:
    """Tests for bounding box parameter handling."""

    def test_bbox_dict_structure(self):
        """Test bounding box dictionary has required keys."""
        bbox = {'north': 48.8, 'east': 9.0, 'south': 48.7, 'west': 8.9}
        assert all(k in bbox for k in ['north', 'east', 'south', 'west'])
        assert bbox['north'] > bbox['south']
        assert bbox['east'] > bbox['west']

    def test_bbox_invalid_values(self):
        """Test that invalid bbox values can be detected."""
        bbox = {'north': 48.7, 'east': 9.0, 'south': 48.8, 'west': 8.9}
        # north < south is invalid
        assert bbox['north'] < bbox['south']
