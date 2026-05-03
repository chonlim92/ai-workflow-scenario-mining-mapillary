"""Unit tests for WorkflowApp functions."""
import pytest
import os
import sys
import pandas as pd
from unittest.mock import patch, MagicMock
from PIL import Image
import tempfile
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Mock streamlit before importing WorkflowApp to avoid set_page_config issues
sys.modules['streamlit'] = MagicMock()
sys.modules['streamlit.components'] = MagicMock()
sys.modules['streamlit.components.v1'] = MagicMock()
sys.modules['streamlit_folium'] = MagicMock()
sys.modules['mapillary'] = MagicMock()
sys.modules['mapillary.interface'] = MagicMock()
sys.modules['metadata_writer'] = MagicMock()
sys.modules['model'] = MagicMock()

from WorkflowApp import search_images_clip, read_geotagged_images, optimize_route, generate_google_maps_url, save_geojson, encode_image


class TestSearchImagesClip:
    """Tests for the CLIP image search function."""

    def test_empty_image_list_returns_empty(self):
        """Test that an empty image list returns empty results."""
        mock_model = MagicMock()
        mock_processor = MagicMock()
        device = torch.device("cpu")

        result_images, result_probs = search_images_clip(
            "test prompt", [], 25, mock_model, mock_processor, device
        )
        assert result_images == []
        assert result_probs == []

    def test_invalid_image_paths_skipped(self, tmp_path):
        """Test that invalid image paths are gracefully skipped."""
        mock_model = MagicMock()
        mock_processor = MagicMock()
        device = torch.device("cpu")

        result_images, result_probs = search_images_clip(
            "test", ["/nonexistent/img.jpg"], 25, mock_model, mock_processor, device
        )
        assert result_images == []
        assert result_probs == []


class TestReadGeotaggedImagesFromPaths:
    """Tests for read_geotagged_images function in WorkflowApp."""

    def test_empty_list_returns_empty_df(self):
        """Test that empty path list returns empty DataFrame."""
        df = read_geotagged_images([])
        assert isinstance(df, pd.DataFrame)
        assert df.empty

    def test_non_image_paths_ignored(self, tmp_path):
        """Test that non-image file extensions are ignored."""
        txt_file = str(tmp_path / "test.txt")
        with open(txt_file, 'w') as f:
            f.write("hello")
        df = read_geotagged_images([txt_file])
        assert df.empty

    def test_images_without_gps_excluded(self, tmp_path):
        """Test that images without GPS data are excluded."""
        img = Image.new('RGB', (100, 100), color='red')
        img_path = str(tmp_path / "no_gps.jpg")
        img.save(img_path)
        df = read_geotagged_images([img_path])
        assert df.empty


class TestOptimizeRoute:
    """Tests for optimize_route function in WorkflowApp."""

    @patch('requests.get')
    def test_successful_optimization(self, mock_get):
        """Test successful route optimization."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            'trips': [{
                'geometry': {'coordinates': [[8.0, 48.0], [8.1, 48.1]]},
                'distance': 10000
            }],
            'waypoints': [
                {'location': [8.0, 48.0]},
                {'location': [8.1, 48.1]}
            ]
        }
        mock_get.return_value = mock_response

        route, distance, coords = optimize_route([(48.0, 8.0), (48.1, 8.1)])
        assert route == [[8.0, 48.0], [8.1, 48.1]]
        assert distance == 10.0
        assert len(coords) == 2

    @patch('requests.get')
    def test_failed_optimization(self, mock_get):
        """Test failed route optimization returns None."""
        mock_response = MagicMock()
        mock_response.status_code = 503
        mock_get.return_value = mock_response

        route, distance, coords = optimize_route([(48.0, 8.0)])
        assert route is None
        assert distance is None
        assert coords is None


class TestGenerateGoogleMapsUrl:
    """Tests for generate_google_maps_url function."""

    def test_url_format(self):
        """Test Google Maps URL format."""
        url = generate_google_maps_url([(48.0, 8.0), (48.1, 8.1)])
        assert "https://www.google.com/maps/dir/" in url
        assert "48.0,8.0" in url
        assert "48.1,8.1" in url

    def test_single_coordinate(self):
        """Test URL with single coordinate."""
        url = generate_google_maps_url([(48.5, 9.0)])
        assert "48.5,9.0" in url


class TestSaveGeojson:
    """Tests for save_geojson function in WorkflowApp."""

    def test_creates_geojson_file(self):
        """Test that a valid GeoJSON file is created."""
        import json

        route = [[8.0, 48.0], [8.1, 48.1]]
        filename = save_geojson(route, "2024-01-01_00-00-00")

        assert os.path.exists(filename)
        with open(filename, 'r') as f:
            data = json.load(f)
        assert data['type'] == 'FeatureCollection'
        assert data['features'][0]['geometry']['type'] == 'LineString'

        os.remove(filename)


class TestEncodeImage:
    """Tests for encode_image in WorkflowApp."""

    def test_returns_base64_data_uri(self, tmp_path):
        """Test encoding returns valid data URI."""
        img = Image.new('RGB', (500, 500), color='yellow')
        img_path = str(tmp_path / "test.jpg")
        img.save(img_path)

        result = encode_image(img_path)
        assert result.startswith("data:image/jpeg;base64,")
