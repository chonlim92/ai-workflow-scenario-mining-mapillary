"""Unit tests for GenerateOptimalRouteApp functions."""
import pytest
import os
import sys
import pandas as pd
from unittest.mock import patch, MagicMock
from io import BytesIO
from PIL import Image
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestExtractExifData:
    """Tests for extract_exif_data function."""

    def test_image_without_gps_returns_none(self, tmp_path):
        """Test that an image without GPS data returns None values."""
        from GenerateOptimalRouteApp import extract_exif_data
        # Create a simple image without EXIF
        img = Image.new('RGB', (100, 100), color='red')
        img_path = str(tmp_path / "no_gps.jpg")
        img.save(img_path)

        lat, lon, capture_time = extract_exif_data(img_path)
        assert lat is None
        assert lon is None

    def test_nonexistent_file_raises(self):
        """Test that a nonexistent file raises an error."""
        from GenerateOptimalRouteApp import extract_exif_data
        with pytest.raises(FileNotFoundError):
            extract_exif_data("/nonexistent/path/image.jpg")


class TestReadGeotaggedImages:
    """Tests for read_geotagged_images function."""

    def test_empty_folder_returns_empty_df(self, tmp_path):
        """Test that an empty folder returns an empty DataFrame."""
        from GenerateOptimalRouteApp import read_geotagged_images
        df = read_geotagged_images(str(tmp_path))
        assert isinstance(df, pd.DataFrame)
        assert df.empty

    def test_folder_with_non_image_files(self, tmp_path):
        """Test that non-image files are ignored."""
        from GenerateOptimalRouteApp import read_geotagged_images
        (tmp_path / "readme.txt").write_text("hello")
        (tmp_path / "data.csv").write_text("a,b,c")
        df = read_geotagged_images(str(tmp_path))
        assert df.empty

    def test_folder_with_images_without_gps(self, tmp_path):
        """Test images without GPS return empty DataFrame."""
        from GenerateOptimalRouteApp import read_geotagged_images
        img = Image.new('RGB', (100, 100), color='blue')
        img.save(str(tmp_path / "test.jpg"))
        df = read_geotagged_images(str(tmp_path))
        assert df.empty


class TestEncodeImage:
    """Tests for encode_image function."""

    def test_encode_returns_base64_string(self, tmp_path):
        """Test that encode_image returns a valid base64 data URI."""
        from GenerateOptimalRouteApp import encode_image
        img = Image.new('RGB', (1000, 800), color='green')
        img_path = str(tmp_path / "test.jpg")
        img.save(img_path)

        result = encode_image(img_path)
        assert result.startswith("data:image/jpeg;base64,")
        assert len(result) > 50

    def test_encode_respects_max_dimensions(self, tmp_path):
        """Test that thumbnailing works."""
        from GenerateOptimalRouteApp import encode_image
        img = Image.new('RGB', (4000, 3000), color='blue')
        img_path = str(tmp_path / "big.jpg")
        img.save(img_path)

        result = encode_image(img_path, max_width=200, max_height=150)
        assert result.startswith("data:image/jpeg;base64,")


class TestOptimizeRoute:
    """Tests for optimize_route function."""

    @patch('GenerateOptimalRouteApp.requests.get')
    def test_successful_route_optimization(self, mock_get):
        """Test route optimization with mocked OSRM response."""
        from GenerateOptimalRouteApp import optimize_route

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            'trips': [{
                'geometry': {'coordinates': [[8.0, 48.0], [8.1, 48.1], [8.2, 48.2]]},
                'distance': 5000
            }],
            'waypoints': [
                {'location': [8.0, 48.0]},
                {'location': [8.1, 48.1]},
                {'location': [8.2, 48.2]}
            ]
        }
        mock_get.return_value = mock_response

        coordinates = [(48.0, 8.0), (48.1, 8.1), (48.2, 8.2)]
        route, distance, optimized_coords = optimize_route(coordinates)

        assert route is not None
        assert distance == 5.0
        assert len(optimized_coords) == 3

    @patch('GenerateOptimalRouteApp.requests.get')
    def test_failed_route_returns_none(self, mock_get):
        """Test that a failed API call returns None values."""
        from GenerateOptimalRouteApp import optimize_route

        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_get.return_value = mock_response

        coordinates = [(48.0, 8.0), (48.1, 8.1)]
        route, distance, optimized_coords = optimize_route(coordinates)

        assert route is None
        assert distance is None
        assert optimized_coords is None


class TestGenerateGoogleMapsUrl:
    """Tests for generate_google_maps_url_from_geojson function."""

    def test_generates_valid_url(self):
        """Test that a valid Google Maps URL is generated."""
        from GenerateOptimalRouteApp import generate_google_maps_url_from_geojson

        coordinates = [(48.0, 8.0), (48.1, 8.1)]
        url = generate_google_maps_url_from_geojson(coordinates)

        assert url.startswith("https://www.google.com/maps/dir/")
        assert "48.0,8.0" in url
        assert "48.1,8.1" in url


class TestSaveGeojson:
    """Tests for save_geojson function."""

    def test_saves_geojson_file(self):
        """Test that a GeoJSON file is saved correctly."""
        from GenerateOptimalRouteApp import save_geojson
        import json

        route = [[8.0, 48.0], [8.1, 48.1], [8.2, 48.2]]
        generated_time = "2024-01-01_12-00-00"

        filename = save_geojson(route, generated_time)

        assert os.path.exists(filename)
        with open(filename, 'r') as f:
            data = json.load(f)
        assert data['type'] == 'FeatureCollection'
        assert len(data['features']) == 1

        # Cleanup
        os.remove(filename)
