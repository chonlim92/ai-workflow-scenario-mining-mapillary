# Chong Kiat Lim

import streamlit as st
import datetime
import requests
import json
import pandas as pd
import concurrent.futures
import math
import os
import sys
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter, Retry
import mapillary.interface as mly
import metadata_writer as writer
from model import PictureType
import folium
import folium.plugins as plugins
from streamlit_folium import st_folium, folium_static
import streamlit.components.v1 as components
import warnings
from urllib3.exceptions import InsecureRequestWarning
from PIL import Image
from io import BytesIO
import base64
import exifread
import geojson
from folium import IFrame
from folium.plugins import Fullscreen
import htmlmin
import zipfile
import torch
from transformers import CLIPProcessor, CLIPModel

# Configuration
title = "AI Workflow: Scenario Mining from Mapillary"

# Suppress warnings
warnings.simplefilter('ignore', InsecureRequestWarning)

# Load environment variables
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))


# ============================================================
# STEP 1: MAPILLARY IMAGE DOWNLOAD
# ============================================================

def download_mapillary_images(query_bbox, n_days_buffer, destination, image_limit_per_drive=1000000, max_workers=32, overwrite=True, download_frequency=0.5):
    """Download images from Mapillary within a bounding box."""
    MLY_ACCESS_TOKEN = os.getenv('MLY_ACCESS_TOKEN')
    if not MLY_ACCESS_TOKEN:
        st.error('MLY_ACCESS_TOKEN not set. Please configure it in the .env file.')
        return 0, pd.DataFrame()
    mly.set_access_token(MLY_ACCESS_TOKEN)

    header = {'Authorization': 'OAuth {}'.format(MLY_ACCESS_TOKEN)}

    session = requests.Session()
    retries_strategies = Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=[429, 502, 503, 504],
    )
    session.mount('https://', HTTPAdapter(max_retries=retries_strategies))

    def get_image_data_from_sequences(sequences_id, mly_header, image_limit_per_drive, max_workers):
        for i, sequence_id in enumerate(sequences_id):
            url = 'https://graph.mapillary.com/image_ids?sequence_id={}'.format(sequence_id)
            r = requests.get(url, headers=header, timeout=10)
            data = r.json()
            if data.get('data') == []:
                continue
            image_ids = data['data']
            total_image = len(image_ids)

            if image_limit_per_drive >= 150:
                max_workers_ = max_workers
            else:
                max_workers_ = math.ceil(max_workers / 10)

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers_) as executor:
                future_to_url = {}
                for x in range(0, total_image):
                    image_id = image_ids[x]['id']
                    future_to_url[executor.submit(get_single_image_data, image_id, mly_header)] = image_id
                for future in concurrent.futures.as_completed(future_to_url):
                    image_data = future.result()
                    image_data['sequence_id'] = sequence_id
                    yield image_data

    def get_single_image_data(image_id, mly_header):
        req_url = 'https://graph.mapillary.com/{}?fields=creator,thumb_original_url,altitude,make,model,camera_type,captured_at,compass_angle,geometry,exif_orientation,sequence'.format(image_id)
        r = session.get(req_url, headers=mly_header, timeout=10)
        data = r.json()
        return data

    def write_exif(picture, img_metadata):
        with writer.Writer(picture) as image:
            image.add_artist(img_metadata)
            image.add_camera_make(img_metadata)
            image.add_camera_model(img_metadata)
            image.add_datetimeoriginal(img_metadata)
            image.add_lat_lon(img_metadata)
            image.add_altitude(img_metadata)
            image.add_direction(img_metadata)
            image.add_img_projection(img_metadata)
            image.add_comment(img_metadata)
            image.apply()
            updated_image = image.get_Bytes()
        return updated_image

    def download(url, filepath, metadata=None):
        with open(str(filepath), "wb") as f:
            r = session.get(url, stream=True, timeout=10)
            image = write_exif(r.content, metadata)
            f.write(image)
        return filepath

    def should_download(last_download_time, current_time, download_frequency):
        return (current_time - last_download_time).total_seconds() >= (1 / download_frequency)

    data_df = pd.json_normalize(json.loads(pd.DataFrame.from_dict(json.loads(mly.images_in_bbox(bbox=query_bbox, min_captured_at=f'{str((datetime.datetime.now() - datetime.timedelta(days=n_days_buffer)).date())}T00:00:00', max_captured_at=f'{str((datetime.datetime.now()).date())}T00:00:00'))).to_json(orient="records")))
    if len(data_df) > 0:
        data_df = data_df.sort_values(by=['features.properties.captured_at'], ascending=False).drop_duplicates(subset=["features.properties.sequence_id"], keep='first')

    sequence_ids = []
    if len(data_df) > 0:
        sequence_ids = list(data_df['features.properties.sequence_id'])
    images_data = []

    for sequence_id in sequence_ids:
        for i, image_data in enumerate(get_image_data_from_sequences([sequence_id], header, image_limit_per_drive, max_workers)):
            if image_limit_per_drive is not None and i >= image_limit_per_drive:
                break
            if 'error' in image_data:
                st.error("Something went wrong! Please check your token and/or your connection.")
                return 0, pd.DataFrame()
            images_data.append(image_data)

    last_download_times = {}
    latitudes = []
    longitudes = []
    image_paths = []
    drive_ids = []
    driven_times = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_image_data = {}
        for i, image_data in enumerate(images_data):
            sequence_id = image_data['sequence_id']
            current_time = datetime.datetime.utcfromtimestamp(int(image_data['captured_at']) / 1000)

            if sequence_id not in last_download_times:
                last_download_times[sequence_id] = datetime.datetime.min

            if should_download(last_download_times[sequence_id], current_time, download_frequency):
                last_download_times[sequence_id] = current_time

                path_destination = os.path.join(destination, current_time.strftime('%Y-%m-%d') + '_' + sequence_id)
                if not os.path.exists(path_destination):
                    os.makedirs(path_destination)

                date_time_image_filename = current_time.strftime('%Y-%m-%d_%HH%Mmn%Ss%f')[:-3] + '_' + str(image_data['geometry']['coordinates'][1]) + '_' + str(image_data['geometry']['coordinates'][0]) + '.jpg'
                path = os.path.join(path_destination, date_time_image_filename)

                img_metadata = writer.PictureMetadata(
                    capture_time=current_time,
                    artist=image_data['creator']['username'],
                    camera_make=image_data['make'],
                    camera_model=image_data['model'],
                    longitude=image_data['geometry']['coordinates'][0],
                    latitude=image_data['geometry']['coordinates'][1],
                    picture_type=PictureType("equirectangular") if image_data.get('camera_type') in ('spherical', 'equirectangular') else PictureType("flat"),
                    direction=image_data['compass_angle'],
                    altitude=image_data['altitude'],
                    sequence_id=current_time.strftime('%Y-%m-%d') + '_' + sequence_id
                )

                image_exists = os.path.exists(path)
                if not overwrite and image_exists:
                    continue

                future_to_image_data[executor.submit(download, url=image_data['thumb_original_url'], filepath=path, metadata=img_metadata)] = image_data

        for future in concurrent.futures.as_completed(future_to_image_data):
            image_data = future_to_image_data[future]
            image_path = future.result()
            latitudes.append(image_data['geometry']['coordinates'][1])
            longitudes.append(image_data['geometry']['coordinates'][0])
            image_paths.append(image_path)
            drive_ids.append(image_data['sequence_id'])
            driven_times.append(datetime.datetime.utcfromtimestamp(int(image_data['captured_at']) / 1000))

    image_df = pd.DataFrame({
        'latitude': latitudes,
        'longitude': longitudes,
        'image_path': image_paths,
        'drive_ids': drive_ids,
        'driven_time': driven_times
    })

    return len(sequence_ids), image_df


# ============================================================
# STEP 2: GENERATIVE AI IMAGE MINING (CLIP)
# ============================================================

@st.cache_resource
def load_clip_model():
    """Load the CLIP model and processor."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = os.environ.get("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    return model, processor, device


def search_images_clip(prompt, image_paths, threshold, model, processor, device):
    """Search images using CLIP model with natural language prompt."""
    images = []
    valid_paths = []
    for img_path in image_paths:
        try:
            image = Image.open(img_path)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            images.append(image)
            valid_paths.append(img_path)
        except Exception:
            continue

    if not images:
        return [], []

    inputs = processor(text=[prompt], images=images, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits_per_image = outputs.logits_per_image
    probs = logits_per_image.softmax(dim=0)

    sorted_indices = torch.argsort(probs.squeeze(), descending=True).tolist()
    if isinstance(sorted_indices, int):
        sorted_indices = [sorted_indices]

    filtered_images = []
    filtered_probs = []
    for i in sorted_indices:
        if i < len(valid_paths):
            probability = probs.squeeze()[i].item() * 100
            if probability >= threshold:
                filtered_images.append(valid_paths[i])
                filtered_probs.append(probability)

    return filtered_images, filtered_probs


# ============================================================
# STEP 3: OPTIMAL ROUTE GENERATION
# ============================================================

def extract_exif_data(image_path):
    """Extract GPS and time data from image EXIF."""
    with open(image_path, 'rb') as image_file:
        tags = exifread.process_file(image_file)
        lat = lon = capture_time = None
        if 'GPS GPSLatitude' in tags and 'GPS GPSLongitude' in tags:
            lat = tags['GPS GPSLatitude'].values
            lon = tags['GPS GPSLongitude'].values
            lat = float(lat[0]) + float(lat[1]) / 60 + float(lat[2]) / 3600
            lon = float(lon[0]) + float(lon[1]) / 60 + float(lon[2]) / 3600
            if tags['GPS GPSLatitudeRef'].values != 'N':
                lat = -lat
            if tags['GPS GPSLongitudeRef'].values != 'E':
                lon = -lon
        if 'EXIF DateTimeOriginal' in tags:
            capture_time = str(tags['EXIF DateTimeOriginal'])
            capture_time = capture_time.replace(":", "-", 2).replace(" ", "T").replace("T", " ", 1)
        return lat, lon, capture_time


def read_geotagged_images(image_paths):
    """Read geotag info from a list of image file paths."""
    data = []
    for file_path in image_paths:
        if file_path.lower().endswith(('jpg', 'jpeg', 'png')):
            lat, lon, capture_time = extract_exif_data(file_path)
            if lat and lon:
                data.append({
                    'lat': lat,
                    'lon': lon,
                    'capture_time': capture_time,
                    'file_name': os.path.basename(file_path),
                    'file_path': file_path
                })
    df = pd.DataFrame(data)
    return df


def encode_image(image_path, max_width=800, max_height=600):
    """Encode image to base64 for map popup display."""
    with Image.open(image_path) as img:
        img.thumbnail((max_width, max_height))
        buffered = BytesIO()
        img.save(buffered, format="JPEG")
        encoded_string = base64.b64encode(buffered.getvalue()).decode('utf-8')
    return f"data:image/jpeg;base64,{encoded_string}"


def optimize_route(coordinates):
    """Optimize route using OSRM."""
    base_url = "http://router.project-osrm.org/trip/v1/driving/"
    coords_str = ";".join([f"{lon},{lat}" for lat, lon in coordinates])
    url = f"{base_url}{coords_str}?overview=full&geometries=geojson"

    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        route = data['trips'][0]['geometry']['coordinates']
        distance = data['trips'][0]['distance'] / 1000
        optimized_order = data['waypoints']
        optimized_coordinates = [(wp['location'][1], wp['location'][0]) for wp in optimized_order]
        return route, distance, optimized_coordinates
    else:
        return None, None, None


def generate_google_maps_url(coordinates):
    """Generate Google Maps directions URL."""
    base_url = "https://www.google.com/maps/dir/"
    coords_str = "/".join([f"{lat},{lon}" for lat, lon in coordinates])
    return f"{base_url}{coords_str}"


def save_geojson(route, generated_time):
    """Save route as GeoJSON file."""
    os.makedirs('temp_files/temp_geojson', exist_ok=True)
    filename = f"temp_files/temp_geojson/scenario_route_{generated_time}.geojson"
    feature = geojson.Feature(geometry=geojson.LineString(route), properties={})
    feature_collection = geojson.FeatureCollection([feature])
    with open(filename, 'w') as f:
        geojson.dump(feature_collection, f)
    return filename


def plot_route_map(df, route, google_maps_url, total_distance, generated_time):
    """Plot the optimized route on a folium map."""
    min_lat = df['lat'].min()
    max_lat = df['lat'].max()
    min_lon = df['lon'].min()
    max_lon = df['lon'].max()

    m = folium.Map(location=[(min_lat + max_lat) / 2, (min_lon + max_lon) / 2], zoom_start=18, tiles='CartoDB positron')
    m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]])

    for _, row in df.iterrows():
        image_encoded = encode_image(row['file_path'])
        html = f"""
        <b>Lat:</b> {row['lat']}<br>
        <b>Lon:</b> {row['lon']}<br>
        <b>Driven Time:</b> {row['capture_time']}<br><br>
        <img src="{image_encoded}" style="width:800px; height=600px;">
        """
        iframe = IFrame(html, width=820, height=700)
        popup = folium.Popup(iframe, max_width=820, height=700)
        tooltip = f"Lat: {row['lat']}\nLon: {row['lon']}\nDriven Time: {row['capture_time']}\nFile: {row['file_name']}"
        folium.Marker(
            location=[row['lat'], row['lon']],
            popup=popup,
            tooltip=tooltip,
            icon=folium.Icon(color='green', icon='ok-sign')
        ).add_to(m)

    if route:
        geojson_layer = folium.GeoJson(
            geojson.LineString(route),
            name="Optimized Route",
            style_function=lambda x: {'color': 'red'}
        )
        popup = folium.Popup("<b>Optimized Route from OpenStreetMap</b>", max_width=300)
        geojson_layer.add_child(popup)
        geojson_layer.add_to(m)

    Fullscreen().add_to(m)

    footer_html = f"""
    <div style="position: fixed; bottom: 0; width: 100%; text-align: left; font-size: 12px; background-color: white; padding: 5px;">
        Author: Chong Kiat Lim<br>
        Generated Time: {generated_time} UTC
    </div>
    <div style="position: fixed; top: 0; width: 100%; text-align: center; font-size: 18px; background-color: white; padding: 5px;">
        <h1>Scenario Locations from Mapillary - AI Workflow</h1>
    </div>
    <div style="position: fixed; top: 75px; width: 100%; text-align: left; font-size: 14px; background-color: white; padding: 5px;">
        Google Maps URL: <a href="{google_maps_url}" target="_blank">{google_maps_url}</a><br>
        Total Distance: {total_distance} km <br>
        Point of Interest: {len(df)} Locations
    </div>
    """

    compressed_html = htmlmin.minify(footer_html, remove_comments=True, remove_empty_space=True)
    os.makedirs('temp_files/temp_html', exist_ok=True)
    html_filename = f"temp_files/temp_html/scenario_route_{generated_time}.html"
    with open(html_filename, 'w') as f:
        f.write(compressed_html)

    return m, html_filename


def create_export_zip(df, geojson_filename, html_filename):
    """Create a zip file with CSV, GeoJSON, and HTML."""
    current_time = datetime.datetime.utcnow().strftime('%Y-%m-%d_%H-%M-%S')
    os.makedirs('temp_files/temp_csv', exist_ok=True)
    csv_filename = f"temp_files/temp_csv/scenario_locations_{current_time}.csv"
    df.to_csv(csv_filename, sep=';', index=False)

    os.makedirs('temp_files/temp_zip', exist_ok=True)
    zip_filename = f"temp_files/temp_zip/{current_time}_workflow_export.zip"
    with zipfile.ZipFile(zip_filename, 'w') as zipf:
        zipf.write(csv_filename, os.path.basename(csv_filename))
        zipf.write(geojson_filename, os.path.basename(geojson_filename))
        zipf.write(html_filename, os.path.basename(html_filename))

    with open(zip_filename, 'rb') as f:
        return f.read()


# ============================================================
# STREAMLIT UI
# ============================================================

def main():
    st.set_page_config(page_title=title, page_icon="🔄", layout="wide")

    components.html(f"""
        <style>
            .responsive-container {{
                display: flex;
                align-items: center;
                height: auto;
                padding: 0px;
            }}
            .responsive-title {{
                font-size: 60px;
                margin-left: 10px;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}
            @media (max-width: 1200px) {{
                .responsive-title {{
                    font-size: 50px;
                }}
            }}
            @media (max-width: 992px) {{
                .responsive-title {{
                    font-size: 40px;
                }}
            }}
            @media (max-width: 768px) {{
                .responsive-title {{
                    font-size: 30px;
                }}
            }}
        </style>
        <div class="responsive-container">
            <h1 class="responsive-title">{title}</h1>
        </div>
    """)

    st.text(" \n")
    st.markdown("Creator: Chong Kiat Lim")
    st.text(" \n")

    st.markdown("""
    **Workflow Pipeline:**

    1. **Step 1 - Camera Data Extraction:** Download drive camera images from Mapillary within a defined bounding box.
    2. **Step 2 - GenAI Image Mining:** Use OpenAI CLIP foundation model to mine specific scenarios from the downloaded images using natural language prompts.
    3. **Step 3 - Optimal Route Generation:** Generate an optimal route to cover all mined scenario locations using OSRM.

    ---
    """)

    components.html("""
        <strong><span style="color: red;">DISCLAIMER: The route is generated and optimized by using OSRM. Mining results may contain False Positives/Negatives.</span></strong>
    """)

    st.text(" \n")

    # Initialize session state
    if 'workflow_step' not in st.session_state:
        st.session_state['workflow_step'] = 1
    if 'downloaded_image_df' not in st.session_state:
        st.session_state['downloaded_image_df'] = pd.DataFrame()
    if 'mined_image_paths' not in st.session_state:
        st.session_state['mined_image_paths'] = []
    if 'mined_probs' not in st.session_state:
        st.session_state['mined_probs'] = []
    if 'route_map' not in st.session_state:
        st.session_state['route_map'] = None
    if 'route_df' not in st.session_state:
        st.session_state['route_df'] = None
    if 'geojson_filename' not in st.session_state:
        st.session_state['geojson_filename'] = None
    if 'html_filename' not in st.session_state:
        st.session_state['html_filename'] = None
    if 'google_maps_url' not in st.session_state:
        st.session_state['google_maps_url'] = None
    if 'total_distance' not in st.session_state:
        st.session_state['total_distance'] = None

    # Sidebar
    with st.sidebar:
        st.header("Workflow Controls")

        current_step = st.session_state['workflow_step']
        st.markdown(f"**Current Step: {current_step} / 3**")
        st.progress(current_step / 3)

        st.divider()

        # Step 1 Parameters
        st.subheader("Step 1: Mapillary Download")
        n_days_buffer = st.number_input("Drive Age (Days)", value=365, min_value=1)
        destination = st.text_input("Destination Path", value=os.path.join(os.getcwd(), 'output', 'mapillary_images_downloaded', 'default'))

        st.divider()

        # Step 2 Parameters
        st.subheader("Step 2: Image Mining")
        mining_prompt = st.text_input("Mining Prompt", value="low curb sidewalk road")
        threshold = st.slider("Probability Threshold (%)", min_value=1, max_value=100, value=25)

        st.divider()

        # Reset
        if st.button("Reset Workflow"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

    # Main content area with tabs
    tab1, tab2, tab3 = st.tabs(["📷 Step 1: Download", "🔍 Step 2: Image Mining", "🗺️ Step 3: Route Generation"])

    # ---- STEP 1: MAPILLARY DOWNLOAD ----
    with tab1:
        st.subheader("Step 1: Camera Data Extraction from Mapillary")
        st.markdown("Pan and zoom the map to define the bounding box area for image download.")

        boundingbox_map = folium.Map(location=[48.707833, 8.981323], zoom_start=18)
        plugins.Fullscreen().add_to(boundingbox_map)

        map_data = st_folium(boundingbox_map, width=1200, height=500, key="step1_map")

        query_bbox = {'north': None, 'east': None, 'south': None, 'west': None}
        if map_data and 'bounds' in map_data:
            bounds = map_data['bounds']
            query_bbox = {
                'west': bounds['_southWest']['lng'],
                'south': bounds['_southWest']['lat'],
                'east': bounds['_northEast']['lng'],
                'north': bounds['_northEast']['lat']
            }

        col1, col2, col3, col4 = st.columns(4)
        col1.text_input("North", value=query_bbox['north'], disabled=True)
        col2.text_input("East", value=query_bbox['east'], disabled=True)
        col3.text_input("South", value=query_bbox['south'], disabled=True)
        col4.text_input("West", value=query_bbox['west'], disabled=True)

        if st.button("Download Images from Mapillary", type="primary"):
            if map_data and 'bounds' in map_data:
                with st.spinner("Downloading images from Mapillary..."):
                    number_of_drives, image_df = download_mapillary_images(query_bbox, n_days_buffer, destination)
                    st.session_state['downloaded_image_df'] = image_df
                    st.session_state['workflow_step'] = max(st.session_state['workflow_step'], 2)
                if not image_df.empty:
                    st.success(f"Download completed! {number_of_drives} drives extracted, {len(image_df)} images downloaded.")
                else:
                    st.warning("No images found in the specified area and time range.")
            else:
                st.error("Please zoom the map to define a valid bounding box.")

        # Show downloaded images info
        if not st.session_state['downloaded_image_df'].empty:
            st.markdown(f"**Downloaded Images: {len(st.session_state['downloaded_image_df'])}**")
            st.dataframe(st.session_state['downloaded_image_df'][['latitude', 'longitude', 'drive_ids', 'driven_time']].head(20))

    # ---- STEP 2: GENAI IMAGE MINING ----
    with tab2:
        st.subheader("Step 2: GenAI Image Mining (OpenAI CLIP)")
        st.markdown("Use a natural language prompt to mine specific scenarios from the downloaded images.")

        if st.session_state['downloaded_image_df'].empty:
            st.info("Please complete Step 1 first to download images, or provide a folder with existing images.")
            use_existing = st.text_input("Or provide a folder path with existing images:")
            if use_existing and os.path.isdir(use_existing):
                existing_paths = []
                for root, _, files in os.walk(use_existing):
                    for f in files:
                        if f.lower().endswith(('jpg', 'jpeg', 'png')):
                            existing_paths.append(os.path.join(root, f))
                if existing_paths:
                    st.session_state['downloaded_image_df'] = pd.DataFrame({'image_path': existing_paths})
                    st.success(f"Loaded {len(existing_paths)} images from folder.")
                    st.rerun()
        else:
            image_paths = st.session_state['downloaded_image_df']['image_path'].tolist()
            st.markdown(f"**Images available for mining: {len(image_paths)}**")
            st.markdown(f"**Mining prompt:** _{mining_prompt}_")
            st.markdown(f"**Threshold:** {threshold}%")

            if st.button("Start Image Mining", type="primary"):
                with st.spinner("Loading CLIP model and processing images..."):
                    clip_model, clip_processor, device = load_clip_model()
                    st.info(f"CLIP model loaded on: {device}")

                    filtered_images, filtered_probs = search_images_clip(
                        mining_prompt, image_paths, threshold, clip_model, clip_processor, device
                    )

                    st.session_state['mined_image_paths'] = filtered_images
                    st.session_state['mined_probs'] = filtered_probs
                    st.session_state['workflow_step'] = max(st.session_state['workflow_step'], 3)

                if filtered_images:
                    st.success(f"Mining completed! {len(filtered_images)} images matched the prompt.")
                else:
                    st.warning("No images matched the prompt with the given threshold. Try lowering the threshold.")

        # Display mining results
        if st.session_state['mined_image_paths']:
            st.markdown(f"**Mining Results: {len(st.session_state['mined_image_paths'])} images**")

            cols = st.columns(4)
            for idx, (img_path, prob) in enumerate(zip(st.session_state['mined_image_paths'][:12], st.session_state['mined_probs'][:12])):
                with cols[idx % 4]:
                    try:
                        img = Image.open(img_path)
                        img.thumbnail((300, 300))
                        st.image(img, caption=f"{os.path.basename(img_path)}\n{prob:.1f}%", use_container_width=True)
                    except Exception:
                        st.text(f"{os.path.basename(img_path)} ({prob:.1f}%)")

            if len(st.session_state['mined_image_paths']) > 12:
                st.info(f"Showing first 12 of {len(st.session_state['mined_image_paths'])} results.")

    # ---- STEP 3: OPTIMAL ROUTE GENERATION ----
    with tab3:
        st.subheader("Step 3: Optimal Route Generation")
        st.markdown("Generate an optimal route to cover all mined scenario locations using OSRM.")

        if not st.session_state['mined_image_paths']:
            st.info("Please complete Step 2 first to mine scenario images.")
        else:
            st.markdown(f"**Scenario images for route: {len(st.session_state['mined_image_paths'])}**")

            if st.button("Generate Optimal Route", type="primary"):
                with st.spinner("Reading geotags and optimizing route..."):
                    df = read_geotagged_images(st.session_state['mined_image_paths'])

                    if df.empty:
                        st.error("None of the mined images are geotagged!")
                    else:
                        coordinates = [(row['lat'], row['lon']) for _, row in df.iterrows()]
                        route, total_distance, optimized_coordinates = optimize_route(coordinates)

                        if route:
                            generated_time = datetime.datetime.utcnow().strftime('%Y-%m-%d_%H-%M-%S')
                            geojson_filename = save_geojson(route, generated_time)
                            google_maps_url = generate_google_maps_url(optimized_coordinates)
                            m, html_filename = plot_route_map(df, route, google_maps_url, total_distance, generated_time)

                            st.session_state['route_map'] = m
                            st.session_state['route_df'] = df
                            st.session_state['geojson_filename'] = geojson_filename
                            st.session_state['html_filename'] = html_filename
                            st.session_state['google_maps_url'] = google_maps_url
                            st.session_state['total_distance'] = total_distance

                            st.success(f"Route generated! Total distance: {total_distance:.2f} km")
                        else:
                            st.error("Failed to generate route from OSRM.")

        # Display route
        if st.session_state['route_map'] is not None:
            folium_static(st.session_state['route_map'], width=1200, height=600)

            st.markdown(f"**Total Distance:** {st.session_state['total_distance']:.2f} km")
            st.markdown(f"**Google Maps Link:** [Open in Google Maps]({st.session_state['google_maps_url']})")
            st.markdown(f"**Points of Interest:** {len(st.session_state['route_df'])} locations")

            # Export
            zip_data = create_export_zip(
                st.session_state['route_df'],
                st.session_state['geojson_filename'],
                st.session_state['html_filename']
            )
            st.download_button(
                "Export Results (ZIP)",
                zip_data,
                file_name=f"{datetime.datetime.utcnow().strftime('%Y-%m-%d_%H-%M-%S')}_workflow_export.zip",
                type="primary"
            )


if __name__ == '__main__':
    main()
