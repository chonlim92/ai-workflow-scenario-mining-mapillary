# Chong Kiat Lim

import streamlit as st
import datetime
import requests
import json
import pandas as pd
import concurrent.futures
import ssl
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
from streamlit_folium import st_folium
import streamlit.components.v1 as components
import warnings
from urllib3.exceptions import InsecureRequestWarning

# Set page configuration
title = "Drive Camera Data Extractor"
st.set_page_config(page_title=title, page_icon="📷", layout="wide")

# Enable SSL verification
# ssl._create_default_https_context = ssl._create_unverified_context

# Suppress only the single InsecureRequestWarning from urllib3 needed for this script
warnings.simplefilter('ignore', InsecureRequestWarning)

# Load environment variables
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

def download_mapillary_images(query_bbox, n_days_buffer, destination, image_limit_per_drive=1000000, max_workers=32, overwrite=True, download_frequency=0.5):

    st.markdown("<span style='color:green; font-weight:bold;'>Download Started : Requesting Data from Mapillary ... </span>", unsafe_allow_html=True)
    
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

    def get_image_data_from_sequences__future(sequences_id, mly_header, image_limit_per_drive, max_workers):
        for i, sequence_id in enumerate(sequences_id):
            url = 'https://graph.mapillary.com/image_ids?sequence_id={}'.format(sequence_id)
            r = requests.get(url, headers=header, timeout=10)  # Set timeout value
            data = r.json()
            if data.get('data') == []:
                print("Empty or wrong sequence {} of {} - id : {}".format(i + 1, len(sequences_id), sequence_id))
                continue
            image_ids = data['data']
            total_image = len(image_ids)
            print("{} images in sequence {} of {}  - id : {}".format(total_image, i + 1, len(sequences_id), sequence_id))
            print('getting images data')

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
                    url = future_to_url[future]
                    image_data = future.result()
                    image_data['sequence_id'] = sequence_id
                    yield image_data

    def get_single_image_data(image_id, mly_header):
        req_url = 'https://graph.mapillary.com/{}?fields=creator,thumb_original_url,altitude,make,model,camera_type,captured_at,compass_angle,geometry,exif_orientation,sequence'.format(image_id)
        r = session.get(req_url, headers=mly_header, timeout=10)  # Set timeout value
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
            r = session.get(url, stream=True, timeout=10)  # Set timeout value
            image = write_exif(r.content, metadata)
            f.write(image)
        print("{} downloaded".format(filepath))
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
        for i, image_data in enumerate(get_image_data_from_sequences__future([sequence_id], header, image_limit_per_drive, max_workers)):
            if image_limit_per_drive is not None and i >= image_limit_per_drive:
                break
            if 'error' in image_data:
                print("data : ", image_data)
                print("something wrong happened ! Please check your token and/or your connection")
                sys.exit()
            images_data.append(image_data)

    last_download_times = {}

    # Initialize lists to store image data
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
                    picture_type=PictureType("equirectangular") if image_data.get('camera_type') == 'spherical' or image_data.get('camera_type') == 'equirectangular' else PictureType("flat"),
                    direction=image_data['compass_angle'],
                    altitude=image_data['altitude'],
                    sequence_id=current_time.strftime('%Y-%m-%d') + '_' + sequence_id
                )

                image_exists = os.path.exists(path)
                if not overwrite and image_exists:
                    print("{} already exists. Skipping ".format(path))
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

    # Create DataFrame from lists
    image_df = pd.DataFrame({
        'latitude': latitudes,
        'longitude': longitudes,
        'image_path': image_paths,
        'drive_ids': drive_ids,
        'driven_time': driven_times
    })

    return len(sequence_ids), image_df

def download_internal_data_images():
    st.markdown("<span style='color:red; font-weight:bold;'>Unable to Download : DEX is not ready yet!</span>", unsafe_allow_html=True)

components.html(f"""
    <style>
        .responsive-container {{
            display: flex;
            align-items: center;
            height: auto;
            padding: 0px;
        }}
        .responsive-title {{
            font-size: 75px;
            margin-left: 10px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        @media (max-width: 1200px) {{
            .responsive-title {{
                font-size: 60px;
            }}
        }}
        @media (max-width: 992px) {{
            .responsive-title {{
                font-size: 45px;
            }}
        }}
        @media (max-width: 768px) {{
            .responsive-title {{
                font-size: 35px;
            }}
        }}
        @media (max-width: 576px) {{
            .responsive-title {{
                font-size: 25px;
            }}
        }}
    </style>
    <div class="responsive-container">
        <h1 class="responsive-title">{title}</h1>
    </div>
""")
        
st.text(" \n")

st.markdown(f"Creator: Chong Kiat Lim")

st.text(" \n")

st.markdown(
        f"""
        
        **Instruction:**

        1. Set the drive age, where the drives were recorded. By default: 365 days
        2. Select the destination path, where the drive images should be stored.
        3. Select the Data Source, where the drives data should be retrieved.
        4. Zoom and pan move the interactive map to the bounding box, where the drives were taken place. All drives within the map area will be checked.
        5. Click on the "Download" button to extract the drives data. 
        6. The download process may take a while. Once the download process is completed, a map with the location points of the downloaded camera images will be displayed.  
        7. The downloaded camera images can be found in the defined Destination Path. 


        """)

st.text(" \n")

components.html(f"""
                    <strong><span style="color: red;">DISCLAIMER: Please be aware of Data Protection when handling with camera images!</span></strong>
                """)



st.sidebar.header("Parameters")

#st.sidebar.subheader("Number of Days Ago")
n_days_buffer = st.sidebar.number_input("Drive Age (Days)", value=365)

#st.sidebar.subheader("Destination Path")
destination = st.sidebar.text_input("Destination Path", value=os.path.join(os.getcwd(), 'output', 'mapillary_images_downloaded', 'default'))

#st.sidebar.subheader("Data Source")
data_source = st.sidebar.radio("Data Source", ('External Source (Mapillary)', 'Internal Source (Legacy Data)'))

st.sidebar.subheader("Bounding Box")

# Create a folium map
boundingbox_map = folium.Map(location=[48.707833, 8.981323], zoom_start=18)
plugins.Fullscreen().add_to(boundingbox_map)

## Add drawing options to the map
#draw = folium.plugins.Draw(export=True)
#draw.add_to(m)

# Display the map
map_data = st_folium(boundingbox_map, width=1200, height=700, key="boundingbox_map")
st.text(" \n")

# Initialize bounding box values
query_bbox = {
    'north': None,
    'east': None,
    'south': None,
    'west': None
}

if map_data and 'bounds' in map_data:
    bounds = map_data['bounds']
    query_bbox = {
        'west': bounds['_southWest']['lng'],
        'south': bounds['_southWest']['lat'],
        'east': bounds['_northEast']['lng'],
        'north': bounds['_northEast']['lat']
    }

# Display bounding box values in the sidebar
st.sidebar.text_input("North", value=query_bbox['north'], disabled=True)
st.sidebar.text_input("East", value=query_bbox['east'], disabled=True)
st.sidebar.text_input("South", value=query_bbox['south'], disabled=True)
st.sidebar.text_input("West", value=query_bbox['west'], disabled=True)

if st.sidebar.button("Download"):
    # Clear previous download state
    st.session_state['download_complete'] = False
    st.session_state['number_of_drives'] = None
    st.session_state['image_df'] = pd.DataFrame()
    
    st.markdown(f"Download Status : ")
    st.text(" \n")
    if data_source == 'External Source (Mapillary)':
        if map_data and 'bounds' in map_data:
            number_of_drives, image_df = download_mapillary_images(query_bbox, n_days_buffer, destination)
            st.session_state['number_of_drives'] = number_of_drives
            st.session_state['image_df'] = image_df
            st.session_state['download_complete'] = True
        else:
            st.error("Zoom the map to the location to extract the drive images.")
    elif data_source == 'Internal Source (Legacy Data)':
        download_internal_data_images()

# Check if download is complete and display the results
if st.session_state.get('download_complete'):
    st.markdown(f"Download Status : ")
    st.text(" \n")
    st.success(f"Download completed! Total : {st.session_state['number_of_drives']} drives extracted!")
    
    # Calculate the bounding box for the downloaded images
    min_lat = st.session_state['image_df']['latitude'].min()
    max_lat = st.session_state['image_df']['latitude'].max()
    min_lon = st.session_state['image_df']['longitude'].min()
    max_lon = st.session_state['image_df']['longitude'].max()
    
    # Create a new map for plotting the downloaded images
    downloaded_map = folium.Map(location=[(min_lat + max_lat) / 2, (min_lon + max_lon) / 2], zoom_start=18, tiles='CartoDB Positron')
    plugins.Fullscreen().add_to(downloaded_map)
    
    # Fit the map to the bounding box
    downloaded_map.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]])
    
    # Define a color palette for different sequence IDs
    color_palette = ['red', 'blue', 'green', 'purple', 'orange', 'darkred', 'lightred', 'beige', 'darkblue', 'darkgreen', 'cadetblue', 'darkpurple', 'white', 'pink', 'lightblue', 'lightgreen', 'gray', 'black']
    sequence_colors = {drive_id: color_palette[i % len(color_palette)] for i, drive_id in enumerate(st.session_state['image_df']['drive_ids'].unique())}
    
    def is_light_color(color):
        named_colors = {
            'red': '#FF0000', 'blue': '#0000FF', 'green': '#008000', 'purple': '#800080', 'orange': '#FFA500',
            'darkred': '#8B0000', 'lightred': '#FFCCCB', 'beige': '#F5F5DC', 'darkblue': '#00008B', 'darkgreen': '#006400',
            'cadetblue': '#5F9EA0', 'darkpurple': '#301934', 'white': '#FFFFFF', 'pink': '#FFC0CB', 'lightblue': '#ADD8E6',
            'lightgreen': '#90EE90', 'gray': '#808080', 'black': '#000000'
        }
        hex_color = named_colors.get(color, color.lstrip('#'))
        if hex_color.startswith('#'):
            hex_color = hex_color.lstrip('#')
        if len(hex_color) == 6:
            r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
            brightness = (r * 299 + g * 587 + b * 114) / 1000
            return brightness > 50
        else:
            raise ValueError(f"Invalid hex color code: {hex_color}")

    # Plot points on the new map
    for _, row in st.session_state['image_df'].iterrows():
        background_color = sequence_colors[row['drive_ids']]
        font_color = 'black' if is_light_color(background_color) else 'white'
        border_color = font_color
        popup_content = f"""
        <div style="background-color:{background_color}; color:{font_color}; padding: 10px; border-radius: 5px; border: none;">
            <strong>Drive ID:</strong> {row['drive_ids']}<br>
            <strong>Driven Time:</strong> {row['driven_time']}
        </div>
        """
        
        folium.Marker(
            location=[row['latitude'], row['longitude']],
            icon=plugins.BeautifyIcon(
                     icon="car",
                     icon_shape="circle",
                     border_color=border_color,
                     background_color=background_color,
                     text_color=border_color,
                     icon_size=[30, 30]
                 ),
            popup=folium.Popup(popup_content, max_width=300)
        ).add_to(downloaded_map)
        
    # Display the new map
    st_folium(downloaded_map, width=1200, height=500, key="downloaded_map")