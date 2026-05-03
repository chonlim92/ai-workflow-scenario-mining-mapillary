# Chong Kiat Lim

import streamlit as st
import pandas as pd
import os
import folium
from folium import IFrame
import base64
from PIL import Image
from io import BytesIO
from datetime import datetime
import requests
import geojson
from folium.plugins import Fullscreen
from streamlit_folium import folium_static
import streamlit.components.v1 as components
import exifread
import htmlmin
import zipfile

# Set page configuration
title = "Optimal Route Generation"
st.set_page_config(page_title=title, page_icon="🗺️", layout="wide")

def extract_exif_data(image_path):
    with open(image_path, 'rb') as image_file:
        tags = exifread.process_file(image_file)
        lat = lon = capture_time = None
        if 'GPS GPSLatitude' in tags and 'GPS GPSLongitude' in tags:
            lat = tags['GPS GPSLatitude'].values
            lon = tags['GPS GPSLongitude'].values
            lat = float(lat[0]) + float(lat[1])/60 + float(lat[2])/3600
            lon = float(lon[0]) + float(lon[1])/60 + float(lon[2])/3600
            if tags['GPS GPSLatitudeRef'].values != 'N':
                lat = -lat
            if tags['GPS GPSLongitudeRef'].values != 'E':
                lon = -lon
        if 'EXIF DateTimeOriginal' in tags:
            capture_time = str(tags['EXIF DateTimeOriginal'])
            capture_time = capture_time.replace(":", "-", 2).replace(" ", "T").replace("T", " ", 1)
        return lat, lon, capture_time

def read_geotagged_images(folder_path):
    data = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(('jpg', 'jpeg', 'png')):
                file_path = os.path.join(root, file)
                lat, lon, capture_time = extract_exif_data(file_path)
                if lat and lon:
                    data.append({
                        'lat': lat,
                        'lon': lon,
                        'capture_time': capture_time,
                        'file_name': file,
                        'file_path': file_path
                    })
    df = pd.DataFrame(data)
    return df

def encode_image(image_path, max_width=800, max_height=600):
    with Image.open(image_path) as img:
        img.thumbnail((max_width, max_height))
        buffered = BytesIO()
        img.save(buffered, format="JPEG")
        encoded_string = base64.b64encode(buffered.getvalue()).decode('utf-8')
    return f"data:image/jpeg;base64,{encoded_string}"

def optimize_route(coordinates):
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
        print(f"Error: {response.status_code}")
        return None, None, None

def generate_google_maps_url_from_geojson(coordinates):
    base_url = "https://www.google.com/maps/dir/"
    coords_str = "/".join([f"{lat},{lon}" for lat, lon in coordinates])
    return f"{base_url}{coords_str}"

def save_geojson(route, generated_time):
    os.makedirs('temp_files/temp_geojson', exist_ok=True)
    filename = f"temp_files/temp_geojson/low_curb_scenarios_mapillary_route_{generated_time}.geojson"
    feature = geojson.Feature(geometry=geojson.LineString(route), properties={})
    feature_collection = geojson.FeatureCollection([feature])
    with open(filename, 'w') as f:
        geojson.dump(feature_collection, f)
    return filename

def plot_map(df, route, google_maps_url, total_distance, generated_time):

    # Calculate the bounding box using the DataFrame lat and lon
    min_lat = df['lat'].min()
    max_lat = df['lat'].max()
    min_lon = df['lon'].min()
    max_lon = df['lon'].max()

    m = folium.Map(location=[(min_lat + max_lat) / 2, (min_lon + max_lon) / 2], zoom_start=18, tiles='CartoDB positron')

    # Fit the map to the bounding box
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
        <h1>Low Curb Scenario found using Mapillary</h1>
    </div>
    <div style="position: fixed; top: 75px; width: 100%; text-align: left; font-size: 14px; background-color: white; padding: 5px;">
        Google Maps URL: <a href="{google_maps_url}" target="_blank">{google_maps_url}</a><br>
        Total Distance: {total_distance} km <br>
        Point of Interest: {len(df['lat'])} Locations
    </div>
    <div style="position: fixed; top: 175px; width: 100%; height: 82%; overflow: hidden;" id="map">
        {m.get_root().render()}
    </div>
    """

    compressed_html = htmlmin.minify(footer_html, remove_comments=True, remove_empty_space=True)
    os.makedirs('temp_files/temp_html', exist_ok=True)
    html_filename = f"temp_files/temp_html/low_curb_scenarios_mapillary_{generated_time}.html"

    with open(html_filename, 'w') as f:
        f.write(compressed_html)

    return m, html_filename

def optimal_route_generation_from_geotagged_images(folder_path):
    df = read_geotagged_images(folder_path)
    if df.empty:
        st.error("None of the Images from the Folder is geotagged!")
        return None, None, None, None, None, None, False
    
    coordinates = [(row['lat'], row['lon']) for _, row in df.iterrows()]
    route, total_distance, optimized_coordinates = optimize_route(coordinates)
    
    generated_time = datetime.utcnow().strftime('%Y-%m-%d_%H-%M-%S')
    
    if route:
        geojson_filename = save_geojson(route, generated_time)
        google_maps_url = generate_google_maps_url_from_geojson(optimized_coordinates)
        
        m, html_filename = plot_map(df, route, google_maps_url, total_distance, generated_time)
        return m, geojson_filename, df, html_filename, google_maps_url, total_distance, True
    else:
        st.error("Failed to generate route.")
        return None, None, None, None, None, None, False

def create_zip_and_download():
    if 'df' in st.session_state and st.session_state['df'] is not None:
        current_time = datetime.utcnow().strftime('%Y-%m-%d_%H-%M-%S')
        os.makedirs('temp_files/temp_csv', exist_ok=True)
        csv_filename = f"temp_files/temp_csv/low_curb_scenarios_mapillary_{current_time}.csv"
        st.session_state['df'].to_csv(csv_filename, sep=';', index=False)
        
        os.makedirs('temp_files/temp_zip', exist_ok=True)
        zip_filename = f"temp_files/temp_zip/{current_time}_optimizedroute.zip"
        with zipfile.ZipFile(zip_filename, 'w') as zipf:
            zipf.write(csv_filename, os.path.basename(csv_filename))
            zipf.write(st.session_state['geojson_filename'], os.path.basename(st.session_state['geojson_filename']))
            zipf.write(st.session_state['html_filename'], os.path.basename(st.session_state['html_filename']))
        
        with open(zip_filename, 'rb') as f:
            return f.read()
    else:
        return None

def clear_session_state():
    keys_to_clear = ['map_plot', 'geojson_filename', 'df', 'html_filename', 'google_maps_url', 'total_distance']
    for key in keys_to_clear:
        st.session_state[key] = None
    st.session_state['map_plot'] = folium.Map(location=[0, 0], zoom_start=2, tiles='CartoDB positron')
    st.session_state['export_disabled'] = True

# Streamlit GUI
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

        1. Provide the Source Folder to load the images, it will also load all its sub-folders inside. Please make sure that the images are geotagged with EXIF.
        2. Click on the "Generate Optimal Route" button to load the geotagged images and generate an optimal route to cover all the points using Open Source Routing Machine(OSRM). 
        3. Once the optimal route is generated, the images will be pinned on the interactive map, together with the optimized route.
        4. The total distance of OSRM optimized route will also be displayed below.
        5. A google map link will also be provided below, using the sorted POI locations list. Please be aware that the google map route is not the same as the OSRM optimal route. 
        6. An "Export" button will appear after the optimal route is generated. 
           When clicked on, a zip file will be downloaded, which contains a csv file of the POI locations, a geojson file of the optimal route, and a local html for display.  
        7. Click on the "Clear" button to remove the existing POI points and route.


        """)

st.text(" \n")

components.html(f"""
                    <strong><span style="color: red;">DISCLAIMER: The route is generated and optimized by using OSRM.</span></strong>
                """)



# Sidebar for inputs and buttons
with st.sidebar:
    st.sidebar.header("Parameters")
    default_folder_path = os.path.join(os.getcwd(), 'low_curb_locations')
    folder_path = st.text_input("Source Folder with Geotagged Images", default_folder_path)
    
    if st.button("Generate Optimal Route"):
        result = optimal_route_generation_from_geotagged_images(folder_path)
        if result[-1]:  # Check the success flag
            map_plot, geojson_filename, df, html_filename, google_maps_url, total_distance, success = result
            st.session_state['map_plot'] = map_plot
            st.session_state['geojson_filename'] = geojson_filename
            st.session_state['df'] = df
            st.session_state['html_filename'] = html_filename
            st.session_state['google_maps_url'] = google_maps_url
            st.session_state['total_distance'] = total_distance
            st.session_state['export_disabled'] = False
    
    if st.button("Clear"):
        clear_session_state()
    
    if 'export_disabled' not in st.session_state or not st.session_state['export_disabled']:
        zip_data = create_zip_and_download()
        if zip_data:
            st.download_button("Export", zip_data, file_name=f"{datetime.utcnow().strftime('%Y-%m-%d_%H-%M-%S')}_optimizedroute.zip")

# Initialize the map at the beginning
if 'map_plot' not in st.session_state:
    st.session_state['map_plot'] = folium.Map(location=[0, 0], zoom_start=2, tiles='CartoDB positron')

# Display the map if available
folium_static(st.session_state['map_plot'], width=1280, height=720)

if 'total_distance' in st.session_state and st.session_state['total_distance'] is not None:
    st.text_input("OSRM Optimized Route", f"{st.session_state['total_distance']:.2f} km", disabled=True)
if 'google_maps_url' in st.session_state and st.session_state['google_maps_url'] is not None:
    st.markdown(f"Google Map Link: [Click here]({st.session_state['google_maps_url']})")