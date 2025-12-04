import os
import requests
import pandas as pd
import numpy as np
from io import BytesIO
import gzip
import shutil

# Define the cities and their details
# Using a recent date. If 2025-09-01 is not available for all, we might need to adjust.
# Based on search, many have Sep 2024 or 2025 data.
# I will try a few standard dates if the first one fails.
DATES_TO_TRY = ['2025-09-05', '2025-06-05', '2024-09-05', '2024-06-05', '2024-01-05']

CITIES = {
    'Big': [
        {'name': 'New York City', 'state': 'ny', 'url_name': 'new-york-city'},
        {'name': 'Los Angeles', 'state': 'ca', 'url_name': 'los-angeles'},
        {'name': 'San Francisco', 'state': 'ca', 'url_name': 'san-francisco'},
        {'name': 'Chicago', 'state': 'il', 'url_name': 'chicago'}
    ],
    'Medium': [
        {'name': 'Austin', 'state': 'tx', 'url_name': 'austin'},
        {'name': 'Seattle', 'state': 'wa', 'url_name': 'seattle'},
        {'name': 'Denver', 'state': 'co', 'url_name': 'denver'},
        {'name': 'Portland', 'state': 'or', 'url_name': 'portland'}
    ],
    'Small': [
        {'name': 'Asheville', 'state': 'nc', 'url_name': 'asheville'},
        {'name': 'Santa Cruz', 'state': 'ca', 'url_name': 'santa-cruz-county'}, # Often santa-cruz-county
        {'name': 'Salem', 'state': 'or', 'url_name': 'salem-or'}, # Explicitly using salem-or based on common Inside Airbnb patterns
        {'name': 'Columbus', 'state': 'oh', 'url_name': 'columbus'}
    ]
}

DATASET_DIR = '/Users/akshaymohanrevankar/Desktop/Assignment4/Dataset'

def get_download_url(state, city_url_name):
    """Try to find a valid URL for the city."""
    base_url = "http://data.insideairbnb.com/united-states"
    
    for date in DATES_TO_TRY:
        url = f"{base_url}/{state}/{city_url_name}/{date}/data/listings.csv.gz"
        # We won't check every URL with a HEAD request here to save time, 
        # but we will handle 404s during download.
        # Actually, let's just return a list of candidates or try them in order.
        pass
    
    # For simplicity, we will try to download from the most recent date first.
    return [f"{base_url}/{state}/{city_url_name}/{date}/data/listings.csv.gz" for date in DATES_TO_TRY]

def download_city_data(city_info):
    """Download data for a specific city."""
    name = city_info['name']
    state = city_info['state']
    url_name = city_info['url_name']
    
    filename = f"{name.replace(' ', '_')}_listings.csv.gz"
    filepath = os.path.join(DATASET_DIR, filename)
    
    if os.path.exists(filepath):
        print(f"Data for {name} already exists at {filepath}")
        return filepath

    print(f"Attempting to download data for {name}...")
    
    urls = get_download_url(state, url_name)
    
    for url in urls:
        try:
            print(f"  Trying {url}...")
            response = requests.get(url, stream=True)
            if response.status_code == 200:
                with open(filepath, 'wb') as f:
                    response.raw.decode_content = True
                    shutil.copyfileobj(response.raw, f)
                print(f"  Success! Saved to {filepath}")
                return filepath
            else:
                print(f"  Failed with status {response.status_code}")
        except Exception as e:
            print(f"  Error: {e}")
            
    print(f"Could not download data for {name} after trying multiple dates.")
    return None

def download_all_data():
    """Download data for all cities."""
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)
        
    results = {}
    for tier, cities in CITIES.items():
        for city in cities:
            path = download_city_data(city)
            if path:
                results[city['name']] = path
            else:
                # Fallback for Santa Cruz and Salem if names are different
                if city['name'] == 'Santa Cruz':
                     # Try just 'santa-cruz'
                     city['url_name'] = 'santa-cruz'
                     path = download_city_data(city)
                     if path: results[city['name']] = path
                elif city['name'] == 'Salem':
                     # Try just 'salem' (MA?) or check if it's really OR
                     # The assignment says Salem, OR.
                     pass
    
    return results

if __name__ == "__main__":
    download_all_data()
