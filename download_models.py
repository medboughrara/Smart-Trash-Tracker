import urllib.request
import os

def download_models():
    # Create models directory if it doesn't exist
    if not os.path.exists('models'):
        os.makedirs('models')
    
    # Download model files
    files = {
        'MobileNetSSD_deploy.prototxt': 'https://raw.githubusercontent.com/PINTO0309/MobileNet-SSD-RealSense/master/caffemodel/MobileNetSSD/MobileNetSSD_deploy.prototxt',
        'MobileNetSSD_deploy.caffemodel': 'https://drive.google.com/uc?export=download&id=0B3gersZ2cHIxVFI1Rjd5aDgwOG8'
    }
    
    for filename, url in files.items():
        filepath = os.path.join('models', filename)
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            try:
                urllib.request.urlretrieve(url, filepath)
                print(f"Successfully downloaded {filename}")
            except Exception as e:
                print(f"Error downloading {filename}: {str(e)}")
                print("Please download the file manually from:")
                print(url)
                print(f"And save it to: {filepath}")

if __name__ == "__main__":
    download_models()