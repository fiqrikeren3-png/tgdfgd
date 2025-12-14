def extract_color_histogram(img, bins=(8, 8, 8)):
    # img: BGR
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist
from skimage.feature import local_binary_pattern
LBP_RADIUS = 3
LBP_N_POINTS = 8 * LBP_RADIUS
LBP_METHOD = 'uniform'

def extract_lbp_features(gray):
    lbp = local_binary_pattern(gray, LBP_N_POINTS, LBP_RADIUS, LBP_METHOD)
    (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, LBP_N_POINTS + 3), range=(0, LBP_N_POINTS + 2))
    hist = hist.astype('float')
    hist /= (hist.sum() + 1e-6)
    return hist
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

# Konfigurasi GLCM
DISTANCES = [1, 2, 4]
ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]
PROPS = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
LEVELS = 256
IMG_SIZE = (200, 200)

def extract_glcm_features(gray):
    """
    Input: grayscale uint8 image (200x200)
    Output: vektor fitur 1D numpy array
    """
    glcm = graycomatrix(
        gray,
        distances=DISTANCES,
        angles=ANGLES,
        levels=LEVELS,
        symmetric=True,
        normed=True
    )
    features = np.array([])
    for prop in PROPS:
        values = graycoprops(glcm, prop)
        features = np.concatenate((features, values.flatten()))
    return features.flatten()

def preprocess_image(img_path):
    """
    Load -> resize -> grayscale -> ekstraksi fitur
    """
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Unable to load image from {img_path}")
    img = cv2.resize(img, IMG_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    glcm_features = extract_glcm_features(gray)
    lbp_features = extract_lbp_features(gray)
    color_hist = extract_color_histogram(img)
    features = np.concatenate([glcm_features, lbp_features, color_hist])
    return features
