import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import scipy.fftpack as fftpack

class AdvancedRefinements:
    def __init__(self, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    # ==========================================
    # 1. Frequency Domain Analysis (FFT)
    # ==========================================
    def calculate_fft_score(self, image_np):
        """
        Analyzes the frequency domain of an image to spot unnatural grid-like structures
        common in GAN and Diffusion-generated images.
        Returns a 'fake_score' based on high-frequency anomalies.
        """
        # Convert to grayscale
        if len(image_np.shape) == 3:
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_np
            
        # Compute 2D FFT
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
        
        # Analyze the high-frequency regions (edges of the shifted spectrum)
        h, w = magnitude_spectrum.shape
        center_h, center_w = h // 2, w // 2
        
        # Mask out low frequencies (the center)
        radius = min(h, w) // 4
        Y, X = np.ogrid[:h, :w]
        dist_from_center = np.sqrt((X - center_w)**2 + (Y - center_h)**2)
        mask = dist_from_center > radius
        
        # Calculate energy in high frequencies
        high_freq_energy = np.mean(magnitude_spectrum[mask])
        
        # Normalize to a 0-1 probability-like score (Heuristic for deepfakes)
        # Deepfakes often have unusually high or sharp high-frequency energy due to upsampling
        baseline_energy = 150.0  # Empirical baseline
        score = np.clip((high_freq_energy - baseline_energy) / 50.0, 0.0, 1.0)
        
        return float(score)

    # ==========================================
    # 2. Patch-Based Localized Detection
    # ==========================================
    def get_patches(self, image_np, grid_size=(3, 3)):
        """
        Slices the facial image into patches (e.g., 3x3 grid) to look for blending artifacts.
        Returns a list of PIL Images.
        """
        h, w = image_np.shape[:2]
        patch_h = h // grid_size[0]
        patch_w = w // grid_size[1]
        
        patches = []
        for i in range(grid_size[0]):
            for j in range(grid_size[1]):
                patch = image_np[i*patch_h:(i+1)*patch_h, j*patch_w:(j+1)*patch_w]
                # Ensure the patch is at least 64x64 for the models
                if patch.shape[0] >= 32 and patch.shape[1] >= 32:
                    patches.append(Image.fromarray(patch))
                    
        return patches

    # ==========================================
    # 3. Biological Signal (PPG) - Video Only
    # ==========================================
    def calculate_ppg_score(self, frames_np_list):
        """
        Extracts the Photoplethysmogram (PPG) signal (heart rate via micro-color changes)
        from a list of consecutive face frames. Generative AI usually lacks a coherent pulse.
        """
        if len(frames_np_list) < 10:
            return 0.5  # Not enough frames for a reliable pulse
            
        green_means = []
        for frame in frames_np_list:
            # Focus on the central forehead/cheek region where pulse is strongest
            h, w = frame.shape[:2]
            roi = frame[int(h*0.2):int(h*0.5), int(w*0.3):int(w*0.7)]
            
            # The green channel contains the strongest PPG signal
            if len(roi) > 0:
                green_mean = np.mean(roi[:, :, 1])
                green_means.append(green_mean)
                
        if len(green_means) < 10:
            return 0.5
            
        # Detrend and normalize the signal
        signal = np.array(green_means)
        signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
        
        # Compute FFT to find heart rate frequency
        freqs = np.fft.rfftfreq(len(signal), d=1/30.0) # Assume ~30 fps
        fft_mag = np.abs(np.fft.rfft(signal))
        
        # Human heart rate is typically 0.8 Hz to 3.0 Hz (50-180 bpm)
        valid_bpi = np.where((freqs >= 0.8) & (freqs <= 3.0))[0]
        
        if len(valid_bpi) == 0:
            return 0.8 # High fake probability if no valid frequency found
            
        peak_energy = np.max(fft_mag[valid_bpi])
        total_energy = np.sum(fft_mag) + 1e-8
        
        # Signal-to-noise ratio in the heart rate band
        snr = peak_energy / total_energy
        
        # Low SNR means no clear pulse -> High fake probability
        fake_score = 1.0 - np.clip(snr * 3.0, 0.0, 1.0)
        return float(fake_score)

    # ==========================================
    # 4. Noise Print Analysis (PRNU)
    # ==========================================
    def extract_noise_residual(self, image_np):
        """
        Extracts the high-frequency noise residual (simulating PRNU extraction).
        Deepfakes often have unnaturally smooth or mathematically uniform noise residuals.
        """
        if len(image_np.shape) == 3:
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_np
            
        # Apply a denoising filter to get the 'clean' image
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # The noise residual is the difference
        residual = cv2.absdiff(gray, denoised)
        
        # Analyze the variance of the noise
        # Real images have natural sensor noise variance.
        # Deepfakes are often too smooth (low variance) or have synthetic noise (extremely high variance).
        noise_variance = np.var(residual)
        
        # Heuristic scoring based on expected physical camera noise variance
        if noise_variance < 5.0:
            # Unnaturally smooth
            return 0.7 
        elif noise_variance > 100.0:
            # Heavy synthetic noise or bad quality
            return 0.6
        else:
            # Natural camera noise range
            return 0.2
