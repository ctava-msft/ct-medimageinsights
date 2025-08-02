import os
import pydicom
from PIL import Image
import numpy as np
import logging
from pathlib import Path
from tqdm.auto import tqdm
import traceback

logger = logging.getLogger(__name__)

class DicomConverter:
    """Fixed DICOM converter with proper type handling."""
    
    def __init__(self, output_quality=95):
        self.output_quality = output_quality
        
    def validate_dicom_file(self, dicom_path):
        """Validate if a file is a valid DICOM file with pixel data."""
        try:
            # Read DICOM header first
            dicom_data = pydicom.dcmread(dicom_path, stop_before_pixels=True)
            logger.debug(f"Valid DICOM file: {dicom_path}")
            logger.debug(f"  - Modality: {getattr(dicom_data, 'Modality', 'Unknown')}")
            logger.debug(f"  - Study Date: {getattr(dicom_data, 'StudyDate', 'Unknown')}")
            
            # Now check if it has pixel data
            full_dicom = pydicom.dcmread(dicom_path)
            if not hasattr(full_dicom, 'pixel_array'):
                return False, "DICOM file has no pixel data"
            
            pixel_array = full_dicom.pixel_array
            if pixel_array is None or pixel_array.size == 0:
                return False, "DICOM file has empty pixel data"
                
            logger.debug(f"  - Pixel array shape: {pixel_array.shape}")
            logger.debug(f"  - Pixel array dtype: {pixel_array.dtype}")
            
            return True, None
        except Exception as e:
            error_msg = f"Invalid DICOM file: {str(e)}"
            logger.debug(error_msg)
            return False, error_msg
    
    def convert_dicom_to_jpeg(self, dicom_path, output_path, window_center=None, window_width=None):
        """Convert a single DICOM file to JPEG with fixed type handling."""
        try:
            logger.debug(f"Starting conversion: {dicom_path} -> {output_path}")
            
            # Validate the DICOM file
            is_valid, error_msg = self.validate_dicom_file(dicom_path)
            if not is_valid:
                logger.error(f"DICOM validation failed for {dicom_path}: {error_msg}")
                return False
            
            # Read DICOM file
            logger.debug(f"Reading DICOM data from: {dicom_path}")
            dicom_data = pydicom.dcmread(dicom_path)
            
            # Get pixel array
            logger.debug("Extracting pixel array")
            pixel_array = dicom_data.pixel_array.copy()  # Make a copy to avoid issues
            logger.debug(f"Pixel array shape: {pixel_array.shape}")
            logger.debug(f"Pixel array dtype: {pixel_array.dtype}")
            logger.debug(f"Pixel array range: {np.min(pixel_array)} to {np.max(pixel_array)}")
            
            # Convert to float for processing
            pixel_array = pixel_array.astype(np.float64)
            
            # Handle pixel representation
            if hasattr(dicom_data, 'PixelRepresentation'):
                logger.debug(f"Pixel representation: {dicom_data.PixelRepresentation}")
                if dicom_data.PixelRepresentation == 1:
                    logger.debug("Applied signed integer interpretation")
            
            # Apply rescale slope and intercept if available
            if hasattr(dicom_data, 'RescaleSlope') and hasattr(dicom_data, 'RescaleIntercept'):
                slope = float(dicom_data.RescaleSlope)
                intercept = float(dicom_data.RescaleIntercept)
                logger.debug(f"Applying rescale: slope={slope}, intercept={intercept}")
                pixel_array = pixel_array * slope + intercept
                logger.debug(f"After rescale range: {np.min(pixel_array)} to {np.max(pixel_array)}")
            
            # Handle multi-frame DICOM
            if len(pixel_array.shape) > 2:
                logger.debug(f"Multi-frame DICOM detected: {pixel_array.shape}")
                if pixel_array.shape[0] < pixel_array.shape[-1]:
                    pixel_array = pixel_array[0]
                    logger.debug(f"Selected first frame: {pixel_array.shape}")
                else:
                    pixel_array = pixel_array[:,:,0]
                    logger.debug(f"Selected first channel: {pixel_array.shape}")
            
            # Apply windowing - FIXED TYPE HANDLING
            if window_center is not None and window_width is not None:
                # Ensure both are numeric
                window_center = float(window_center)
                window_width = float(window_width)
                logger.debug(f"Applying windowing: center={window_center}, width={window_width}")
                pixel_array = self._apply_windowing(pixel_array, window_center, window_width)
            else:
                # Auto-windowing using percentiles
                logger.debug("Applying auto-windowing using percentiles")
                p1, p99 = np.percentile(pixel_array, [1, 99])
                logger.debug(f"Auto-window range: {p1} to {p99}")
                pixel_array = np.clip(pixel_array, p1, p99)
            
            # Normalize to 0-255 range
            logger.debug("Normalizing to 0-255 range")
            min_val = np.min(pixel_array)
            max_val = np.max(pixel_array)
            logger.debug(f"Before normalization range: {min_val} to {max_val}")
            
            if max_val > min_val:
                pixel_array = (pixel_array - min_val) / (max_val - min_val) * 255
            else:
                logger.warning(f"Constant pixel values detected: {min_val}")
                pixel_array = np.full_like(pixel_array, 128)
                
            pixel_array = pixel_array.astype(np.uint8)
            logger.debug(f"After normalization range: {np.min(pixel_array)} to {np.max(pixel_array)}")
            
            # Create PIL Image
            logger.debug("Creating PIL Image")
            image = Image.fromarray(pixel_array, mode='L')
            
            # Ensure output directory exists
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                logger.debug(f"Created output directory: {output_dir}")
            
            # Save as JPEG
            logger.debug(f"Saving JPEG to: {output_path}")
            image.save(output_path, 'JPEG', quality=self.output_quality, optimize=True)
            
            # Verify the file was created
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                logger.debug(f"JPEG file created successfully, size: {file_size} bytes")
                if file_size < 1000:  # Less than 1KB might indicate an issue
                    logger.warning(f"Generated JPEG file is very small: {file_size} bytes")
            else:
                logger.error(f"JPEG file was not created: {output_path}")
                return False
            
            logger.info(f"Successfully converted {os.path.basename(dicom_path)} to {os.path.basename(output_path)}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to convert {dicom_path}: {str(e)}")
            logger.debug(f"Conversion error details:\n{traceback.format_exc()}")
            return False
    
    def _apply_windowing(self, pixel_array, window_center, window_width):
        """Apply DICOM windowing to pixel array with proper numeric handling."""
        # Ensure inputs are numeric
        window_center = float(window_center)
        window_width = float(window_width)
        
        # Calculate window bounds
        min_value = window_center - (window_width / 2.0)  # Use float division
        max_value = window_center + (window_width / 2.0)  # Use float division
        
        logger.debug(f"Windowing range: {min_value} to {max_value}")
        return np.clip(pixel_array, min_value, max_value)
    
    def convert_directory(self, input_dir, output_dir, window_center=None, window_width=None):
        """Convert all DICOM files in a directory to JPEG."""
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        
        logger.info(f"Starting directory conversion: {input_dir} -> {output_dir}")
        
        if not input_path.exists():
            logger.error(f"Input directory does not exist: {input_dir}")
            return []
        
        if not input_path.is_dir():
            logger.error(f"Input path is not a directory: {input_dir}")
            return []
        
        # Create output directory
        output_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory created/verified: {output_dir}")
        
        # Find DICOM files
        logger.info("Scanning for DICOM files...")
        dicom_extensions = ['.dcm', '.dicom', '.DCM', '.DICOM']
        dicom_files = []
        
        # Search for files with DICOM extensions
        for ext in dicom_extensions:
            files_with_ext = list(input_path.glob(f'*{ext}'))
            if files_with_ext:
                logger.debug(f"Found {len(files_with_ext)} files with extension {ext}")
                dicom_files.extend(files_with_ext)
        
        # Check files without extensions
        logger.debug("Checking files without extensions...")
        for file_path in input_path.iterdir():
            if file_path.is_file() and not file_path.suffix:
                is_valid, _ = self.validate_dicom_file(file_path)
                if is_valid:
                    dicom_files.append(file_path)
        
        # Remove duplicates
        dicom_files = list(set(dicom_files))
        
        if not dicom_files:
            logger.error(f"No DICOM files found in {input_dir}")
            logger.info("Files found in directory:")
            for file_path in input_path.iterdir():
                if file_path.is_file():
                    logger.info(f"  - {file_path.name} (size: {file_path.stat().st_size} bytes)")
            return []
        
        logger.info(f"Found {len(dicom_files)} DICOM files to convert")
        
        converted_files = []
        failed_conversions = []
        
        for dicom_file in tqdm(dicom_files, desc="Converting DICOM to JPEG"):
            # Create output filename
            jpeg_filename = dicom_file.stem + '.jpg'
            jpeg_path = output_path / jpeg_filename
            
            logger.debug(f"Converting: {dicom_file.name} -> {jpeg_filename}")
            
            # Convert file
            if self.convert_dicom_to_jpeg(str(dicom_file), str(jpeg_path), window_center, window_width):
                converted_files.append(str(jpeg_path))
            else:
                failed_conversions.append(str(dicom_file))
        
        logger.info(f"Conversion summary:")
        logger.info(f"  - Successfully converted: {len(converted_files)} files")
        logger.info(f"  - Failed conversions: {len(failed_conversions)} files")
        
        if converted_files:
            logger.info("Successfully converted files:")
            for i, converted_file in enumerate(converted_files, 1):
                file_size = os.path.getsize(converted_file) if os.path.exists(converted_file) else 0
                logger.info(f"  {i}. {os.path.basename(converted_file)} ({file_size:,} bytes)")
        
        if failed_conversions:
            logger.warning("Failed to convert the following files:")
            for i, failed_file in enumerate(failed_conversions, 1):
                logger.warning(f"  {i}. {os.path.basename(failed_file)}")
        
        return converted_files

def convert_dicom_directory(input_dir, output_dir="./data/NORMAL_JPEG", window_center=None, window_width=None, quality=95):
    """
    Fixed convenience function to convert DICOM directory to JPEG.
    """
    logger.info(f"=== DICOM to JPEG Conversion (Fixed) ===")
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Window center: {window_center}")
    logger.info(f"Window width: {window_width}")
    logger.info(f"JPEG quality: {quality}")
    
    # Ensure window parameters are properly typed
    if window_center is not None:
        try:
            window_center = float(window_center)
        except (ValueError, TypeError):
            logger.warning(f"Invalid window_center value: {window_center}, using auto-windowing")
            window_center = None
    
    if window_width is not None:
        try:
            window_width = float(window_width)
        except (ValueError, TypeError):
            logger.warning(f"Invalid window_width value: {window_width}, using auto-windowing")
            window_width = None
    
    converter = DicomConverter(output_quality=quality)
    converted_files = converter.convert_directory(input_dir, output_dir, window_center, window_width)
    
    logger.info(f"=== Conversion Complete ===")
    logger.info(f"Total files converted: {len(converted_files)}")
    
    return converted_files

if __name__ == "__main__":
    # Test the fixed converter
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    input_directory = "./data/NORMAL_DICOM"
    output_directory = "./data/NORMAL_JPEG"
    
    logger.info("Testing fixed DICOM converter")
    converted_files = convert_dicom_directory(
        input_directory, 
        output_directory,
        window_center=40,  # Appropriate for CT
        window_width=400   # Appropriate for CT
    )
    logger.info(f"Fixed converter completed: {len(converted_files)} files")
