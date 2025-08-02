import os
import pydicom
from PIL import Image
import numpy as np
import logging
from pathlib import Path
from tqdm.auto import tqdm
import traceback
import time

logger = logging.getLogger(__name__)

class DicomConverter:
    """Utility class to convert DICOM images to JPEG format with enhanced error handling."""
    
    def __init__(self, output_quality=95):
        """
        Initialize the DICOM converter.
        
        Args:
            output_quality (int): JPEG quality (1-100, default 95)
        """
        self.output_quality = output_quality
        
    def validate_dicom_file(self, dicom_path):
        """
        Validate if a file is a valid DICOM file.
        
        Args:
            dicom_path (str): Path to the file to validate
            
        Returns:
            tuple: (is_valid, error_message)
        """
        try:
            # Try to read DICOM header without pixel data first
            dicom_data = pydicom.dcmread(dicom_path, stop_before_pixels=True)
            logger.debug(f"Valid DICOM file: {dicom_path}")
            logger.debug(f"  - Modality: {getattr(dicom_data, 'Modality', 'Unknown')}")
            logger.debug(f"  - Study Date: {getattr(dicom_data, 'StudyDate', 'Unknown')}")
            logger.debug(f"  - Patient ID: {getattr(dicom_data, 'PatientID', 'Unknown')}")
            
            # Now check if it has pixel data
            full_dicom = pydicom.dcmread(dicom_path)
            if not hasattr(full_dicom, 'pixel_array'):
                return False, "DICOM file has no pixel data"
            
            # Test if we can actually access the pixel array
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
        """
        Convert a single DICOM file to JPEG with enhanced error handling.
        
        Args:
            dicom_path (str): Path to DICOM file
            output_path (str): Path for output JPEG file
            window_center (float): Window center for display (optional)
            window_width (float): Window width for display (optional)
        """
        try:
            logger.debug(f"Starting conversion: {dicom_path} -> {output_path}")
            
            # First validate the DICOM file
            is_valid, error_msg = self.validate_dicom_file(dicom_path)
            if not is_valid:
                logger.error(f"DICOM validation failed for {dicom_path}: {error_msg}")
                return False
            
            # Read DICOM file with pixel data
            logger.debug(f"Reading DICOM data from: {dicom_path}")
            dicom_data = pydicom.dcmread(dicom_path)
            
            # Check if pixel data exists
            if not hasattr(dicom_data, 'pixel_array'):
                logger.error(f"No pixel data found in DICOM file: {dicom_path}")
                return False
            
            # Get pixel array
            logger.debug("Extracting pixel array")
            pixel_array = dicom_data.pixel_array
            logger.debug(f"Pixel array shape: {pixel_array.shape}")
            logger.debug(f"Pixel array dtype: {pixel_array.dtype}")
            logger.debug(f"Pixel array min/max: {np.min(pixel_array)} / {np.max(pixel_array)}")
            
            # Handle different pixel representations
            if hasattr(dicom_data, 'PixelRepresentation'):
                logger.debug(f"Pixel representation: {dicom_data.PixelRepresentation}")
                if dicom_data.PixelRepresentation == 1:
                    # Signed integers
                    pixel_array = pixel_array.astype(np.int16)
                    logger.debug("Applied signed integer conversion")
                else:
                    # Unsigned integers
                    pixel_array = pixel_array.astype(np.uint16)
                    logger.debug("Applied unsigned integer conversion")
            
            # Apply rescale slope and intercept if available
            if hasattr(dicom_data, 'RescaleSlope') and hasattr(dicom_data, 'RescaleIntercept'):
                slope = float(dicom_data.RescaleSlope)
                intercept = float(dicom_data.RescaleIntercept)
                logger.debug(f"Applying rescale: slope={slope}, intercept={intercept}")
                pixel_array = pixel_array * slope + intercept
                logger.debug(f"After rescale min/max: {np.min(pixel_array)} / {np.max(pixel_array)}")
            
            # Handle multi-frame DICOM
            if len(pixel_array.shape) > 2:
                logger.debug(f"Multi-frame DICOM detected: {pixel_array.shape}")
                # Take the first frame for multi-frame images
                if pixel_array.shape[0] < pixel_array.shape[-1]:
                    pixel_array = pixel_array[0]
                    logger.debug(f"Selected first frame: {pixel_array.shape}")
                else:
                    pixel_array = pixel_array[:,:,0]
                    logger.debug(f"Selected first channel: {pixel_array.shape}")
            
            # Apply windowing if specified
            if window_center is not None and window_width is not None:
                logger.debug(f"Applying windowing: center={window_center}, width={window_width}")
                pixel_array = self._apply_windowing(pixel_array, window_center, window_width)
            else:
                # Auto-windowing: use percentiles for better contrast
                logger.debug("Applying auto-windowing using percentiles")
                p1, p99 = np.percentile(pixel_array, [1, 99])
                logger.debug(f"Auto-window range: {p1} to {p99}")
                pixel_array = np.clip(pixel_array, p1, p99)
            
            # Normalize to 0-255 range
            logger.debug("Normalizing to 0-255 range")
            min_val = np.min(pixel_array)
            max_val = np.max(pixel_array)
            logger.debug(f"Before normalization min/max: {min_val} / {max_val}")
            
            if max_val > min_val:  # Avoid division by zero
                pixel_array = (pixel_array - min_val) / (max_val - min_val) * 255
            else:
                logger.warning(f"Constant pixel values detected: {min_val}")
                pixel_array = np.full_like(pixel_array, 128)  # Set to middle gray
                
            pixel_array = pixel_array.astype(np.uint8)
            logger.debug(f"After normalization min/max: {np.min(pixel_array)} / {np.max(pixel_array)}")
            
            # Create PIL Image and save as JPEG
            logger.debug("Creating PIL Image")
            image = Image.fromarray(pixel_array, mode='L')  # 'L' for grayscale
            
            # Ensure output directory exists
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                logger.debug(f"Created output directory: {output_dir}")
            
            # Save as JPEG
            logger.debug(f"Saving JPEG to: {output_path}")
            image.save(output_path, 'JPEG', quality=self.output_quality, optimize=True)
            
            # Verify the file was created and has reasonable size
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                logger.debug(f"JPEG file created successfully, size: {file_size} bytes")
                if file_size < 100:  # Very small file might indicate an issue
                    logger.warning(f"Generated JPEG file is very small: {file_size} bytes")
            else:
                logger.error(f"JPEG file was not created: {output_path}")
                return False
            
            logger.info(f"Successfully converted {dicom_path} to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to convert {dicom_path}: {str(e)}")
            logger.debug(f"Conversion error details:\n{traceback.format_exc()}")
            return False
    
    def _apply_windowing(self, pixel_array, window_center, window_width):
        """Apply DICOM windowing to pixel array."""
        min_value = window_center - window_width // 2
        max_value = window_center + window_width // 2
        logger.debug(f"Windowing range: {min_value} to {max_value}")
        return np.clip(pixel_array, min_value, max_value)
    
    def convert_directory(self, input_dir, output_dir, window_center=None, window_width=None):
        """
        Convert all DICOM files in a directory to JPEG with enhanced error reporting.
        
        Args:
            input_dir (str): Directory containing DICOM files
            output_dir (str): Directory to save JPEG files
            window_center (float): Window center for display (optional)
            window_width (float): Window width for display (optional)
            
        Returns:
            list: Paths of successfully converted JPEG files
        """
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
        
        # Find all potential DICOM files
        logger.info("Scanning for DICOM files...")
        
        # Common DICOM extensions
        dicom_extensions = ['.dcm', '.dicom', '.DCM', '.DICOM']
        dicom_files = []
        
        # Search for files with DICOM extensions
        for ext in dicom_extensions:
            files_with_ext = list(input_path.glob(f'*{ext}'))
            if files_with_ext:
                logger.debug(f"Found {len(files_with_ext)} files with extension {ext}")
                dicom_files.extend(files_with_ext)
        
        # Also check files without extensions (common for DICOM)
        logger.debug("Checking files without extensions...")
        extensionless_files = []
        for file_path in input_path.iterdir():
            if file_path.is_file() and not file_path.suffix:
                extensionless_files.append(file_path)
        
        logger.debug(f"Found {len(extensionless_files)} files without extensions")
        
        # Validate extensionless files as DICOM
        for file_path in extensionless_files:
            is_valid, _ = self.validate_dicom_file(file_path)
            if is_valid:
                dicom_files.append(file_path)
        
        # Remove duplicates (in case same file was found multiple ways)
        dicom_files = list(set(dicom_files))
        
        if not dicom_files:
            logger.error(f"No DICOM files found in {input_dir}")
            logger.info("Files found in directory:")
            for file_path in input_path.iterdir():
                if file_path.is_file():
                    logger.info(f"  - {file_path.name} (size: {file_path.stat().st_size} bytes)")
            return []
        
        logger.info(f"Found {len(dicom_files)} DICOM files to convert")
        for dicom_file in dicom_files:
            logger.debug(f"  - {dicom_file.name}")
        
        converted_files = []
        failed_conversions = []
        
        for dicom_file in tqdm(dicom_files, desc="Converting DICOM to JPEG"):
            # Create output filename
            jpeg_filename = dicom_file.stem + '.jpg'
            jpeg_path = output_path / jpeg_filename
            
            logger.debug(f"Converting: {dicom_file} -> {jpeg_path}")
            
            # Convert file
            if self.convert_dicom_to_jpeg(str(dicom_file), str(jpeg_path), window_center, window_width):
                converted_files.append(str(jpeg_path))
            else:
                failed_conversions.append(str(dicom_file))
        
        logger.info(f"Conversion summary:")
        logger.info(f"  - Successfully converted: {len(converted_files)} files")
        logger.info(f"  - Failed conversions: {len(failed_conversions)} files")
        
        if failed_conversions:
            logger.warning("Failed to convert the following files:")
            for i, failed_file in enumerate(failed_conversions, 1):
                logger.warning(f"  {i}. {failed_file}")
        
        if converted_files:
            logger.info("Successfully converted files:")
            for i, converted_file in enumerate(converted_files, 1):
                logger.info(f"  {i}. {converted_file}")
        
        return converted_files

def convert_dicom_directory(input_dir, output_dir="./data/NORMAL_JPEG", window_center=None, window_width=None, quality=95):
    """
    Convenience function to convert DICOM directory to JPEG with enhanced logging.
    
    Args:
        input_dir (str): Directory containing DICOM files
        output_dir (str): Directory to save JPEG files
        window_center (float): Window center for display (optional)
        window_width (float): Window width for display (optional)
        quality (int): JPEG quality (1-100)
        
    Returns:
        list: Paths of successfully converted JPEG files
    """
    logger.info(f"=== DICOM to JPEG Conversion ===")
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Window center: {window_center}")
    logger.info(f"Window width: {window_width}")
    logger.info(f"JPEG quality: {quality}")
    
    converter = DicomConverter(output_quality=quality)
    converted_files = converter.convert_directory(input_dir, output_dir, window_center, window_width)
    
    logger.info(f"=== Conversion Complete ===")
    logger.info(f"Total files converted: {len(converted_files)}")
    
    return converted_files

def load_and_convert_normal_dicom():
    """
    Load DICOM files from normal_DICOM directory and convert to JPEG in normal_JPEG directory.
    
    Returns:
        list: Paths of successfully converted JPEG files
    """
    # Define the specific directories
    input_dir = "./data/NORMAL_DICOM"
    output_dir = "./data/NORMAL_JPEG"
    
    logger.info("=== Loading and Converting Normal DICOM Files ===")
    logger.info(f"Source directory: {input_dir}")
    logger.info(f"Target directory: {output_dir}")
    
    # Check if input directory exists
    if not os.path.exists(input_dir):
        logger.error(f"Input directory does not exist: {input_dir}")
        logger.info("Please create the directory and place your DICOM files there")
        return []
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Output directory prepared: {output_dir}")
    
    # List all files in the input directory
    try:
        all_files = os.listdir(input_dir)
        logger.info(f"Found {len(all_files)} files in input directory:")
        for file_name in all_files:
            file_path = os.path.join(input_dir, file_name)
            if os.path.isfile(file_path):
                file_size = os.path.getsize(file_path)
                logger.info(f"  - {file_name} ({file_size:,} bytes)")
    except Exception as e:
        logger.error(f"Error listing files in {input_dir}: {e}")
        return []
    
    # Initialize converter with high quality settings for medical images
    converter = DicomConverter(output_quality=98)
    
    # Convert all DICOM files
    converted_files = converter.convert_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        window_center=None,  # Use auto-windowing for best results
        window_width=None
    )
    
    # Summary
    logger.info("=== Conversion Summary ===")
    if converted_files:
        logger.info(f"✓ Successfully converted {len(converted_files)} DICOM files to JPEG")
        logger.info("Converted files:")
        for i, jpeg_file in enumerate(converted_files, 1):
            if os.path.exists(jpeg_file):
                file_size = os.path.getsize(jpeg_file)
                logger.info(f"  {i}. {os.path.basename(jpeg_file)} ({file_size:,} bytes)")
    else:
        logger.warning("✗ No files were successfully converted")
        logger.info("Troubleshooting tips:")
        logger.info("1. Verify DICOM files are valid and contain image data")
        logger.info("2. Check file permissions")
        logger.info("3. Ensure pydicom can read your DICOM format")
    
    return converted_files

def batch_convert_with_options(input_dir="./data/NORMAL_DICOM", 
                              output_dir="./data/NORMAL_JPEG",
                              window_center=None, 
                              window_width=None, 
                              jpeg_quality=98):
    """
    Batch convert DICOM files with custom options.
    
    Args:
        input_dir (str): Input directory containing DICOM files
        output_dir (str): Output directory for JPEG files
        window_center (float): DICOM window center (optional)
        window_width (float): DICOM window width (optional)
        jpeg_quality (int): JPEG quality (1-100)
        
    Returns:
        dict: Conversion results with statistics
    """
    logger.info("=== Batch DICOM to JPEG Conversion ===")
    
    # Validation
    if not os.path.exists(input_dir):
        logger.error(f"Input directory not found: {input_dir}")
        return {"success": False, "error": "Input directory not found"}
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize converter
    converter = DicomConverter(output_quality=jpeg_quality)
    
    # Start conversion
    start_time = time.time()
    converted_files = converter.convert_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        window_center=window_center,
        window_width=window_width
    )
    end_time = time.time()
    
    # Calculate results
    total_files = len([f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))])
    conversion_time = end_time - start_time
    
    results = {
        "success": True,
        "total_files_found": total_files,
        "files_converted": len(converted_files),
        "conversion_time_seconds": round(conversion_time, 2),
        "converted_file_paths": converted_files,
        "output_directory": output_dir
    }
    
    logger.info(f"Conversion completed in {conversion_time:.2f} seconds")
    logger.info(f"Success rate: {len(converted_files)}/{total_files} files")
    
    return results

if __name__ == "__main__":
    # Enhanced main execution with multiple options
    logging.basicConfig(
        level=logging.INFO,  # Changed to INFO for cleaner output
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    logger.info("Starting DICOM to JPEG conversion process")
    
    # Option 1: Simple conversion using default directories
    logger.info("Option 1: Converting from default directories")
    converted_files = load_and_convert_normal_dicom()
    
    if converted_files:
        logger.info(f"✓ Conversion successful! {len(converted_files)} files converted")
        
        # Display first few converted files
        logger.info("Sample converted files:")
        for i, file_path in enumerate(converted_files[:3], 1):
            logger.info(f"  {i}. {file_path}")
        if len(converted_files) > 3:
            logger.info(f"  ... and {len(converted_files) - 3} more files")
    else:
        logger.error("✗ Conversion failed or no files converted")
        
        # Option 2: Try with debug logging for troubleshooting
        logger.info("Enabling debug mode for detailed error analysis...")
        debug_logger = logging.getLogger()
        debug_logger.setLevel(logging.DEBUG)
        
        logger.info("Retrying conversion with detailed logging...")
        batch_convert_with_options(
            input_dir="./data/NORMAL_DICOM",
            output_dir="./data/NORMAL_JPEG_DEBUG",
            jpeg_quality=95
        )
