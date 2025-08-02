"""
Test script to verify DICOM to JPEG conversion works correctly.
"""

import os
import logging
from dotenv import load_dotenv
from dicom_converter_fixed import convert_dicom_directory

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

def main():
    """Test DICOM conversion with the fixed converter."""
    logger.info("=== Testing DICOM to JPEG Conversion ===")
    
    # Load environment variables
    load_dotenv()
    
    # Get configuration
    input_dir = os.getenv("DICOM_INPUT_DIR", "./data/NORMAL_DICOM")
    output_dir = os.getenv("JPEG_OUTPUT_DIR", "./data/NORMAL_JPEG")
    window_center = os.getenv("DICOM_WINDOW_CENTER")
    window_width = os.getenv("DICOM_WINDOW_WIDTH")
    jpeg_quality = int(os.getenv("JPEG_QUALITY", "98"))
    
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Window center: {window_center}")
    logger.info(f"Window width: {window_width}")
    logger.info(f"JPEG quality: {jpeg_quality}")
    
    # Check if input directory exists
    if not os.path.exists(input_dir):
        logger.error(f"Input directory does not exist: {input_dir}")
        return False
    
    # List files in input directory
    try:
        files = os.listdir(input_dir)
        dicom_files = [f for f in files if f.lower().endswith(('.dcm', '.dicom')) or '.' not in f]
        logger.info(f"Found {len(dicom_files)} potential DICOM files:")
        for file_name in dicom_files:
            file_path = os.path.join(input_dir, file_name)
            file_size = os.path.getsize(file_path)
            logger.info(f"  - {file_name} ({file_size:,} bytes)")
    except Exception as e:
        logger.error(f"Error listing input files: {e}")
        return False
    
    # Convert window parameters to proper types
    if window_center:
        try:
            window_center = float(window_center)
        except ValueError:
            logger.warning(f"Invalid window center: {window_center}, using None")
            window_center = None
    
    if window_width:
        try:
            window_width = float(window_width)
        except ValueError:
            logger.warning(f"Invalid window width: {window_width}, using None")
            window_width = None
    
    # Run conversion
    logger.info("Starting conversion...")
    try:
        converted_files = convert_dicom_directory(
            input_dir=input_dir,
            output_dir=output_dir,
            window_center=window_center,
            window_width=window_width,
            quality=jpeg_quality
        )
        
        if converted_files:
            logger.info(f"✅ SUCCESS: {len(converted_files)} files converted!")
            logger.info("Converted files:")
            for i, file_path in enumerate(converted_files, 1):
                if os.path.exists(file_path):
                    file_size = os.path.getsize(file_path)
                    logger.info(f"  {i}. {os.path.basename(file_path)} ({file_size:,} bytes)")
            return True
        else:
            logger.error("❌ FAILED: No files were converted")
            return False
            
    except Exception as e:
        logger.error(f"❌ CONVERSION ERROR: {e}")
        logger.debug("Error details:", exc_info=True)
        return False

if __name__ == "__main__":
    success = main()
    
    if success:
        print("\n🎉 DICOM conversion test PASSED!")
        print("Your JPEG files should now be available in ./data/NORMAL_JPEG/")
    else:
        print("\n❌ DICOM conversion test FAILED.")
        print("Please check the logs above for details.")
