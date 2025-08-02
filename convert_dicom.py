"""
Dedicated script to convert DICOM files from NORMAL_DICOM to NORMAL_JPEG directory.
"""

import os
import logging
import time
from dicom_converter import load_and_convert_normal_dicom, batch_convert_with_options

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('dicom_conversion.log')
    ]
)

logger = logging.getLogger(__name__)

def main():
    """Main conversion function."""
    logger.info("=" * 60)
    logger.info("DICOM TO JPEG CONVERSION SCRIPT")
    logger.info("=" * 60)
    
    # Check directories
    input_dir = "./data/NORMAL_DICOM"
    output_dir = "./data/NORMAL_JPEG"
    
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    
    # Verify input directory exists
    if not os.path.exists(input_dir):
        logger.error(f"❌ Input directory does not exist: {input_dir}")
        logger.info("Please create the directory and place your DICOM files there")
        logger.info("Example structure:")
        logger.info("  data/")
        logger.info("  └── NORMAL_DICOM/")
        logger.info("      ├── file1.dcm")
        logger.info("      ├── file2.dcm")
        logger.info("      └── ...")
        return False
    
    # List input files
    try:
        input_files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        logger.info(f"📁 Found {len(input_files)} files in input directory")
        
        if not input_files:
            logger.warning("⚠️ No files found in input directory")
            return False
            
        # Show sample files
        logger.info("Sample files:")
        for i, filename in enumerate(input_files[:5], 1):
            file_path = os.path.join(input_dir, filename)
            file_size = os.path.getsize(file_path)
            logger.info(f"  {i}. {filename} ({file_size:,} bytes)")
        
        if len(input_files) > 5:
            logger.info(f"  ... and {len(input_files) - 5} more files")
            
    except Exception as e:
        logger.error(f"❌ Error accessing input directory: {e}")
        return False
    
    # Start conversion
    logger.info("🔄 Starting DICOM to JPEG conversion...")
    start_time = time.time()
    
    try:
        # Use the enhanced batch conversion function
        results = batch_convert_with_options(
            input_dir=input_dir,
            output_dir=output_dir,
            window_center=None,  # Auto-windowing
            window_width=None,   # Auto-windowing
            jpeg_quality=98      # High quality for medical images
        )
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Display results
        if results["success"]:
            converted_count = results["files_converted"]
            total_count = results["total_files_found"]
            
            logger.info("=" * 60)
            logger.info("CONVERSION RESULTS")
            logger.info("=" * 60)
            logger.info(f"✅ Conversion completed successfully!")
            logger.info(f"📊 Files processed: {total_count}")
            logger.info(f"✅ Files converted: {converted_count}")
            logger.info(f"❌ Files failed: {total_count - converted_count}")
            logger.info(f"⏱️ Total time: {total_time:.2f} seconds")
            logger.info(f"📂 Output directory: {results['output_directory']}")
            
            if converted_count > 0:
                logger.info(f"🎯 Success rate: {(converted_count/total_count)*100:.1f}%")
                
                # List converted files
                logger.info("\n📋 Converted files:")
                for i, jpeg_file in enumerate(results["converted_file_paths"], 1):
                    if os.path.exists(jpeg_file):
                        file_size = os.path.getsize(jpeg_file)
                        logger.info(f"  {i}. {os.path.basename(jpeg_file)} ({file_size:,} bytes)")
                        
                return True
            else:
                logger.warning("⚠️ No files were successfully converted")
                return False
        else:
            logger.error(f"❌ Conversion failed: {results.get('error', 'Unknown error')}")
            return False
            
    except Exception as e:
        logger.error(f"❌ Conversion process failed: {e}")
        logger.debug("Error details:", exc_info=True)
        return False

if __name__ == "__main__":
    success = main()
    
    if success:
        print("\n🎉 DICOM conversion completed successfully!")
        print("Your JPEG files are ready in the ./data/NORMAL_JPEG directory")
    else:
        print("\n❌ DICOM conversion failed.")
        print("Please check the logs above for details.")
        print("Common issues:")
        print("  - DICOM files are not valid or corrupted")
        print("  - DICOM files don't contain image pixel data")
        print("  - File permission issues")
        print("  - Missing pydicom dependency")
