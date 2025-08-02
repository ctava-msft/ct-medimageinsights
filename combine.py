from PIL import Image
import numpy as np

# Replace these with your actual file names
image_ct = "image2.png"       # CT angiography image
image_white = "image1.png"    # White background image

# Open both images
ct_img = Image.open(image_ct)
white_img = Image.open(image_white)

# Remove white border/padding from CT image
def remove_white_border(img):
    """Remove white/near-white border from image"""
    img_array = np.array(img)
    
    # Convert to grayscale for border detection
    if len(img_array.shape) == 3:
        gray = np.mean(img_array, axis=2)
    else:
        gray = img_array
    
    # Find non-white pixels (threshold can be adjusted)
    non_white = gray < 240  # Adjust threshold as needed
    
    # Find bounding box of non-white content
    rows = np.any(non_white, axis=1)
    cols = np.any(non_white, axis=0)
    
    if not np.any(rows) or not np.any(cols):
        return img  # Return original if no content found
    
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    
    # Crop to content area
    return img.crop((cmin, rmin, cmax + 1, rmax + 1))

# Remove white border from CT image
ct_img_cropped = remove_white_border(ct_img)

# Use the full white background image (don't crop it)
# Crop the bottom half of the white background image
w_width, w_height = white_img.size
bottom_half = white_img.crop((0, w_height // 2, w_width, w_height))

# Resize images to maintain aspect ratio while fitting together
# Use the larger width to prevent cutoff
target_width = max(ct_img_cropped.width, bottom_half.width)
ct_img_resized = ct_img_cropped.resize((target_width, int(ct_img_cropped.height * target_width / ct_img_cropped.width)))
bottom_half_resized = bottom_half.resize((target_width, int(bottom_half.height * target_width / bottom_half.width)))

# Create a new canvas for vertical stacking
new_width = target_width
new_height = ct_img_resized.height + bottom_half_resized.height
combined = Image.new("RGB", (new_width, new_height), (255, 255, 255))

# Paste CT image on top and bottom half below it
combined.paste(ct_img_resized, (0, 0))
combined.paste(bottom_half_resized, (0, ct_img_resized.height))

# Save the combined image
combined.save("combined_ct_image.jpg")
print("Combined image saved as combined_ct_image.jpg")
