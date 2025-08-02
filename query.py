from azure.ai.ml import MLClient
from azure.identity import (
    DefaultAzureCredential,
    InteractiveBrowserCredential
)
import json
import os
from dotenv import load_dotenv
import requests
import logging
from tqdm.auto import tqdm
import base64
import matplotlib.pyplot as plt
import numpy as np
import random
from typing import Dict, Any, List
from azure.cosmos import CosmosClient, exceptions
from sklearn.metrics.pairwise import cosine_similarity

from PIL import Image
import torchio as tio

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

required_vars = [
    "SEARCH_KEY",
    "SEARCH_SERVICE_NAME",
    "SEARCH_INDEX_NAME",
    "SUBSCRIPTION_ID",
    "RESOURCE_GROUP",
    "WORKSPACE_NAME",
    "ENDPOINT_NAME",
    "DEPLOYMENT_NAME",
    "COSMOSDB_ENDPOINT",
]

for var in required_vars:
    if not os.getenv(var):
        logger.error(f"Missing required environment variable: {var}")
        raise ValueError(f"Missing required environment variable: {var}")

cosmosdb_endpoint = os.getenv("COSMOSDB_ENDPOINT")
subscription_id = os.getenv("SUBSCRIPTION_ID")
resource_group = os.getenv("RESOURCE_GROUP")
workspace_name = os.getenv("WORKSPACE_NAME")
endpoint_name=os.getenv("ENDPOINT_NAME")
deployment_name=os.getenv("DEPLOYMENT_NAME")

def format_results_to_markdown(query: str, results: List[Dict[str, Any]]) -> str:
    """
    Format image query results to markdown format.
    
    Args:
        query: The natural language query
        results: List of result dictionaries with filename and score
        
    Returns:
        Formatted markdown string
    """
    markdown_content = f"# Image Search Results\n\n"
    markdown_content += f"**Query:** {query}\n\n"
    markdown_content += f"**Number of Results:** {len(results)}\n\n"
    
    markdown_content += "## Top Matches\n\n"
    
    for idx, result in enumerate(results, 1):
        markdown_content += f"### Result {idx}\n"
        markdown_content += f"- **File:** `{result['filename']}`\n"
        markdown_content += f"- **Similarity Score:** {result['score']:.4f}\n"
        markdown_content += f"- **Image:** ![Result {idx}]({result['filename']})\n\n"
    
    markdown_content += "---\n\n"
    return markdown_content

def run_query(query):
    logger.info(f"Running query: {query}")

    try:
        credential = DefaultAzureCredential()
        credential.get_token("https://management.azure.com/.default")
    except Exception as ex:
        credential = InteractiveBrowserCredential()

    workspace_ml_client = MLClient(
        credential=credential,
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace_name,
    )

    TEXT_QUERY = query
    K = 4  # number of results to retrieve
    _REQUEST_FILE_NAME = "request.json"

    def make_request_text(text_sample):
        request_json = {
            "input_data": {
                "columns": ["image", "text"],
                "data": [["", text_sample]],
            }
        }

        with open(_REQUEST_FILE_NAME, "wt") as f:
            json.dump(request_json, f)

    make_request_text(TEXT_QUERY)
    response = workspace_ml_client.online_endpoints.invoke(
        endpoint_name=endpoint_name,
        deployment_name=deployment_name,
        request_file=_REQUEST_FILE_NAME,
    )
    response = json.loads(response)
    QUERY_TEXT_EMBEDDING = response[0]["text_features"]
    QUERY_TEXT_EMBEDDING = np.squeeze(QUERY_TEXT_EMBEDDING)  # Ensure it's 1D

    # Enhanced logging for embedding
    logger.debug(f"Query Text Embedding: {QUERY_TEXT_EMBEDDING}")

    # Initialize Cosmos DB client
    client = CosmosClient(cosmosdb_endpoint, credential=credential, consistency_level="Session")
    database = client.get_database_client('cosmoscopilotdb')  # Use your database name
    container = database.get_container_client('images')  # Use your container name

    # Fetch items from Cosmos DB
    items = list(container.read_all_items())
    stored_embeddings = [np.squeeze(item['embedding']) for item in items]  # Ensure each embedding is 1D
    filenames = [item.get('filename', 'unknown') for item in items]  # Adjust as needed

    # Compute cosine similarity
    similarities = cosine_similarity([QUERY_TEXT_EMBEDDING], stored_embeddings)[0]

    # Get top K results
    K = 4
    top_k_indices = similarities.argsort()[-K:][::-1]
    top_k_filenames = [filenames[i] for i in top_k_indices]
    top_k_scores = [similarities[i] for i in top_k_indices]

    # Prepare results for markdown
    results = [
        {"filename": filename, "score": score}
        for filename, score in zip(top_k_filenames, top_k_scores)
    ]

    # Plot results
    _, axes = plt.subplots(nrows=1, ncols=K, figsize=(16, 4))
    for ax in axes:
        ax.axis("off")

    for idx, (filename, score) in enumerate(zip(top_k_filenames, top_k_scores)):
        pil_image = Image.open(filename)
        axes[idx].imshow(np.asarray(pil_image), aspect="auto")
        axes[idx].set_title(f"Score: {score:.4f}", fontsize=12)

    plt.show()
    
    # Generate random suffix for output file
    random_suffix = random.randint(1000, 9999)
    output_file = f"image_search_results_{random_suffix}.md"
    
    try:
        # Get current working directory for debugging
        current_dir = os.getcwd()
        full_path = os.path.join(current_dir, output_file)
        logger.info(f"Attempting to save results to: {full_path}")
        
        # Save results to markdown file
        markdown_content = format_results_to_markdown(query, results)
        logger.info(f"Generated markdown content length: {len(markdown_content)} characters")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        # Verify file was created
        if os.path.exists(output_file):
            file_size = os.path.getsize(output_file)
            logger.info(f"Results successfully saved to {output_file} (size: {file_size} bytes)")
            print(f"Results saved to: {full_path}")
        else:
            logger.error(f"File {output_file} was not created")
            
    except Exception as e:
        logger.error(f"Error saving markdown file: {str(e)}")
        print(f"Error saving results: {str(e)}")

    # Demonstrate SegmentMorphAgent with the top result
    # if top_k_filenames:
    #     try:
    #         # Load the top-ranked image for morphing demonstration
    #         top_image_path = top_k_filenames[0]
    #         logger.info(f"Demonstrating image morphing on top result: {top_image_path}")
            
    #         # Load image data
    #         pil_image = Image.open(top_image_path)
    #         image_data = np.array(pil_image)
            
    #         # Create sample edge coordinates (for demonstration)
    #         # In a real scenario, these would come from edge detection algorithms
    #         height, width = image_data.shape[:2]
    #         thin_edges_coordinates = [(y, x) for y in range(height//4, 3*height//4, 10) 
    #                                 for x in range(width//4, 3*width//4, 10)]
    #         thin_edges = np.zeros((height, width), dtype=bool)
    #         for y, x in thin_edges_coordinates:
    #             if y < height and x < width:
    #                 thin_edges[y, x] = True
            
    #         # Sample layers data (for demonstration)
    #         layers_data = {"layer1": {"thickness": 5, "material": "sample"}}
            
    #         # Create output directory for morphed results
    #         morph_output_dir = os.path.join(current_dir, f"morph_output_{random_suffix}")
            
    #         # Ask user if they want to enable TorchIO augmentations
    #         use_torchio = input("Enable TorchIO augmentations? (y/n): ").lower().startswith('y')
            
    #         # Initialize SegmentMorphAgent
    #         morph_agent = SegmentMorphAgent(
    #             output_dir=morph_output_dir,
    #             image_data=image_data,
    #             thin_edges_coordinates=thin_edges_coordinates,
    #             thin_edges=thin_edges,
    #             layers_data=layers_data,
    #             enable_torchio_augmentations=use_torchio
    #         )
            
    #         # Generate morphed outputs
    #         morph_agent.generate_outputs()
            
    #         logger.info(f"Image morphing completed. Results saved to: {morph_output_dir}")
    #         print(f"Morphed images available in: {morph_output_dir}")
            
        # except Exception as e:
        #     logger.error(f"Error during image morphing: {str(e)}")
        #     print(f"Image morphing failed: {str(e)}")

# # SegmentMorphAgent class
# class SegmentMorphAgent:
#     """
#     Agent for segment morphing, now supporting plugins.
#     """
#     def __init__(self, output_dir, image_data, thin_edges_coordinates, thin_edges, layers_data, enable_torchio_augmentations=True):
#         super(SegmentMorphAgent, self).__init__()
#         self.output_dir = output_dir
#         self.image_data_orig = image_data
#         self.image_data_morphed = image_data.copy()
#         self.thin_edges_coordinates = thin_edges_coordinates
#         self.thin_edges = thin_edges
#         self.layers_data = layers_data
#         self.plugins = []  # plugin registry
#         self.enable_torchio_augmentations = enable_torchio_augmentations

#     def register_plugin(self, plugin):
#         """Register a plugin for processing."""
#         self.plugins.append(plugin)

#     def compare_images(self):
#         """
#         Compare image_data_orig and image_data_morphed and write differences to a file.
#         """
#         difference_image = np.abs(self.image_data_orig.astype(np.float32) - self.image_data_morphed.astype(np.float32))
#         threshold = 1e-5
#         differences = difference_image > threshold
#         if np.any(differences):
#             np.save(os.path.join(self.output_dir, "morphed_differences.npy"), differences)
#             with open(os.path.join(self.output_dir, "morphed_differences.json"), 'w', encoding='utf-8') as f:
#                 json.dump(differences.tolist(), f, indent=4)
#             difference_visual = (difference_image * differences).astype(np.uint8) * 255
#             image = Image.fromarray(difference_visual)
#             image.save(os.path.join(self.output_dir, 'morphed_differences.png'))
#             # Save x,y coordinates of changed pixels
#             changed_pixels = np.argwhere(differences)
#             coordinates = [{"x": int(x), "y": int(y)} for y, x, *rest in changed_pixels]
#             with open(os.path.join(self.output_dir, "morphed_differences_coordinates.json"), 'w', encoding='utf-8') as f:
#                 json.dump(coordinates, f, indent=4)
#         else:
#             print("No differences found.")

#     def apply_random_affine_within_layer_coordinates(self, scales=(0.9, 1.2), degrees=5, translation_pixels=10):
#         """
#         Apply tio.RandomAffine transformation with vertical translation
#         """
#         ## Apply transformation only within thin edges coordinates
#         mask = np.zeros(self.image_data_morphed.shape[:2], dtype=bool)
#         for (y, x) in self.thin_edges_coordinates:
#             mask[y, x] = True
        
#         if self.enable_torchio_augmentations:
#             ### Transforms Definitions - Start
#             # transforms_dict = {
#             #     tio.RandomAffine(
#             #         scales=scales,
#             #         degrees=degrees,
#             #         translation=(0, translation_pixels)# / self.image_data_morphed.shape[0])
#             #     ): 0.70,
#             #     tio.RandomElasticDeformation(): 0.20,
#             #     tio.RandomFlip(): 0.10
#             # }
#             # transform = tio.Compose(transforms_dict)
#             # transform = tio.RandomAffine(
#             #         scales=scales,
#             #         degrees=degrees,
#             #         translation=(0, translation_pixels)# / self.image_data_morphed.shape[0])
#             #     )
#             transform = tio.RandomElasticDeformation()
#             ### Transforms Definitions - End
            
#             region = self.image_data_orig.copy()
#             region[~mask] = 0
#             tensor = np.expand_dims(region, axis=0)
#             scalar_image = tio.ScalarImage(tensor=tensor)
#             transformed = transform(scalar_image)
#             transformed_region = transformed.tensor.squeeze(0).numpy()
#             self.image_data_morphed[mask] = transformed_region[mask]
#         else:
#             # Simple fallback without TorchIO - apply basic numpy-based transformation
#             logger.info("TorchIO augmentations disabled. Applying basic transformation.")
#             # Apply a simple translation as fallback
#             region = self.image_data_orig.copy()
#             # Simple vertical shift within masked region
#             shift_pixels = min(translation_pixels, 5)  # Limit shift when TorchIO is off
#             shifted_region = np.roll(region, shift_pixels, axis=0)
#             self.image_data_morphed[mask] = shifted_region[mask]
        
#         # Ensure output directory exists
#         os.makedirs(self.output_dir, exist_ok=True)
        
#         np.save(os.path.join(self.output_dir, "morphed_image.npy"), self.image_data_morphed)
#         image = Image.fromarray(self.image_data_morphed.astype(np.uint8))
#         image.save(os.path.join(self.output_dir, 'morphed_image.png'))
#         logger.info(f"Morphed image saved to {self.output_dir}")

#     def generate_outputs(self):
#         """
#         Generate morphed images.
#         Parameters:
#             N/A
#         Returns:
#             N/A
#         """
#         logger.info("Starting image morphing process...")
#         # Apply random affine transformation to the image within layer coordinates
#         self.apply_random_affine_within_layer_coordinates(translation_pixels=100)
#         # Compare the original and morphed images
#         self.compare_images()
#         # Process through registered plugins if required
#         for plugin in self.plugins:
#             plugin(self)
#         logger.info("Image morphing process completed.")

def main():
    logger.info("Starting query script execution.")
    print("Ready to accept your question.")
    query = input("What type of images: ")
    run_query(query)
    
    # Optional: Demonstrate standalone morphing
    # standalone_morph = input("Run standalone image morphing demo? (y/n): ").lower().startswith('y')
    # if standalone_morph:
    #     try:
    #         # Create sample image data for demonstration
    #         sample_image = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    #         height, width = sample_image.shape[:2]
            
    #         # Sample coordinates
    #         thin_edges_coordinates = [(y, x) for y in range(50, 150, 5) for x in range(50, 150, 5)]
    #         thin_edges = np.zeros((height, width), dtype=bool)
    #         for y, x in thin_edges_coordinates:
    #             thin_edges[y, x] = True
            
    #         layers_data = {"demo_layer": {"thickness": 3}}
            
    #         # Create output directory
    #         demo_output_dir = os.path.join(os.getcwd(), "demo_morph_output")
            
    #         # Ask about TorchIO usage
    #         use_torchio = input("Enable TorchIO for demo? (y/n): ").lower().startswith('y')
            
    #         # Initialize and run morphing
    #         demo_agent = SegmentMorphAgent(
    #             output_dir=demo_output_dir,
    #             image_data=sample_image,
    #             thin_edges_coordinates=thin_edges_coordinates,
    #             thin_edges=thin_edges,
    #             layers_data=layers_data,
    #             enable_torchio_augmentations=use_torchio
    #         )
            
    #         demo_agent.generate_outputs()
    #         print(f"Demo morphing completed. Check: {demo_output_dir}")
            
        # except Exception as e:
        #     logger.error(f"Demo morphing failed: {str(e)}")

if __name__ == "__main__":
    main()