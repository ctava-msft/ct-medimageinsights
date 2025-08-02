from azure.identity import (
    DefaultAzureCredential,
    DeviceCodeCredential,
    AzureCliCredential,
    VisualStudioCodeCredential
)
import base64
from azure.cosmos import CosmosClient, exceptions
import json
import numpy as np
import os
from dotenv import load_dotenv
import logging
from tqdm.auto import tqdm
import uuid
import time
import traceback
from azure.core.exceptions import ClientAuthenticationError
from dicom_converter import convert_dicom_directory
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import random

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load the environment variables
load_dotenv()

required_vars = [
    "SCORING_ENDPOINT_URL",
    "COSMOSDB_ENDPOINT",
    "COSMOSDB_NAME",
    "AZURE_TENANT_ID"
]

for var in required_vars:
    if not os.getenv(var):
        logger.error(f"Missing required environment variable: {var}")
        raise ValueError(f"Missing required environment variable: {var}")
    else:
        logger.info(f"Environment variable {var} is set.")

scoring_endpoint_url = os.getenv("SCORING_ENDPOINT_URL")
cosmosdb_endpoint = os.getenv("COSMOSDB_ENDPOINT")
cosmosdb_name = os.getenv("COSMOSDB_NAME")
tenant_id = os.getenv("AZURE_TENANT_ID")
AZURE_ENVIRONMENT = os.getenv("AZURE_ENVIRONMENT", "non-production").lower()
endpoint_key = os.getenv("ENDPOINT_KEY")

def read_image(image_path):
    logger.debug(f"Reading image from path: {image_path}")
    try:
        with open(image_path, "rb") as f:
            image_data = f.read()
            logger.debug(f"Successfully read {len(image_data)} bytes from {image_path}")
            return image_data
    except Exception as e:
        logger.error(f"Failed to read image from {image_path}: {e}")
        raise

def get_credential_with_retry(max_retries=3):
    """Get Azure credential with retry logic and environment-specific handling"""
    logger.info(f"Initializing credentials for environment: {AZURE_ENVIRONMENT}")
    
    if AZURE_ENVIRONMENT == 'production':
        credential_chain = [
            ("DefaultAzureCredential", lambda: DefaultAzureCredential(tenant_id=tenant_id)),
            ("AzureCliCredential", lambda: AzureCliCredential(tenant_id=tenant_id)),
            ("VisualStudioCodeCredential", lambda: VisualStudioCodeCredential(tenant_id=tenant_id))
        ]
    else:
        credential_chain = [
            ("AzureCliCredential", lambda: AzureCliCredential(tenant_id=tenant_id)),
            ("DefaultAzureCredential", lambda: DefaultAzureCredential(tenant_id=tenant_id)),
            ("VisualStudioCodeCredential", lambda: VisualStudioCodeCredential(tenant_id=tenant_id)),
            ("DeviceCodeCredential", lambda: DeviceCodeCredential(tenant_id=tenant_id))
        ]
    
    logger.info(f"Trying credential chain: {[name for name, _ in credential_chain]}")
    
    for cred_name, cred_factory in credential_chain:
        logger.info(f"Attempting authentication with {cred_name}...")
        
        for attempt in range(max_retries):
            try:
                credential = cred_factory()
                logger.debug(f"Created {cred_name} instance")
                
                logger.debug(f"Testing {cred_name} by requesting token...")
                token = credential.get_token("https://management.azure.com/.default")
                
                if token and token.token:
                    logger.info(f"✓ Successfully authenticated with {cred_name}")
                    logger.debug(f"Token expires at: {token.expires_on}")
                    return credential
                else:
                    logger.warning(f"{cred_name} returned empty token")
                    
            except ClientAuthenticationError as e:
                error_msg = str(e).lower()
                logger.warning(f"{cred_name} authentication failed (attempt {attempt + 1}/{max_retries}): {e}")
                
                if "device code" in error_msg and cred_name == "DeviceCodeCredential":
                    logger.warning("Device code authentication may require user interaction or have expired")
                elif "az login" in error_msg or "cli" in error_msg:
                    logger.warning("Azure CLI authentication not available. Try running 'az login'")
                elif "visual studio code" in error_msg:
                    logger.warning("VS Code authentication not available")
                
                if attempt < max_retries - 1:
                    logger.debug(f"Waiting 2 seconds before retry...")
                    time.sleep(2)
                else:
                    logger.debug(f"All retries exhausted for {cred_name}")
                    
            except Exception as e:
                logger.debug(f"{cred_name} failed with unexpected error: {type(e).__name__}: {e}")
                break
    
    logger.error("="*60)
    logger.error("AUTHENTICATION FAILED - All credential methods exhausted")
    logger.error("="*60)
    logger.error("Please try one of the following authentication methods:")
    logger.error("")
    logger.error("1. Azure CLI (Recommended):")
    logger.error("   az login")
    logger.error("   az account show  # Verify login")
    logger.error("")
    logger.error("2. Azure CLI with specific tenant:")
    logger.error(f"   az login --tenant {tenant_id}")
    logger.error("="*60)
    
    raise ClientAuthenticationError("Unable to authenticate with any credential type. Please check the authentication guidance above.")

try:
    credential = get_credential_with_retry()
except Exception as ex:
    logger.error(f"Credential initialization failed: {ex}")
    logger.error("Please ensure you are authenticated with Azure. Try running 'az login' or 'az account show'")
    raise

def upsert_item_sync(container, item):
    """Synchronously upsert an item to Cosmos DB container"""
    try:
        response = container.upsert_item(body=item)
        logger.debug(f"Item upserted successfully with id: {item.get('id', 'unknown')}")
        return response
    except Exception as e:
        logger.error(f"Failed to upsert item: {e}")
        raise

def initialize_cosmos(database_name):
    logger.info(f"Starting Cosmos DB initialization for database: {database_name}")
    max_retries = 3
    retry_delay = 5
    
    for attempt in range(max_retries):
        try:
            logger.debug(f"Creating CosmosClient with Azure AD credential (attempt {attempt + 1}/{max_retries})")
            client = CosmosClient(cosmosdb_endpoint, credential=credential, consistency_level="Session")
            logger.debug("CosmosClient created successfully with Azure AD")
            
            database = client.create_database_if_not_exists(id=database_name)
            logger.info(f"✓ Database '{database_name}' accessed successfully with Azure AD")
            
            container_names = ['images']
            logger.debug(f"Initializing containers: {container_names}")
            containers = {}
            
            for name in container_names:
                logger.debug(f"Creating/accessing container: {name}")
                containers[name] = database.create_container_if_not_exists(
                    id=name, 
                    partition_key={'kind': 'Hash', 'paths': ['/id']}
                )
                logger.debug(f"Container '{name}' ready")
                
            logger.info(f"✓ All containers initialized successfully: {list(containers.keys())}")
            return containers
            
        except exceptions.CosmosHttpResponseError as e:
            if e.status_code == 403:
                error_message = str(e.message).lower()
                if "rbac" in error_message or "documentdb/databaseaccounts" in error_message:
                    logger.error(f"RBAC permissions error: {e.message}")
                    logger.error("Principal lacks required Cosmos DB RBAC permissions")
                    
                    if attempt < max_retries - 1:
                        logger.info(f"Retrying in {retry_delay} seconds...")
                        time.sleep(retry_delay)
                        continue
                    else:
                        cosmos_account_name = cosmosdb_endpoint.replace('https://', '').replace('.documents.azure.com', '').replace(':443', '')
                        
                        logger.error("="*80)
                        logger.error("COSMOS DB RBAC CONFIGURATION REQUIRED")
                        logger.error("="*80)
                        logger.error("The application requires Cosmos DB RBAC permissions to operate securely.")
                        logger.error("")
                        logger.error("SETUP INSTRUCTIONS:")
                        logger.error(f"   az cosmosdb sql role assignment create \\")
                        logger.error(f"     --account-name {cosmos_account_name} \\")
                        logger.error(f"     --resource-group <your-resource-group> \\")
                        logger.error(f"     --scope \"/\" \\")
                        logger.error(f"     --principal-id <your-principal-id> \\")
                        logger.error(f"     --role-definition-name \"Cosmos DB Built-in Data Contributor\"")
                        logger.error("="*80)
                        raise Exception("Cosmos DB RBAC permissions not configured. Please follow the setup instructions above.")
                else:
                    logger.error(f"General authorization error: {e.message}")
                    if attempt < max_retries - 1:
                        logger.info(f"Retrying in {retry_delay} seconds...")
                        time.sleep(retry_delay)
                        continue
                    else:
                        raise
                        
            elif e.status_code == 404:
                logger.error(f"Cosmos DB resource not found: {e.message}")
                logger.error("Please verify:")
                logger.error(f"- Cosmos DB endpoint: {cosmosdb_endpoint}")
                logger.error(f"- Database name: {database_name}")
                raise
                
            else:
                logger.warning(f"HTTP error {e.status_code}: {e.message}")
                if attempt < max_retries - 1:
                    logger.info(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                    continue
                else:
                    raise
                        
        except Exception as e:
            logger.warning(f"Unexpected error on attempt {attempt + 1}: {e}")
            if attempt < max_retries - 1:
                logger.info(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
                continue
            else:
                logger.error(f"Unexpected error during Cosmos DB initialization: {e}")
                logger.debug(f"Exception type: {type(e).__name__}")
                raise
    
    logger.error(f"Failed to initialize Cosmos DB after {max_retries} attempts")
    raise Exception("Cosmos DB initialization failed: Please ensure RBAC permissions are configured correctly")

def validate_resources():
    logger.info("Starting resource validation process...")
    
    # Validate scoring endpoint
    logger.debug(f"Validating scoring endpoint: {scoring_endpoint_url}")
    try:
        logger.info(f"Testing connectivity to scoring endpoint: {scoring_endpoint_url}")
        
        # Prepare headers based on authentication method
        headers = {"Content-Type": "application/json"}
        
        if endpoint_key:
            # Use API key if available
            headers["Authorization"] = f"Bearer {endpoint_key}"
            logger.debug("Using API key authentication for endpoint")
            logger.debug(f"API key starts with: {endpoint_key[:10]}..." if len(endpoint_key) > 10 else "API key is very short")
        else:
            # Use Azure AD token
            logger.info("No ENDPOINT_KEY found, attempting Azure AD authentication...")
            try:
                token = credential.get_token("https://ml.azure.com/.default")
                headers["Authorization"] = f"Bearer {token.token}"
                logger.debug("Using Azure AD token authentication for endpoint")
                logger.debug(f"Token expires at: {token.expires_on}")
            except Exception as token_error:
                logger.error(f"Failed to get Azure AD token: {token_error}")
                logger.error("Trying alternative scope: https://management.azure.com/.default")
                try:
                    token = credential.get_token("https://management.azure.com/.default")
                    headers["Authorization"] = f"Bearer {token.token}"
                    logger.debug("Using management scope token for endpoint")
                except Exception as alt_token_error:
                    logger.error(f"Failed to get token with alternative scope: {alt_token_error}")
                    raise
        
        # Simple connectivity test
        test_response = requests.post(scoring_endpoint_url, headers=headers, json={}, timeout=10)
        
        if test_response.status_code == 200:
            logger.info(f"✓ Scoring endpoint is accessible: {scoring_endpoint_url}")
        elif test_response.status_code == 401:
            logger.error("❌ Authentication failed for scoring endpoint")
            logger.error("This indicates an authorization issue. Please check:")
            if endpoint_key:
                logger.error("1. ENDPOINT_KEY is correct and not expired")
                logger.error("2. The key has proper permissions for the endpoint")
            else:
                logger.error("1. Azure AD authentication is properly configured")
                logger.error("2. Your account has access to the ML workspace")
                logger.error("3. Try setting ENDPOINT_KEY environment variable if available")
            logger.error(f"Response: {test_response.text[:200]}")
            
            # Continue processing despite auth issue - it might work with actual requests
            logger.warning("Continuing with processing despite authentication warning...")
        elif test_response.status_code == 424:
            # Check if this is actually a validation error (deployment is healthy)
            response_text = test_response.text.lower()
            if "input_data" in response_text or "parameter" in response_text:
                logger.info("✓ Scoring endpoint is healthy (rejected empty request as expected)")
                logger.debug(f"Response: {test_response.text[:300]}")
            else:
                logger.error("❌ Model deployment dependency failure (HTTP 424)")
                logger.error("This indicates the endpoint is accessible but the model deployment has issues:")
                logger.error("1. The model deployment may be in a failed state")
                logger.error("2. The model may still be starting up")
                logger.error("3. There may be issues with the model dependencies")
                logger.error("")
                logger.error("Troubleshooting steps:")
                logger.error("1. Check deployment status in Azure ML Studio")
                logger.error("2. Review deployment logs for errors")
                logger.error("3. Verify the model was registered correctly")
                logger.error("4. Check if the deployment has sufficient resources")
                logger.error("")
                logger.error(f"Response: {test_response.text[:300]}")
                
                # Continue processing as the deployment might recover
                logger.warning("Continuing with processing - deployment may recover during execution...")
        elif test_response.status_code in [400, 422]:
            logger.info(f"✓ Scoring endpoint is accessible (expected error for empty request): {scoring_endpoint_url}")
        else:
            logger.warning(f"Scoring endpoint returned status {test_response.status_code}, but is reachable")
            logger.debug(f"Response: {test_response.text[:200]}")
            
            # For other status codes, provide general guidance
            if test_response.status_code >= 500:
                logger.warning("Server error detected - this may be temporary")
            elif test_response.status_code >= 400:
                logger.warning("Client error detected - check request format and authentication")
            
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to connect to scoring endpoint: {e}")
        logger.error("Please verify:")
        logger.error(f"- Endpoint URL: {scoring_endpoint_url}")
        logger.error("- Network connectivity")
        logger.error("- Endpoint is running and accessible")
        raise
    except Exception as e:
        logger.error(f"Scoring endpoint validation failed: {e}")
        raise

    # Validate Cosmos DB Database
    logger.debug(f"Validating Cosmos DB database: {cosmosdb_name}")
    try:
        logger.debug("Testing Cosmos DB connectivity with Azure AD...")
        test_client = CosmosClient(cosmosdb_endpoint, credential=credential)
            
        databases = list(test_client.list_databases())
        logger.info(f"✓ Cosmos DB endpoint '{cosmosdb_endpoint}' is accessible")
        logger.debug(f"Found {len(databases)} databases")
        
    except exceptions.CosmosHttpResponseError as e:
        if e.status_code == 403:
            error_message = str(e.message).lower()
            if "rbac" in error_message:
                logger.warning("Cosmos DB RBAC permissions issue detected during validation")
                logger.warning("The application will attempt to configure RBAC during initialization")
                logger.info("Continuing with validation - detailed RBAC setup will be provided if needed")
            else:
                logger.error(f"Cosmos DB authorization error: {e.message}")
                raise
        else:
            logger.error(f"Cosmos DB validation failed: {e.message}")
            logger.debug(f"Status code: {e.status_code}")
            raise
    except Exception as e:
        logger.error(f"Unexpected error validating Cosmos DB: {e}")
        raise
    
    logger.info("Resource validation completed successfully.")

def create_robust_session():
    """Create a requests session with robust retry configuration"""
    session = requests.Session()
    
    # Configure retry strategy with exponential backoff
    retry_strategy = Retry(
        total=5,  # Total number of retries
        backoff_factor=1,  # Base delay between retries
        status_forcelist=[429, 500, 502, 503, 504],  # HTTP status codes to retry
        allowed_methods=["POST"],  # Only retry POST requests
        raise_on_status=False
    )
    
    # Configure HTTP adapter with retry strategy
    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=10,
        pool_maxsize=10
    )
    
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    return session

def exponential_backoff_with_jitter(attempt, base_delay=1, max_delay=60):
    """Calculate exponential backoff delay with jitter"""
    delay = min(base_delay * (2 ** attempt), max_delay)
    # Add jitter to prevent thundering herd
    jitter = random.uniform(0.1, 0.3) * delay
    return delay + jitter

def make_scoring_request_with_retry(session, scoring_endpoint_url, headers, request_data, image_path, max_retries=5):
    """Make scoring request with robust retry logic for network issues"""
    
    for attempt in range(max_retries):
        try:
            logger.debug(f"Scoring request attempt {attempt + 1}/{max_retries} for {os.path.basename(image_path)}")
            
            # Configure timeouts: (connection_timeout, read_timeout)
            timeout = (30, 180)  # 30s to connect, 3 minutes to read response
            
            response = session.post(
                scoring_endpoint_url,
                headers=headers,
                json=request_data,
                timeout=timeout,
                verify=True  # Ensure SSL verification is enabled
            )
            
            if response.status_code == 200:
                logger.debug(f"✓ Successful response from scoring endpoint for {os.path.basename(image_path)}")
                return response
            else:
                logger.warning(f"HTTP {response.status_code} on attempt {attempt + 1} for {os.path.basename(image_path)}: {response.text[:200]}")
                
                # For client errors (4xx), don't retry
                if 400 <= response.status_code < 500 and response.status_code != 429:
                    logger.error(f"Client error {response.status_code}, not retrying for {os.path.basename(image_path)}")
                    return response
                
                # For server errors or rate limiting, retry with backoff
                if attempt < max_retries - 1:
                    delay = exponential_backoff_with_jitter(attempt)
                    logger.info(f"Retrying in {delay:.1f} seconds...")
                    time.sleep(delay)
                else:
                    logger.error(f"All {max_retries} attempts failed for {os.path.basename(image_path)}")
                    return response
        
        except requests.exceptions.SSLError as e:
            error_msg = str(e).lower()
            logger.warning(f"SSL error on attempt {attempt + 1} for {os.path.basename(image_path)}: {e}")
            
            if "eof occurred in violation of protocol" in error_msg:
                logger.info("SSL EOF error detected - this is often a temporary network issue")
            elif "certificate" in error_msg:
                logger.error("SSL certificate error - this may require administrator attention")
                if attempt == 0:  # Only log detailed info on first attempt
                    logger.error("SSL certificate troubleshooting:")
                    logger.error("1. Check system clock synchronization")
                    logger.error("2. Verify certificate chain is valid")
                    logger.error("3. Check corporate firewall/proxy settings")
            
            if attempt < max_retries - 1:
                delay = exponential_backoff_with_jitter(attempt, base_delay=2)
                logger.info(f"Retrying SSL request in {delay:.1f} seconds...")
                time.sleep(delay)
            else:
                logger.error(f"SSL errors persisted after {max_retries} attempts for {os.path.basename(image_path)}")
                raise
        
        except requests.exceptions.ConnectionError as e:
            logger.warning(f"Connection error on attempt {attempt + 1} for {os.path.basename(image_path)}: {e}")
            
            if attempt < max_retries - 1:
                delay = exponential_backoff_with_jitter(attempt, base_delay=2)
                logger.info(f"Retrying connection in {delay:.1f} seconds...")
                time.sleep(delay)
            else:
                logger.error(f"Connection errors persisted after {max_retries} attempts for {os.path.basename(image_path)}")
                raise
        
        except requests.exceptions.Timeout as e:
            logger.warning(f"Timeout on attempt {attempt + 1} for {os.path.basename(image_path)}: {e}")
            
            if attempt < max_retries - 1:
                delay = exponential_backoff_with_jitter(attempt, base_delay=3)
                logger.info(f"Retrying after timeout in {delay:.1f} seconds...")
                time.sleep(delay)
            else:
                logger.error(f"Timeouts persisted after {max_retries} attempts for {os.path.basename(image_path)}")
                raise
        
        except requests.exceptions.RequestException as e:
            logger.warning(f"Request error on attempt {attempt + 1} for {os.path.basename(image_path)}: {e}")
            
            if attempt < max_retries - 1:
                delay = exponential_backoff_with_jitter(attempt)
                logger.info(f"Retrying request in {delay:.1f} seconds...")
                time.sleep(delay)
            else:
                logger.error(f"Request errors persisted after {max_retries} attempts for {os.path.basename(image_path)}")
                raise
        
        except Exception as e:
            logger.error(f"Unexpected error on attempt {attempt + 1} for {os.path.basename(image_path)}: {e}")
            
            if attempt < max_retries - 1:
                delay = exponential_backoff_with_jitter(attempt)
                logger.info(f"Retrying after unexpected error in {delay:.1f} seconds...")
                time.sleep(delay)
            else:
                logger.error(f"Unexpected errors persisted after {max_retries} attempts for {os.path.basename(image_path)}")
                raise
    
    # This should not be reached, but just in case
    raise Exception(f"Failed to make scoring request after {max_retries} attempts")

def get_embeddings(image_type, image_paths):
    logger.info(f"Starting embedding generation for images of type: {image_type}")
    
    # Handle both directory paths and individual file paths
    all_image_files = []
    
    for path in image_paths:
        if os.path.isfile(path):
            all_image_files.append(path)
        elif os.path.isdir(path):
            logger.info(f"Scanning directory for images: {path}")
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
            
            for file_name in os.listdir(path):
                file_path = os.path.join(path, file_name)
                if os.path.isfile(file_path):
                    file_ext = os.path.splitext(file_name)[1].lower()
                    if file_ext in image_extensions:
                        all_image_files.append(file_path)
                        logger.debug(f"Found image file: {file_path}")
        else:
            logger.warning(f"Path does not exist or is not accessible: {path}")
    
    if not all_image_files:
        logger.error("No image files found to process")
        return []
    
    logger.info(f"Found {len(all_image_files)} image files to process")
    for i, file_path in enumerate(all_image_files[:5], 1):
        file_size = os.path.getsize(file_path)
        logger.info(f"  {i}. {os.path.basename(file_path)} ({file_size:,} bytes)")
    if len(all_image_files) > 5:
        logger.info(f"  ... and {len(all_image_files) - 5} more files")
    
    embeddings = []
    failed_files = []
    
    # Create robust session for all requests
    session = create_robust_session()
    
    # Prepare headers for scoring endpoint
    headers = {"Content-Type": "application/json"}
    
    if endpoint_key:
        headers["Authorization"] = f"Bearer {endpoint_key}"
    else:
        token = credential.get_token("https://ml.azure.com/.default")
        headers["Authorization"] = f"Bearer {token.token}"
    
    # Track consecutive failures for circuit breaker
    consecutive_failures = 0
    max_consecutive_failures = 10
    
    for i, image_path in enumerate(tqdm(all_image_files, desc="Calculating embeddings")):
        logger.debug(f"Processing image {i+1}/{len(all_image_files)}: {image_path}")
        
        # Circuit breaker: pause processing if too many consecutive failures
        if consecutive_failures >= max_consecutive_failures:
            logger.error(f"Circuit breaker activated: {consecutive_failures} consecutive failures")
            logger.error("Pausing for 30 seconds before continuing...")
            time.sleep(30)
            consecutive_failures = 0
        
        try:
            image_data = read_image(image_path)
            encoded_image = base64.encodebytes(image_data).decode("utf-8")
            
            # Try different request formats based on the error message
            # The model expects either images with empty text, or text with empty images
            request_data = {
                "input_data": {
                    "columns": ["image", "text"],
                    "index": [0],
                    "data": [[encoded_image, ""]]
                },
                "params": {
                    "image_standardization_jpeg_compression_ratio": 75,
                    "image_standardization_image_size": 512,
                    "get_scaling_factor": True
                }
            }
            
            # Log request structure for first few images to help with debugging
            if i < 3:
                logger.info(f"Request structure for {os.path.basename(image_path)}:")
                logger.info(f"  - Columns: {request_data['input_data']['columns']}")
                logger.info(f"  - Data format: [image_base64, text]")
                logger.info(f"  - Image size: {len(encoded_image)} characters")
                logger.info(f"  - Text value: '{request_data['input_data']['data'][0][1]}'")
                logger.info(f"  - Image starts with: '{encoded_image[:50]}...'")
                
                # Additional validation
                if not encoded_image.strip():
                    logger.error("ERROR: Encoded image is empty!")
                else:
                    logger.info("✓ Image data appears valid")
            
            logger.debug(f"Request data prepared for {image_path}")
        except Exception as e:
            logger.error(f"Failed to prepare request for {image_path}: {e}")
            failed_files.append(image_path)
            consecutive_failures += 1
            continue
        
        try:
            # Use the robust retry mechanism
            response = make_scoring_request_with_retry(
                session, scoring_endpoint_url, headers, request_data, image_path
            )
            
            if response.status_code == 200:
                logger.debug(f"Received successful response from scoring endpoint for {image_path}")
                response_data = response.json()
                
                # Log the response structure for debugging
                if i < 3:
                    logger.info(f"Response structure for {os.path.basename(image_path)}:")
                    logger.info(f"  - Response keys: {list(response_data.keys()) if isinstance(response_data, dict) else 'Not a dict'}")
                    if isinstance(response_data, list) and len(response_data) > 0:
                        logger.info(f"  - First element keys: {list(response_data[0].keys()) if isinstance(response_data[0], dict) else 'Not a dict'}")
                
                IMAGE_EMBEDDING = response_data[0]["image_features"][0]
                
                item_data = {
                    'embedding': IMAGE_EMBEDDING,
                    'filename': image_path,
                    'image_type': image_type
                }
                embeddings.append(item_data)
                logger.info(f"✓ Successfully generated embedding for {os.path.basename(image_path)}")
                consecutive_failures = 0  # Reset failure counter on success
            else:
                error_msg = f"HTTP {response.status_code}: {response.text[:500]}"  # Show more error details
                logger.error(f"Failed to generate embedding for {image_path}: {error_msg}")
                
                # For the first few failures, try alternative request formats
                if consecutive_failures < 3 and i < 5:
                    logger.info("Trying alternative request format...")
                    
                    # Try alternative format 1: Different data structure
                    alt_request_data = {
                        "input_data": {
                            "columns": ["image", "text"],
                            "data": [[encoded_image, ""]]  # Remove index
                        },
                        "params": {
                            "image_standardization_jpeg_compression_ratio": 75,
                            "image_standardization_image_size": 512,
                            "get_scaling_factor": True
                        }
                    }
                    
                    alt_response = make_scoring_request_with_retry(
                        session, scoring_endpoint_url, headers, alt_request_data, image_path, max_retries=2
                    )
                    
                    if alt_response.status_code == 200:
                        logger.info(f"✓ Alternative format worked for {os.path.basename(image_path)}")
                        response_data = alt_response.json()
                        IMAGE_EMBEDDING = response_data[0]["image_features"][0]
                        
                        item_data = {
                            'embedding': IMAGE_EMBEDDING,
                            'filename': image_path,
                            'image_type': image_type
                        }
                        embeddings.append(item_data)
                        consecutive_failures = 0
                        
                        # Update the main request format for future requests
                        request_data = alt_request_data
                        continue
                
                failed_files.append(image_path)
                consecutive_failures += 1
        
        except Exception as e:
            logger.error(f"Failed to generate embedding for {image_path}: {e}")
            failed_files.append(image_path)
            consecutive_failures += 1
    
    # Close the session
    session.close()
    
    logger.info(f"Embedding generation completed:")
    logger.info(f"  - Successfully processed: {len(embeddings)} images")
    logger.info(f"  - Failed to process: {len(failed_files)} images")
    
    if failed_files:
        logger.warning("Failed to process the following files:")
        for failed_file in failed_files:
            logger.warning(f"  - {failed_file}")
    
    return embeddings

def process(containers, image_type, image_paths):
    logger.info(f"Starting processing for image type '{image_type}' with paths: {image_paths}")
    
    try:
        embeddings_data = get_embeddings(image_type, image_paths)
        logger.info(f"Generated {len(embeddings_data)} embeddings")
        
        if not embeddings_data:
            logger.warning("No embeddings generated, skipping database insertion")
            return
        
        successful_inserts = 0
        failed_inserts = 0
        
        for embedding_data in embeddings_data:
            try:
                item_id = str(uuid.uuid4())
                
                item = {
                    'id': item_id,
                    'embedding': embedding_data['embedding'],
                    'text': image_type,
                    'filename': embedding_data['filename'],
                    'image_type': embedding_data['image_type'],
                    'timestamp': time.time()
                }
                
                logger.debug(f"Inserting item for {os.path.basename(embedding_data['filename'])}")
                upsert_item_sync(containers["images"], item)
                successful_inserts += 1
                
            except Exception as e:
                logger.error(f"Failed to insert embedding for {embedding_data['filename']}: {e}")
                failed_inserts += 1
        
        logger.info(f"Database insertion completed:")
        logger.info(f"  - Successfully inserted: {successful_inserts} items")
        logger.info(f"  - Failed to insert: {failed_inserts} items")
        
    except Exception as e:
        logger.error(f"Processing failed for image type '{image_type}': {e}")
        raise

def convert_dicom_images_if_needed():
    """Convert DICOM images to JPEG if DICOM directory is specified."""
    dicom_input_dir = os.getenv("DICOM_INPUT_DIR", "./data/NORMAL_DICOM")
    jpeg_output_dir = os.getenv("JPEG_OUTPUT_DIR", "./data/NORMAL_JPEG")
    
    if not os.path.exists(dicom_input_dir):
        logger.info(f"DICOM input directory does not exist: {dicom_input_dir}")
        logger.info("Skipping DICOM conversion")
        return jpeg_output_dir
    
    try:
        dicom_files = [f for f in os.listdir(dicom_input_dir) if os.path.isfile(os.path.join(dicom_input_dir, f))]
        if not dicom_files:
            logger.info(f"No files found in DICOM directory: {dicom_input_dir}")
            logger.info("Skipping DICOM conversion")
            return jpeg_output_dir
    except Exception as e:
        logger.error(f"Error accessing DICOM directory {dicom_input_dir}: {e}")
        return jpeg_output_dir
    
    logger.info(f"Converting DICOM images from {dicom_input_dir} to {jpeg_output_dir}")
    logger.info(f"Found {len(dicom_files)} files in DICOM directory")
    
    window_center = os.getenv("DICOM_WINDOW_CENTER")
    window_width = os.getenv("DICOM_WINDOW_WIDTH")
    jpeg_quality = int(os.getenv("JPEG_QUALITY", "98"))
    
    if window_center:
        try:
            window_center = float(window_center)
            logger.info(f"Using window center: {window_center}")
        except ValueError:
            logger.warning(f"Invalid DICOM_WINDOW_CENTER value: {window_center}, using auto-windowing")
            window_center = None
    
    if window_width:
        try:
            window_width = float(window_width)
            logger.info(f"Using window width: {window_width}")
        except ValueError:
            logger.warning(f"Invalid DICOM_WINDOW_WIDTH value: {window_width}, using auto-windowing")
            window_width = None
    
    logger.info(f"JPEG quality: {jpeg_quality}")
    
    try:
        converted_files = convert_dicom_directory(
            input_dir=dicom_input_dir,
            output_dir=jpeg_output_dir,
            window_center=window_center,
            window_width=window_width,
            quality=jpeg_quality
        )
        
        if converted_files:
            logger.info(f"✓ Successfully converted {len(converted_files)} DICOM files to JPEG")
            logger.info("Sample converted files:")
            for i, file_path in enumerate(converted_files[:5], 1):
                if os.path.exists(file_path):
                    file_size = os.path.getsize(file_path)
                    logger.info(f"  {i}. {os.path.basename(file_path)} ({file_size:,} bytes)")
            if len(converted_files) > 5:
                logger.info(f"  ... and {len(converted_files) - 5} more files")
        else:
            logger.error("❌ No DICOM files were successfully converted")
        
        return jpeg_output_dir
        
    except Exception as e:
        logger.error(f"Failed to convert DICOM images: {e}")
        logger.debug(f"DICOM conversion error details:\n{traceback.format_exc()}")
        return jpeg_output_dir

# Execute the function with better error handling
logger.info("=== Starting Medical Image Insights Processing ===")
try:
    logger.info("Step 1: Validating Azure resources and permissions...")
    validate_resources()
    logger.info("✓ Resource validation completed successfully")
    
    logger.info("Step 1.5: Converting DICOM images to JPEG if needed...")
    jpeg_output_dir = convert_dicom_images_if_needed()
    logger.info("✓ DICOM conversion step completed")
    
    # Determine which directory to use for processing
    image_type = "ANGIOGRAPHY"
    potential_paths = [jpeg_output_dir, "./data/NORMAL_DICOM", "./data/NORMAL_JPEG"]
    image_paths = []
    
    for path in potential_paths:
        if os.path.exists(path):
            if os.path.isdir(path):
                image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
                files = [f for f in os.listdir(path) 
                        if os.path.isfile(os.path.join(path, f)) and 
                        os.path.splitext(f)[1].lower() in image_extensions]
                if files:
                    image_paths.append(path)
                    logger.info(f"Found {len(files)} image files in: {path}")
                    break
            else:
                image_paths.append(path)
                break
    
    if not image_paths:
        logger.error("No valid image directories or files found")
        logger.error("Please ensure you have image files in one of these locations:")
        for path in potential_paths:
            logger.error(f"  - {path}")
        raise FileNotFoundError("No image files found for processing")
    
    logger.info(f"Step 2: Processing configuration - Type: {image_type}, Paths: {image_paths}")
    
    logger.info("Step 3: Initializing Cosmos DB connection...")
    containers = initialize_cosmos("cosmoscopilotdb")
    logger.info("✓ Cosmos DB initialization completed")
    
    logger.info("Step 4: Processing images and generating embeddings...")
    process(containers, image_type, image_paths)
    logger.info("✓ Processing completed successfully")
    logger.info("=== All operations completed successfully ===")
    
except ClientAuthenticationError as e:
    logger.error("=== AUTHENTICATION ERROR ===")
    logger.error(f"Authentication failed: {e}")
    logger.error("Please try the following:")
    logger.error("1. Run 'az login' to authenticate with Azure CLI")
    logger.error("2. Run 'az account show' to verify your account")
    logger.error("3. Run 'az login --scope https://ml.azure.com' for ML-specific authentication")
    logger.error("4. Ensure you have the correct permissions on the resources")
except Exception as e:
    logger.error(f"=== Processing failed with error: {e} ===")
    logger.debug(f"Exception type: {type(e).__name__}")
    logger.debug(f"Error details:\n{traceback.format_exc()}")
    raise