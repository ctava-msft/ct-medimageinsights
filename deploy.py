from azure.ai.ml import MLClient
from azure.ai.ml.entities import (
    ManagedOnlineEndpoint,
    ManagedOnlineDeployment,
    Model,
    Environment
)
from azure.identity import (
    DefaultAzureCredential,
    DeviceCodeCredential,
    AzureCliCredential,
    VisualStudioCodeCredential,
    ChainedTokenCredential
)
from azure.core.exceptions import ClientAuthenticationError
import os
import time
import logging
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

required_vars = [
    "SUBSCRIPTION_ID",
    "RESOURCE_GROUP", 
    "WORKSPACE_NAME",
    "AZURE_TENANT_ID"
]

for var in required_vars:
    if not os.getenv(var):
        logger.error(f"Missing required environment variable: {var}")
        raise ValueError(f"Missing required environment variable: {var}")

subscription_id = os.getenv("SUBSCRIPTION_ID")
resource_group = os.getenv("RESOURCE_GROUP")
workspace_name = os.getenv("WORKSPACE_NAME")
tenant_id = os.getenv("AZURE_TENANT_ID")
AZURE_ENVIRONMENT = os.getenv("AZURE_ENVIRONMENT", "non-production").lower()

# Model and endpoint configuration
MODEL_NAME = os.getenv("MODEL_NAME", "medimageinsights")
MODEL_VERSION = os.getenv("MODEL_VERSION", "10")
ENDPOINT_NAME = os.getenv("ENDPOINT_NAME", "medimageinsights-endpoint")
DEPLOYMENT_NAME = os.getenv("DEPLOYMENT_NAME", "medimageinsights-deployment")
MODEL_PATH = os.getenv("MODEL_PATH", "./models/medimageinsights/10")

def get_credential_with_retry(max_retries=3):
    """Get Azure credential with retry logic and environment-specific handling for storage accounts with disabled key auth"""
    logger.info(f"Initializing credentials for environment: {AZURE_ENVIRONMENT}")
    
    # Simplified credential chain focused on identity-based authentication
    # Removed storage token testing to avoid premature failures
    if AZURE_ENVIRONMENT == 'production':
        credential_chain = [
            ("DefaultAzureCredential", lambda: DefaultAzureCredential(
                tenant_id=tenant_id,
                exclude_environment_credential=False,
                exclude_managed_identity_credential=False,
                exclude_shared_token_cache_credential=True,
                exclude_visual_studio_code_credential=True,
                exclude_azure_cli_credential=False,
                exclude_interactive_browser_credential=True,
                exclude_powershell_credential=True
            )),
            ("AzureCliCredential", lambda: AzureCliCredential(tenant_id=tenant_id))
        ]
    else:
        credential_chain = [
            ("AzureCliCredential", lambda: AzureCliCredential(tenant_id=tenant_id)),
            ("DefaultAzureCredential", lambda: DefaultAzureCredential(
                tenant_id=tenant_id,
                exclude_environment_credential=False,
                exclude_managed_identity_credential=False,
                exclude_shared_token_cache_credential=False,
                exclude_visual_studio_code_credential=False,
                exclude_azure_cli_credential=False,
                exclude_interactive_browser_credential=False,
                exclude_powershell_credential=True
            )),
            ("VisualStudioCodeCredential", lambda: VisualStudioCodeCredential(tenant_id=tenant_id)),
            ("DeviceCodeCredential", lambda: DeviceCodeCredential(tenant_id=tenant_id))
        ]
    
    for cred_name, cred_factory in credential_chain:
        logger.info(f"Attempting authentication with {cred_name}...")
        
        for attempt in range(max_retries):
            try:
                credential = cred_factory()
                # Only test ARM management token to avoid storage permission issues during auth
                arm_token = credential.get_token("https://management.azure.com/.default")
                
                if arm_token and arm_token.token:
                    logger.info(f"✓ Successfully authenticated with {cred_name}")
                    return credential
            except ClientAuthenticationError as e:
                logger.warning(f"{cred_name} authentication failed (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2)
            except Exception as e:
                logger.debug(f"{cred_name} failed with unexpected error: {e}")
                break
    
    raise ClientAuthenticationError("Unable to authenticate with any credential type. Ensure you're logged in with 'az login' or have appropriate managed identity permissions.")

def initialize_ml_client():
    """Initialize ML client with proper authentication for storage accounts with disabled key auth"""
    logger.info("Initializing ML client...")
    try:
        credential = get_credential_with_retry()
        
        # Initialize ML client with explicit credential
        ml_client = MLClient(
            credential=credential,
            subscription_id=subscription_id,
            resource_group_name=resource_group,
            workspace_name=workspace_name,
        )
        
        # Test the client connection with basic workspace info
        try:
            workspace = ml_client.workspaces.get(name=workspace_name)
            logger.info(f"✓ Successfully connected to workspace: {workspace.name}")
        except Exception as e:
            logger.warning(f"Workspace connection test warning: {e}")
        
        logger.info("ML client initialized successfully")
        return ml_client
    except Exception as e:
        logger.error(f"Failed to initialize ML client: {e}")
        raise

def check_endpoint_exists(ml_client, endpoint_name):
    """Check if the online endpoint exists"""
    try:
        endpoint = ml_client.online_endpoints.get(name=endpoint_name)
        logger.info(f"Online endpoint '{endpoint_name}' already exists")
        return True
    except Exception as e:
        logger.info(f"Online endpoint '{endpoint_name}' does not exist: {e}")
        return False

def create_online_endpoint(ml_client, endpoint_name):
    """Create a managed online endpoint"""
    logger.info(f"Creating online endpoint: {endpoint_name}")
    try:
        endpoint = ManagedOnlineEndpoint(
            name=endpoint_name,
            description="Medical image insights endpoint for MLflow model",
            auth_mode="key",
            tags={"project": "medimageinsights", "purpose": "image-embedding", "model": "mlflow"}
        )
        
        logger.info(f"Initiating endpoint creation for: {endpoint_name}")
        operation = ml_client.online_endpoints.begin_create_or_update(endpoint)
        result = operation.result()
        logger.info(f"Online endpoint '{endpoint_name}' created successfully")
        return True
        
    except Exception as e:
        logger.error(f"Failed to create online endpoint '{endpoint_name}': {e}")
        raise

def get_workspace_storage_account(ml_client):
    """Get the storage account name associated with the ML workspace"""
    try:
        workspace = ml_client.workspaces.get(name=workspace_name)
        storage_account_url = workspace.storage_account
        # Extract storage account name from the full resource ID
        # Format: /subscriptions/.../storageAccounts/storageaccountname
        storage_account_name = storage_account_url.split('/')[-1]
        logger.info(f"Workspace storage account: {storage_account_name}")
        return storage_account_name
    except Exception as e:
        logger.error(f"Failed to get workspace storage account: {e}")
        return None

def check_storage_permissions(ml_client):
    """Check if user has proper storage permissions and provide guidance if not"""
    logger.info("Checking storage account permissions...")
    
    try:
        storage_account_name = get_workspace_storage_account(ml_client)
        if not storage_account_name:
            logger.warning("Could not determine workspace storage account name")
            return False
            
        logger.info(f"Workspace uses storage account: {storage_account_name}")
        logger.info("If you encounter authorization failures, run these commands:")
        logger.info("=" * 80)
        logger.info("# Get your user ID")
        logger.info("USER_ID=$(az ad signed-in-user show --query id -o tsv)")
        logger.info("echo \"Your User ID: $USER_ID\"")
        logger.info("")
        logger.info("# Assign Storage Blob Data Contributor role")
        logger.info(f"az role assignment create \\")
        logger.info(f"  --assignee $USER_ID \\")
        logger.info(f"  --role \"Storage Blob Data Contributor\" \\")
        logger.info(f"  --scope \"/subscriptions/{subscription_id}/resourceGroups/{resource_group}/providers/Microsoft.Storage/storageAccounts/{storage_account_name}\"")
        logger.info("")
        logger.info("# Verify the assignment")
        logger.info(f"az role assignment list \\")
        logger.info(f"  --assignee $USER_ID \\")
        logger.info(f"  --scope \"/subscriptions/{subscription_id}/resourceGroups/{resource_group}/providers/Microsoft.Storage/storageAccounts/{storage_account_name}\"")
        logger.info("=" * 80)
        
        return True
        
    except Exception as e:
        logger.warning(f"Could not check storage permissions: {e}")
        return False

def register_mlflow_model(ml_client, model_name, model_version, model_path):
    """Register MLflow model in Azure ML workspace with improved error handling"""
    logger.info(f"Registering MLflow model: {model_name} version {model_version}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path does not exist: {model_path}")
    
    # Check required MLflow files
    required_files = ["MLmodel", "conda.yaml"]
    for file_name in required_files:
        file_path = os.path.join(model_path, file_name)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Required MLflow file not found: {file_path}")
    
    try:
        # Check if model already exists
        try:
            existing_model = ml_client.models.get(name=model_name, version=model_version)
            logger.info(f"Model '{model_name}:{model_version}' already exists. Using existing model.")
            return existing_model
        except Exception:
            logger.info(f"Model '{model_name}:{model_version}' does not exist. Creating new model.")
        
        # Check storage permissions before attempting upload
        check_storage_permissions(ml_client)
        
        model = Model(
            name=model_name,
            version=model_version,
            path=model_path,
            type="mlflow_model",
            description="MedImageInsight MLflow model for medical image embeddings"
        )
        
        logger.info(f"Registering model from path: {model_path}")
        registered_model = ml_client.models.create_or_update(model)
        logger.info(f"Model '{model_name}:{model_version}' registered successfully")
        return registered_model
        
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Failed to register MLflow model: {error_msg}")
        
        # Provide specific guidance for common authorization errors
        if "AuthorizationFailure" in error_msg or "not authorized" in error_msg.lower():
            logger.error("")
            logger.error("🚨 AUTHORIZATION FAILURE - Storage Permission Issue 🚨")
            logger.error("")
            logger.error("This error indicates missing 'Storage Blob Data Contributor' permissions")
            logger.error("on the workspace storage account. Follow these steps to fix:")
            logger.error("")
            
            storage_account_name = get_workspace_storage_account(ml_client)
            if storage_account_name:
                logger.error("1. Run these commands in your terminal:")
                logger.error("")
                logger.error("   # Get your user ID")
                logger.error("   USER_ID=$(az ad signed-in-user show --query id -o tsv)")
                logger.error("")
                logger.error("   # Assign Storage Blob Data Contributor role")
                logger.error(f"   az role assignment create \\")
                logger.error(f"     --assignee $USER_ID \\")
                logger.error(f"     --role \"Storage Blob Data Contributor\" \\")
                logger.error(f"     --scope \"/subscriptions/{subscription_id}/resourceGroups/{resource_group}/providers/Microsoft.Storage/storageAccounts/{storage_account_name}\"")
                logger.error("")
                logger.error("2. Wait 5-10 minutes for permissions to propagate")
                logger.error("3. Re-run this deployment script")
                logger.error("")
                logger.error("To verify the assignment worked:")
                logger.error(f"   az role assignment list \\")
                logger.error(f"     --assignee $USER_ID \\")
                logger.error(f"     --scope \"/subscriptions/{subscription_id}/resourceGroups/{resource_group}/providers/Microsoft.Storage/storageAccounts/{storage_account_name}\"")
            else:
                logger.error("Could not determine storage account name. Please check manually:")
                logger.error(f"   az ml workspace show -n {workspace_name} -g {resource_group} --query storageAccount -o tsv")
                
            logger.error("")
            
        elif "KeyBasedAuthenticationNotPermitted" in error_msg:
            logger.error("Storage account has key-based authentication disabled.")
            logger.error("This is expected. Ensure you have identity-based permissions as shown above.")
        
        raise

def check_deployment_exists(ml_client, endpoint_name, deployment_name):
    """Check if the deployment exists on the endpoint"""
    try:
        deployment = ml_client.online_deployments.get(name=deployment_name, endpoint_name=endpoint_name)
        logger.info(f"Deployment '{deployment_name}' exists on endpoint '{endpoint_name}'")
        return True
    except Exception as e:
        logger.info(f"Deployment '{deployment_name}' not found on endpoint '{endpoint_name}': {e}")
        return False

def create_online_deployment(ml_client, endpoint_name, deployment_name, model_name, model_version):
    """Create a deployment for the MLflow model"""
    logger.info(f"Creating deployment: '{deployment_name}' for endpoint '{endpoint_name}'")
    
    try:
        model_reference = f"{model_name}:{model_version}"
        logger.info(f"Using model reference: {model_reference}")
        
        deployment = ManagedOnlineDeployment(
            name=deployment_name,
            endpoint_name=endpoint_name,
            model=model_reference,
            instance_type="Standard_DS3_v2",  # Larger instance for MLflow model
            instance_count=1,
            request_settings={
                "request_timeout_ms": 120000,  # 2 minutes for image processing
                "max_concurrent_requests_per_instance": 2,
                "max_queue_wait_ms": 1000
            },
            liveness_probe={
                "failure_threshold": 30,
                "success_threshold": 1,
                "timeout": 5,
                "period": 10,
                "initial_delay": 3000  # 3 seconds for MLflow startup
            },
            readiness_probe={
                "failure_threshold": 10,
                "success_threshold": 1,
                "timeout": 10,
                "period": 10,
                "initial_delay": 3000
            }
        )
        
        logger.info("Initiating deployment creation...")
        operation = ml_client.online_deployments.begin_create_or_update(deployment)
        result = operation.result()
        
        # Set traffic to 100% for this deployment
        logger.info("Configuring traffic allocation...")
        endpoint = ml_client.online_endpoints.get(name=endpoint_name)
        endpoint.traffic = {deployment_name: 100}
        ml_client.online_endpoints.begin_create_or_update(endpoint).result()
        
        logger.info(f"Deployment '{deployment_name}' created successfully with 100% traffic allocation")
        return True
        
    except Exception as e:
        logger.error(f"Failed to create deployment '{deployment_name}': {e}")
        raise

def get_endpoint_details(ml_client, endpoint_name):
    """Get endpoint details including scoring URI and keys"""
    try:
        endpoint = ml_client.online_endpoints.get(name=endpoint_name)
        keys = ml_client.online_endpoints.get_keys(name=endpoint_name)
        
        logger.info("Endpoint deployment completed successfully!")
        logger.info(f"Endpoint Name: {endpoint.name}")
        logger.info(f"Scoring URI: {endpoint.scoring_uri}")
        logger.info(f"Primary Key: {keys.primary_key[:20]}...")
        
        return {
            "name": endpoint.name,
            "scoring_uri": endpoint.scoring_uri,
            "primary_key": keys.primary_key
        }
        
    except Exception as e:
        logger.error(f"Failed to get endpoint details: {e}")
        raise

def main():
    """Main deployment function"""
    logger.info("=== Starting Medical Image Insights Model Deployment ===")
    
    try:
        # Initialize ML client
        ml_client = initialize_ml_client()
        
        # Step 1: Register MLflow model
        logger.info("Step 1: Registering MLflow model...")
        registered_model = register_mlflow_model(ml_client, MODEL_NAME, MODEL_VERSION, MODEL_PATH)
        
        # Step 2: Create or check endpoint
        logger.info("Step 2: Creating online endpoint...")
        if not check_endpoint_exists(ml_client, ENDPOINT_NAME):
            create_online_endpoint(ml_client, ENDPOINT_NAME)
        else:
            logger.info(f"Using existing endpoint: {ENDPOINT_NAME}")
        
        # Step 3: Create deployment
        logger.info("Step 3: Creating model deployment...")
        if not check_deployment_exists(ml_client, ENDPOINT_NAME, DEPLOYMENT_NAME):
            create_online_deployment(ml_client, ENDPOINT_NAME, DEPLOYMENT_NAME, MODEL_NAME, MODEL_VERSION)
        else:
            logger.info(f"Deployment '{DEPLOYMENT_NAME}' already exists")
        
        # Step 4: Get endpoint details
        logger.info("Step 4: Retrieving endpoint details...")
        endpoint_details = get_endpoint_details(ml_client, ENDPOINT_NAME)
        
        logger.info("=== Deployment Completed Successfully ===")
        logger.info("Update your .env file with the following values:")
        logger.info(f"SCORING_ENDPOINT_URL={endpoint_details['scoring_uri']}")
        logger.info(f"ENDPOINT_KEY={endpoint_details['primary_key']}")
        
    except Exception as e:
        logger.error(f"Deployment failed: {e}")
        raise

if __name__ == "__main__":
    main()
