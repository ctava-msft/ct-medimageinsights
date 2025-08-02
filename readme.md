# Introduction

This repo holds data, infrastructure and python scripts to ingest and query for images using the medimageinsight embeddings model.

# Motivation

Embeddings models provide a robust way to capture the semantic information of images, enabling efficient and meaningful indexing. By converting images into high-dimensional vectors, these models facilitate similarity searches, clustering, and classification tasks. The potential benefits include improved retrieval accuracy, reduced computational overhead, and the ability to uncover hidden patterns within image datasets.

# MedImageInsight

The specific embeddings model used in this repo. can be found here:
![MedImageInsight](https://aka.ms/medimageinsightpaper)

Here is an example of a combined CT image used in the analysis:

![Combined CT Image](combined_ct_image.jpg)

# Setup Azure Infrastructure

Issue the following commands: 
```bash
azd login
azd up
```

## Required RBAC Permissions Setup

After deploying the infrastructure, you need to configure the required permissions for the application to access Azure resources securely.

### 1. Cosmos DB RBAC Permissions

Grant the built-in Data Contributor role for Cosmos DB access:

**Quick Command (Copy and paste directly):**
```
az cosmosdb sql role assignment create --account-name "cosmos-5gzs66kuximsk" --resource-group "nyp-2" --scope "/" --principal-id $(az ad signed-in-user show --query id -o tsv) --role-definition-name "Cosmos DB Built-in Data Contributor"
```

**Step-by-Step Approach:**

1. First, get your user ID:
```
az ad signed-in-user show --query id -o tsv
```

2. Then create the role assignment (replace `YOUR_USER_ID` with the ID from step 1):
```
az cosmosdb sql role assignment create --account-name "cosmos-5gzs66kuximsk" --resource-group "nyp-2" --scope "/" --principal-id "e363bd17-f314-4160-8a2f-86f48d0ba127" --role-definition-name "Cosmos DB Built-in Data Contributor"
```

**Alternative using role definition ID:**
```
az cosmosdb sql role assignment create --account-name "cosmos-5gzs66kuximsk" --resource-group "nyp-2" --scope "/" --principal-id $(az ad signed-in-user show --query id -o tsv) --role-definition-id "00000000-0000-0000-0000-000000000002"
```

### 2. Azure ML Workspace Permissions

Grant Contributor role for ML workspace access:

**Quick Command (replace `YOUR_SUBSCRIPTION_ID` with your actual subscription ID):**
```
az role assignment create --assignee $(az ad signed-in-user show --query id -o tsv) --role "Contributor" --scope "/subscriptions/YOUR_SUBSCRIPTION_ID/resourceGroups/nyp-2"
```

**Step-by-Step Approach:**

1. Get your subscription ID:
```
az account show --query id -o tsv
```

2. Get your user ID:
```
az ad signed-in-user show --query id -o tsv
```

3. Create the role assignment (replace `YOUR_SUBSCRIPTION_ID` and `YOUR_USER_ID`):
```
az role assignment create --assignee "YOUR_USER_ID" --role "Contributor" --scope "/subscriptions/YOUR_SUBSCRIPTION_ID/resourceGroups/nyp-2"
```

**Or for more specific ML permissions:**
```
az role assignment create --assignee $(az ad signed-in-user show --query id -o tsv) --role "AzureML Data Scientist" --scope "/subscriptions/YOUR_SUBSCRIPTION_ID/resourceGroups/nyp-2"
```

### 3. Storage Account Permissions for Model Deployment

**Important:** If your workspace storage account has key-based authentication disabled (recommended security practice), you need additional storage permissions for model deployment.

#### Get Workspace Storage Account Name
```bash
STORAGE_ACCOUNT=$(az ml workspace show -n mlw-1 -g nyp-2 --query storage_account -o tsv | cut -d'/' -f9)
echo "Storage Account: $STORAGE_ACCOUNT"
```

#### Assign Storage Blob Data Contributor Role
**Quick Command:**
```bash
az role assignment create --assignee $(az ad signed-in-user show --query id -o tsv) --role "Storage Blob Data Contributor" --scope "/subscriptions/YOUR_SUBSCRIPTION_ID/resourceGroups/nyp-2/providers/Microsoft.Storage/storageAccounts/$STORAGE_ACCOUNT"
```

**Step-by-Step Approach:**
1. First get the storage account name:
```bash
az ml workspace show -n <your-workspace-name> -g nyp-2 --query storage_account -o tsv
az ml workspace show -n mlw-2 -g nyp-2 --query storage_account -o tsv
```

2. Extract just the storage account name from the full resource ID and assign permissions:
```bash
az role assignment create --assignee "YOUR_USER_ID" --role "Storage Blob Data Contributor" --scope "/subscriptions/YOUR_SUBSCRIPTION_ID/resourceGroups/nyp-2/providers/Microsoft.Storage/storageAccounts/YOUR_STORAGE_ACCOUNT_NAME"
```

az role assignment create --assignee "YOUR_USER_ID" --role "Storage Blob Data Contributor" --scope "/subscriptions/YOUR_SUBSCRIPTION_ID/resourceGroups/nyp-2/providers/Microsoft.Storage/storageAccounts/YOUR_STORAGE_ACCOUNT_NAME"

#### Why These Permissions Are Needed
- **Storage Blob Data Contributor**: Required to upload model artifacts and files to the workspace storage
- **AzureML Data Scientist**: Required to register models and create deployments
- **Key-based authentication disabled**: Modern security practice that requires identity-based authentication instead of storage account keys

### 4. Verify Permissions

After setting up permissions, verify they are correctly assigned:

**Verify Cosmos DB permissions:**
```
az cosmosdb sql role assignment list --account-name "cosmos-5gzs66kuximsk" --resource-group "nyp-2"
```

**Verify Azure role assignments (replace `YOUR_SUBSCRIPTION_ID`):**
```
az role assignment list --assignee $(az ad signed-in-user show --query id -o tsv) --scope "/subscriptions/YOUR_SUBSCRIPTION_ID/resourceGroups/nyp-2"
```

**Verify storage account permissions:**
```bash
az role assignment list --assignee $(az ad signed-in-user show --query id -o tsv) --scope "/subscriptions/YOUR_SUBSCRIPTION_ID/resourceGroups/nyp-2/providers/Microsoft.Storage/storageAccounts/$STORAGE_ACCOUNT"
```

### 5. Permission Propagation

**Important:** After creating role assignments, wait 5-10 minutes for permissions to propagate across Azure services before running the application.

## Environment Variables

Ensure your `.env` file contains the following required variables:

```bash
SUBSCRIPTION_ID=<your_subscription_id>
RESOURCE_GROUP=<your_resource_group>
WORKSPACE_NAME=<your_ml_workspace_name>
ENDPOINT_NAME=<your_endpoint_name>
DEPLOYMENT_NAME=<your_deployment_name>
COSMOSDB_ENDPOINT=<your_cosmos_db_endpoint>
COSMOSDB_NAME=<your_cosmos_db_name>
MODEL_NAME=<your_model_name>
AZURE_TENANT_ID=<your_tenant_id>
```

# Setup local Python Environment

Run the following commands to setup a python virtual env.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate
pip install -r requirements.txt
```

# Ingestion and Querying

to ingest files into cosmosdb using embeddings model execute the following command:

`python ingest.py`

to query files execute the following command:

`python query.py`

Here is a visual of this process:

![DME Embeddings Process](dme-embeddings.png)

## Troubleshooting

### Common RBAC Issues

1. **Cosmos DB Access Denied**: Ensure the "Cosmos DB Built-in Data Contributor" role is assigned
2. **ML Workspace Access Denied**: Verify "Contributor" or "AzureML Data Scientist" role is assigned
3. **Model Deployment Authorization Failure**: Missing "Storage Blob Data Contributor" role on workspace storage account
4. **Storage Key-based Auth Errors**: Expected when storage has enhanced security - verify identity-based permissions
5. **Permission Propagation**: Wait 5-10 minutes after role assignment before testing
6. **Principal ID Mismatch**: Ensure you're using the correct user/service principal ID

### Getting Help

- Check Azure Portal for role assignments under "Access Control (IAM)"
- Use `az ad signed-in-user show` to verify your current identity
- Review application logs for specific permission errors
